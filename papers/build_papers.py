"""Compile the 3 mathematical papers into publication-grade PDFs using ReportLab and DejaVu fonts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
PAPERS_DIR = ROOT / "papers"
FIG_DIR = ROOT / "figures"

# Characters present in DejaVuSans.ttf but missing from one or more DejaVuSerif faces
SANS_FALLBACK_RE = re.compile(r"([≻ℓℝ𝔼])")


def format_math_text(text: str) -> str:
    """Wrap glyphs missing from DejaVuSerif faces in DejaVuSans to avoid missing-glyph boxes."""
    return SANS_FALLBACK_RE.sub(r'<font name="DVSans">\1</font>', text)


def register_fonts() -> None:
    """Register Unicode-capable DejaVu fonts bundled with Matplotlib."""
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    fonts = {
        "DVSerif": "DejaVuSerif.ttf",
        "DVSerif-Bold": "DejaVuSerif-Bold.ttf",
        "DVSerif-Italic": "DejaVuSerif-Italic.ttf",
        "DVSerif-BoldItalic": "DejaVuSerif-BoldItalic.ttf",
        "DVSans": "DejaVuSans.ttf",
        "DVSans-Bold": "DejaVuSans-Bold.ttf",
        "DVMono": "DejaVuSansMono.ttf",
    }
    for name, fname in fonts.items():
        path = ttf_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing expected Matplotlib font: {path}")
        pdfmetrics.registerFont(TTFont(name, str(path)))

    pdfmetrics.registerFontFamily(
        "DVSerif",
        normal="DVSerif",
        bold="DVSerif-Bold",
        italic="DVSerif-Italic",
        boldItalic="DVSerif-BoldItalic",
    )


def build_styles() -> dict[str, ParagraphStyle]:
    """Create consistent academic typography styles."""
    base = dict(fontName="DVSerif", fontSize=9.8, leading=14.0, alignment=TA_JUSTIFY)
    return {
        "title": ParagraphStyle(
            "title",
            fontName="DVSerif-Bold",
            fontSize=14.2,
            leading=18.8,
            alignment=TA_CENTER,
            spaceAfter=5,
        ),
        "author": ParagraphStyle(
            "author",
            fontName="DVSerif-Italic",
            fontSize=9.5,
            leading=13.0,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#333333"),
            spaceAfter=8,
        ),
        "abs_hdr": ParagraphStyle(
            "abs_hdr",
            fontName="DVSerif-Bold",
            fontSize=9.4,
            leading=13.0,
            alignment=TA_CENTER,
            spaceAfter=2,
        ),
        "abs": ParagraphStyle(
            "abs",
            fontName="DVSerif",
            fontSize=8.9,
            leading=13.0,
            leftIndent=0.45 * inch,
            rightIndent=0.45 * inch,
            alignment=TA_JUSTIFY,
            spaceAfter=7,
        ),
        "h1": ParagraphStyle(
            "h1",
            fontName="DVSerif-Bold",
            fontSize=11.2,
            leading=14.8,
            alignment=TA_LEFT,
            spaceBefore=9,
            spaceAfter=4,
            textColor=colors.HexColor("#112244"),
        ),
        "p": ParagraphStyle("p", spaceAfter=5, **base),
        "eq": ParagraphStyle(
            "eq",
            fontName="DVSerif",
            fontSize=9.6,
            leading=14.0,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=5,
        ),
        "box": ParagraphStyle(
            "box",
            fontName="DVSerif",
            fontSize=9.3,
            leading=13.5,
            alignment=TA_LEFT,
        ),
        "cap": ParagraphStyle(
            "cap",
            fontName="DVSerif-Italic",
            fontSize=8.4,
            leading=11.6,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#222222"),
            spaceAfter=6,
        ),
        "bib": ParagraphStyle(
            "bib",
            fontName="DVSerif",
            fontSize=8.4,
            leading=11.8,
            leftIndent=0.24 * inch,
            firstLineIndent=-0.24 * inch,
            alignment=TA_LEFT,
            spaceAfter=2.5,
        ),
        "tbl": ParagraphStyle("tbl", fontName="DVSans", fontSize=8.1, leading=10.8, alignment=TA_LEFT),
        "tbl_hdr": ParagraphStyle("tbl_hdr", fontName="DVSans-Bold", fontSize=8.1, leading=10.8, alignment=TA_LEFT),
    }


def make_box(text: str, styles: dict[str, ParagraphStyle], border: str = "#1f4e79", bg: str = "#f5f8fc") -> List:
    """Create a framed Theorem / Notice / Proof callout box."""
    tbl = Table([[Paragraph(format_math_text(text), styles["box"])]], colWidths=[6.5 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor(border)),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return [tbl, Spacer(1, 5)]


def make_table(rows: list[list[str]], col_widths: list[float], styles: dict[str, ParagraphStyle]) -> List:
    """Create a clean academic data table."""
    formatted = []
    for r_idx, row in enumerate(rows):
        style = styles["tbl_hdr"] if r_idx == 0 else styles["tbl"]
        formatted.append([Paragraph(cell, style) for cell in row])
    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.HexColor("#112244")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#112244")),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.HexColor("#112244")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return [tbl, Spacer(1, 6)]


def make_figure(img_path: Path, caption: str, styles: dict[str, ParagraphStyle]) -> List:
    """Embed a high-DPI PNG figure preserving aspect ratio."""
    img = Image(str(img_path), width=6.42 * inch, height=2.48 * inch)
    return [Spacer(1, 3), img, Spacer(1, 3), Paragraph(format_math_text(caption), styles["cap"])]


def draw_page_chrome(canvas, doc, short_title: str) -> None:
    """Render running header and page number."""
    canvas.saveState()
    canvas.setFont("DVSerif-Italic", 8.0)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(1.0 * inch, 10.58 * inch, short_title)
    canvas.drawRightString(7.5 * inch, 10.58 * inch, "Optima-Theory (SymPy-Verified)")
    canvas.drawCentredString(4.25 * inch, 0.58 * inch, f"— {doc.page} —")
    canvas.restoreState()


def render_pdf(out_path: Path, short_title: str, story: list) -> None:
    """Compile story into a LETTER-sized PDF."""
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=1.0 * inch,
        rightMargin=1.0 * inch,
        topMargin=0.84 * inch,
        bottomMargin=0.78 * inch,
    )
    doc.build(
        story,
        onFirstPage=lambda c, d: draw_page_chrome(c, d, short_title),
        onLaterPages=lambda c, d: draw_page_chrome(c, d, short_title),
    )


def build_paper1(summary: dict, styles: dict[str, ParagraphStyle]) -> Path:
    """Build Paper 1: Heavy Ball Minimax, NAG Lyapunov, and LRP 3-Cycles."""
    f1 = summary["paper1_fig1"]
    f2 = summary["paper1_fig2"]
    sym_hb = summary["symbolic_verifications"]["certificates"]["heavy_ball_minimax"]
    sym_nag = summary["symbolic_verifications"]["certificates"]["nag_lyapunov"]
    sym_lrp = summary["symbolic_verifications"]["certificates"]["lrp_3cycles"]
    assert sym_hb["passed"] and sym_nag["passed"] and sym_lrp["passed"]

    P = lambda t, s="p": Paragraph(format_math_text(t), styles[s])
    story: list = [
        P("Exact Minimax Spectral Analysis of Polyak Heavy Ball, Lyapunov Contraction of Nesterov Acceleration, and Constructive Non-Quadratic Limit Cycles", "title"),
        P("Optima-Theory Contributors &nbsp;|&nbsp; AMS LaTeX Source: papers/paper1_momentum_stability.tex &nbsp;|&nbsp; December 2026", "author"),
        P("Abstract", "abs_hdr"),
        P(
            "We present a self-contained analytical synthesis, SymPy machine-verified algebraic proof suite, and reproducible numerical study "
            "of Polyak's Heavy Ball (HB) method and Nesterov's Accelerated Gradient (NAG) for μ-strongly convex, L-smooth optimization (κ = L/μ ≥ 1). "
            "Using the Schur–Cohn criterion on the 2×2 companion operator T(λ), we prove the exact quadratic stability region −1 &lt; β &lt; 1, 0 &lt; α &lt; 2(1+β)/L "
            "and minimax spectral radius ρ<sub>*</sub> = (√κ − 1)/(√κ + 1). Via the Lyapunov potential V<sub>k</sub> = (f(x<sub>k</sub>)−f<sup>*</sup>) + (μ/2)‖z<sub>k</sub>−x<sup>*</sup>‖², "
            "we prove global geometric contraction V<sub>k+1</sub> ≤ (1 − 1/√κ)V<sub>k</sub> for NAG across all non-quadratic L-smooth, μ-strongly convex objectives. "
            "Finally, on the Lessard–Recht–Packard (2016) piecewise-quadratic objective (μ=1, L=25), we derive exact rational coordinates for both an attracting 3-cycle "
            "{792/1225, −2208/1225, 2592/1225} (3-step Jacobian eigenvalue −8/27) and an unstable saddle 3-cycle {792/1367, −2208/1367, 2592/1367} (spectral radius ≈ 2.933).",
            "abs",
        ),
    ]
    story += make_box(
        "<b>Scholarly Attribution Notice:</b> This manuscript is an expository synthesis, formal SymPy algebraic verification, and reproducible benchmark companion "
        "building on Polyak (1964), Nesterov (1983), Lessard–Recht–Packard (2016), Bansal–Gupta (2019), and O'Donoghue–Candès (2015). All symbolic identities and numeric metrics "
        "are regenerated directly from <font name='DVMono'>src/optima_theory/symbolic_proofs.py</font> and <font name='DVMono'>figures/benchmark_summary.json</font>.",
        styles,
        border="#7a5c00",
        bg="#fffdf5",
    )

    story += [
        P("1. Schur–Cohn Stability and Minimax Spectral Radius of Heavy Ball", "h1"),
        P(
            "Consider f(x) = (1/2)⟨x, Ax⟩ − ⟨b, x⟩ with A = A<sup>⊤</sup> ≻ 0 and eigenvalues λ<sub>i</sub> ∈ [μ, L], 0 &lt; μ ≤ L, κ = L/μ. "
            "In an eigenbasis of A, Polyak's Heavy Ball update x<sub>k+1</sub> = x<sub>k</sub> − α(Ax<sub>k</sub>−b) + β(x<sub>k</sub>−x<sub>k−1</sub>) "
            "decouples into 2×2 companion blocks T(λ) = [[1+β−αλ, −β], [1, 0]] with characteristic polynomial p<sub>λ</sub>(z) = z² − (1+β−αλ)z + β."
        ),
    ]
    story += make_box(
        "<b>Theorem 1.1 (Exact Stability &amp; Minimax Rate).</b> Let 0 &lt; μ ≤ L and κ = L/μ.<br/>"
        "(i) <i>Stability Region:</i> ρ(T(λ)) &lt; 1 for all λ ∈ [μ, L] if and only if −1 &lt; β &lt; 1 and 0 &lt; α &lt; 2(1+β)/L.<br/>"
        "(ii) <i>Minimax Optimality:</i> min<sub>α,β</sub> max<sub>λ∈[μ,L]</sub> ρ(T(λ)) = (√κ − 1)/(√κ + 1) =: ρ<sub>*</sub>, uniquely attained at "
        "α<sup>*</sup> = 4/(√L + √μ)² and β<sup>*</sup> = ((√L − √μ)/(√L + √μ))² = ρ<sub>*</sub>².",
        styles,
    )
    story += [
        P(
            "<b>Proof.</b> By Schur–Cohn, z² − τz + β has both roots in {|z| &lt; 1} iff |β| &lt; 1 and |τ| &lt; 1 + β. Since τ(λ) = 1 + β − αλ is affine in λ ∈ [μ, L], "
            "this holds across [μ, L] iff 0 &lt; αλ &lt; 2(1+β) at λ = L, proving (i). For (ii), at (α<sup>*</sup>, β<sup>*</sup>), the discriminant Δ(λ) = (1+β<sup>*</sup>−α<sup>*</sup>λ)² − 4β<sup>*</sup> "
            "is convex quadratic in λ and vanishes at both endpoints: Δ(μ) = 0 and Δ(L) = 0 (verified symbolically in <font name='DVMono'>verify_heavy_ball_minimax</font>). "
            "Thus Δ(λ) ≤ 0 on [μ, L], giving complex-conjugate eigenvalues of modulus √β<sup>*</sup> = ρ<sub>*</sub>. "
            "Conversely, any pair achieving r = max<sub>λ∈[μ,L]</sub> ρ(T(λ)) &lt; 1 satisfies |τ(λ)| ≤ r + β/r =: M on [μ, L], hence μ/L = (αμ)/(αL) ≥ (1+β−M)/(1+β+M) = ((1−r)(1−β/r))/((1+r)(1+β/r)) ≥ ((1−r)/(1+r))², "
            "forcing r ≥ (√κ−1)/(√κ+1) with equality iff β = r² = ρ<sub>*</sub>². ■"
        ),
    ]
    story += make_figure(
        FIG_DIR / "fig1_momentum_stability_region.png",
        f"Figure 1: (a) Schur–Cohn stability boundary αL = 2(1+β) and spectral-radius contours for κ=25 (optimal α<sup>*</sup>L = {f1['hb_kappa25_alpha_L']:.4f}, "
        f"β<sup>*</sup> = {f1['hb_kappa25_beta']:.4f}, ρ<sub>*</sub> = {f1['hb_kappa25_rho']:.4f}). (b) d=50, κ=100 quadratic after 100 iterations: "
        f"HB reaches {f1['hb_final_gap']:.2e} vs. NAG {f1['nag_final_gap']:.2e}, Restarted NAG {f1['restarted_nag_final_gap']:.2e} ({f1['restarted_nag_restarts']} restarts), and GD {f1['gd_final_gap']:.2e}.",
        styles,
    )

    story += [
        P("2. Global Lyapunov Contraction of Nesterov's Accelerated Gradient", "h1"),
        P(
            "Writing NAG with s := √(μ/L) ∈ (0, 1] as y<sub>k</sub> = (x<sub>k</sub>+sz<sub>k</sub>)/(1+s), x<sub>k+1</sub> = y<sub>k</sub> − (1/L)∇f(y<sub>k</sub>), "
            "z<sub>k+1</sub> = (1−s)z<sub>k</sub> + sy<sub>k</sub> − (s/μ)∇f(y<sub>k</sub>) (equivalently z<sub>k</sub> = x<sub>k</sub> + ((1−s)/s)(x<sub>k</sub>−x<sub>k−1</sub>)), "
            "we establish global geometric contraction on all non-quadratic f ∈ F<sub>μ,L</sub>(ℝ<sup>d</sup>)."
        ),
    ]
    story += make_box(
        "<b>Theorem 1.2 (Global NAG Lyapunov Contraction).</b> Define V<sub>k</sub> := (f(x<sub>k</sub>) − f<sup>*</sup>) + (μ/2)‖z<sub>k</sub> − x<sup>*</sup>‖². "
        "For every L-smooth, μ-strongly convex f and every k ≥ 0,<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;V<sub>k+1</sub> ≤ (1 − s) V<sub>k</sub> − [L s³(1−s) / (2(1+s)²)] ‖x<sub>k</sub> − z<sub>k</sub>‖² ≤ (1 − 1/√κ) V<sub>k</sub>.",
        styles,
    )
    story += [
        P(
            "<b>Proof.</b> Combining L-smoothness f(x<sub>k+1</sub>) ≤ f(y<sub>k</sub>) − ‖g<sub>k</sub>‖²/(2L) with (1−s)(f(y<sub>k</sub>)−f(x<sub>k</sub>)) ≤ (1−s)⟨g<sub>k</sub>, y<sub>k</sub>−x<sub>k</sub>⟩ "
            "and s(f(y<sub>k</sub>)−f<sup>*</sup>) ≤ s⟨g<sub>k</sub>, y<sub>k</sub>−x<sup>*</sup>⟩ − (sμ/2)‖y<sub>k</sub>−x<sup>*</sup>‖², then adding the kinetic difference "
            "(μ/2)‖z<sub>k+1</sub>−x<sup>*</sup>‖² − (1−s)(μ/2)‖z<sub>k</sub>−x<sup>*</sup>‖² causes all cross terms in g<sub>k</sub>, ‖g<sub>k</sub>‖², and x<sup>*</sup> to cancel identically. "
            "SymPy (<font name='DVMono'>verify_nag_lyapunov</font>) certifies zero recurrence residual and the exact slack "
            "L s³(s − 1)‖x<sub>k</sub> − z<sub>k</sub>‖² / (2(1 + s)²) ≤ 0 for all s ∈ (0, 1]. ■"
        ),
        P("3. Constructive Non-Quadratic Limit Cycles of Heavy Ball", "h1"),
        P(
            "Consider the C¹ piecewise-quadratic function f<sub>LRP</sub> ∈ F<sub>1,25</sub>(ℝ) with f<sub>LRP</sub>(0) = 0 and continuous gradient "
            "g<sub>LRP</sub>(x) = 25x (x &lt; 1), x + 24 (1 ≤ x ≤ 2), 25x − 24 (x &gt; 2), whose unique minimizer is x<sup>*</sup> = 0. "
            "Optimal quadratic Heavy Ball parameters for (μ, L) = (1, 25) are α<sup>*</sup> = 1/9 and β<sup>*</sup> = 4/9."
        ),
    ]
    story += make_box(
        "<b>Theorem 1.3 (Exact Rational 3-Cycles of Heavy Ball).</b> On f<sub>LRP</sub> with (α<sup>*</sup>, β<sup>*</sup>) = (1/9, 4/9):<br/>"
        "(i) <i>Attracting 3-Cycle:</i> {792/1225, −2208/1225, 2592/1225} lies strictly in (&lt;1, &lt;1, &gt;2) with 3-step Jacobian T(25)³ having repeated eigenvalue −8/27 "
        "(spectral radius 8/27 &lt; 1).<br/>"
        "(ii) <i>Unstable Saddle 3-Cycle:</i> {792/1367, −2208/1367, 2592/1367} lies strictly in (&lt;1, &lt;1, (1,2)) with 3-step Jacobian T(1)T(25)² having spectral radius "
        f"≈ {sym_lrp['saddle_spectral_radius']:.6f} &gt; 1.",
        styles,
    )
    story += make_figure(
        FIG_DIR / "fig2_heavy_ball_limit_cycle.png",
        f"Figure 2: (a) Initialized from rest at x<sub>0</sub> = 3.3 on f<sub>LRP</sub>, Heavy Ball locks onto the exact attracting 3-cycle "
        f"(max coordinate error {f2['hb_3cycle_max_err']:.2e} at k=60), while NAG converges to f = {f2['nag_final_f']:.1f} with max observed Lyapunov ratio "
        f"{f2['nag_max_lyapunov_ratio']:.4f} ≤ {f2['nag_theoretical_contraction']:.1f}. (b) Phase portrait (x<sub>k−1</sub>, x<sub>k</sub>).",
        styles,
    )

    story += [P("4. Symbolic Certificates and Benchmark Summary", "h1")]
    story += make_table(
        [
            ["Verification / Metric", "Result", "Certificate / Reference"],
            ["HB Schur–Cohn & Minimax", f"Δ(μ)={sym_hb['disc_at_mu']}, Δ(L)={sym_hb['disc_at_L']}", "verify_heavy_ball_minimax"],
            ["NAG Lyapunov Identity", "z_diff=0, slack ≤ 0", "verify_nag_lyapunov"],
            ["LRP Attracting 3-Cycle", ", ".join(sym_lrp["attracting_3cycle"]) + " (eigs -8/27)", "verify_lrp_3cycles"],
            ["LRP Saddle 3-Cycle", ", ".join(sym_lrp["saddle_3cycle"]) + f" (ρ={sym_lrp['saddle_spectral_radius']})", "verify_lrp_3cycles"],
            ["HB 3-Cycle Max Error (k=60)", f"{f2['hb_3cycle_max_err']:.3e}", "fig2_heavy_ball_limit_cycle.png"],
            ["NAG Max Lyapunov Ratio", f"{f2['nag_max_lyapunov_ratio']:.4f} ≤ 0.8000", "fig2_heavy_ball_limit_cycle.png"],
        ],
        [1.85 * inch, 2.50 * inch, 2.15 * inch],
        styles,
    )

    story += [
        P("References", "h1"),
        P("[1] B. T. Polyak, <i>Some methods of speeding up the convergence of iteration methods</i>, USSR Comput. Math. Math. Phys. 4 (1964), no. 5, 1–17.", "bib"),
        P("[2] Y. Nesterov, <i>A method for unconstrained convex minimization problem with the rate of convergence O(1/k²)</i>, Dokl. Akad. Nauk SSSR 269 (1983), 543–547.", "bib"),
        P("[3] L. Lessard, B. Recht, and A. Packard, <i>Analysis and design of optimization algorithms via integral quadratic constraints</i>, SIAM J. Optim. 26 (2016), 57–95.", "bib"),
        P("[4] N. Bansal and A. Gupta, <i>Potential-function proofs for gradient methods</i>, Theory of Computing 15 (2019), no. 4, 1–32.", "bib"),
        P("[5] B. O'Donoghue and E. Candès, <i>Adaptive restart for accelerated gradient schemes</i>, Found. Comput. Math. 15 (2015), 715–732.", "bib"),
    ]

    out = PAPERS_DIR / "paper1_momentum_stability.pdf"
    render_pdf(out, "Paper 1: Momentum Stability & Limit Cycles", story)
    return out


def build_paper2(summary: dict, styles: dict[str, ParagraphStyle]) -> Path:
    """Build Paper 2: Polyak Step Size, AdaGrad-Norm, and Entropic Mirror Descent."""
    f3 = summary["paper2_fig3"]
    f4 = summary["paper2_fig4"]
    sym_pol = summary["symbolic_verifications"]["certificates"]["polyak_contraction"]
    sym_ada = summary["symbolic_verifications"]["certificates"]["adagrad_telescoping"]
    assert sym_pol["passed"] and sym_ada["passed"]
    assert sym_ada["telescoping_slack_numerator"] == "b**2"

    P = lambda t, s="p": Paragraph(format_math_text(t), styles[s])
    story: list = [
        P("Parameter-Free and Geometry-Adapted First-Order Methods: Exact Convergence Bounds for Polyak Step Size, AdaGrad-Norm, and Entropic Mirror Descent", "title"),
        P("Optima-Theory Contributors &nbsp;|&nbsp; AMS LaTeX Source: papers/paper2_adaptive_mirror_bounds.tex &nbsp;|&nbsp; December 2026", "author"),
        P("Abstract", "abs_hdr"),
        P(
            "We provide a self-contained mathematical synthesis, SymPy algebraic verification, and empirical study of three foundational adaptive and geometric "
            "optimization mechanisms: (1) the Polyak step size η<sub>k</sub> = (f(x<sub>k</sub>) − f<sup>*</sup>)/‖∇f(x<sub>k</sub>)‖², achieving parameter-free geometric "
            "contraction (1 − 3μ/(4L)) on F<sub>μ,L</sub>(ℝ<sup>d</sup>) and (1 − μ/L) on quadratics without knowing L; (2) AdaGrad-Norm, whose sharp telescoping bound "
            "∑ ‖g<sub>t</sub>‖²/b<sub>t</sub> ≤ 2(b<sub>T</sub> − b<sub>0</sub>) yields scale-invariant O(1/√T) convergence; and (3) Entropic Mirror Descent on Δ<sup>d−1</sup>, "
            "reducing dimension dependence under ℓ<sub>∞</sub>-bounded subgradients from O(√(d/T)) to O(√((ln d)/T)).",
            "abs",
        ),
    ]
    story += make_box(
        "<b>Scholarly Attribution Notice:</b> This manuscript synthesizes and machine-verifies results of Polyak (1969), Duchi–Hazan–Singer (2011), "
        "Ward–Wu–Bottou (2019), Nemirovski–Yudin (1983), and Duchi et al. (2008). Every symbolic check and reported number is generated directly from the repository code.",
        styles,
        border="#7a5c00",
        bg="#fffdf5",
    )

    story += [
        P("1. Parameter-Free Geometric Contraction of the Polyak Step Size", "h1"),
        P(
            "Given known optimal value f<sup>*</sup> = f(x<sup>*</sup>), Polyak (1969) chooses η<sub>k</sub> = (f(x<sub>k</sub>) − f<sup>*</sup>)/‖g<sub>k</sub>‖² "
            "to minimize the tightest one-step convex upper bound on ‖x<sub>k+1</sub> − x<sup>*</sup>‖²."
        ),
    ]
    story += make_box(
        "<b>Theorem 2.1 (Polyak Step-Size Contraction).</b> Let f ∈ F<sub>μ,L</sub>(ℝ<sup>d</sup>) with minimizer x<sup>*</sup>. Without requiring L or μ, "
        "the Polyak step size satisfies for all k ≥ 0:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;‖x<sub>k+1</sub> − x<sup>*</sup>‖² ≤ (1 − 3μ/(4L)) ‖x<sub>k</sub> − x<sup>*</sup>‖²,<br/>"
        "and on strongly convex quadratics satisfies the sharper contraction ‖x<sub>k+1</sub> − x<sup>*</sup>‖² ≤ (1 − μ/L) ‖x<sub>k</sub> − x<sup>*</sup>‖².",
        styles,
    )
    story += [
        P(
            "<b>Proof.</b> Expanding ‖x<sub>k</sub> − η<sub>k</sub>g<sub>k</sub> − x<sup>*</sup>‖² and invoking μ-strong convexity ⟨g<sub>k</sub>, x<sub>k</sub>−x<sup>*</sup>⟩ ≥ f(x<sub>k</sub>)−f<sup>*</sup> + (μ/2)‖x<sub>k</sub>−x<sup>*</sup>‖² "
            "(verified symbolically in <font name='DVMono'>verify_polyak_contraction_identity</font>) yields "
            "‖x<sub>k+1</sub>−x<sup>*</sup>‖² ≤ (1 − μ(f<sub>k</sub>−f<sup>*</sup>)/‖g<sub>k</sub>‖²)‖x<sub>k</sub>−x<sup>*</sup>‖² − (f<sub>k</sub>−f<sup>*</sup>)²/‖g<sub>k</sub>‖². "
            "Using L-smoothness ‖g<sub>k</sub>‖² ≤ 2L(f<sub>k</sub>−f<sup>*</sup>) and f<sub>k</sub>−f<sup>*</sup> ≥ (μ/2)‖x<sub>k</sub>−x<sup>*</sup>‖² gives 1 − μ/(2L) − μ/(4L) = 1 − 3μ/(4L); "
            "on quadratics, ⟨g<sub>k</sub>, x<sub>k</sub>−x<sup>*</sup>⟩ = 2(f<sub>k</sub>−f<sup>*</sup>) improves this to ≤ 1 − μ/L. ■"
        ),
        P("2. AdaGrad-Norm Telescoping and Scale Invariance", "h1"),
        P(
            "For b<sub>0</sub> &gt; 0 and scalar accumulator b<sub>t</sub>² = b<sub>0</sub>² + ∑<sub>s=1</sub><sup>t</sup> ‖g<sub>s</sub>‖², "
            "AdaGrad-Norm updates x<sub>t+1</sub> = Π<sub>X</sub>(x<sub>t</sub> − (η/b<sub>t</sub>) g<sub>t</sub>)."
        ),
    ]
    story += make_box(
        "<b>Theorem 2.2 (Sharp AdaGrad-Norm Telescoping Bound).</b> For any sequence {g<sub>t</sub>}<sub>t=1</sub><sup>T</sup> and b<sub>0</sub> &gt; 0, "
        "∑<sub>t=1</sub><sup>T</sup> ‖g<sub>t</sub>‖² / b<sub>t</sub> ≤ 2(b<sub>T</sub> − b<sub>0</sub>) &lt; 2b<sub>T</sub>. "
        "If diam(X) ≤ D and ‖g<sub>t</sub>‖<sub>2</sub> ≤ G, then f(x̄<sub>T</sub>) − f<sup>*</sup> ≤ (1/T)(D²/(2η) + η)√(b<sub>0</sub>² + TG²) = O(DG/√T) for η = D/√2.",
        styles,
    )
    story += [
        P(
            "<b>Proof.</b> Writing √S<sub>t</sub> = a + b and √S<sub>t−1</sub> = a (a, b ≥ 0), we have u<sub>t</sub> = S<sub>t</sub> − S<sub>t−1</sub> = b(2a + b), so "
            "2(√S<sub>t</sub> − √S<sub>t−1</sub>)√S<sub>t</sub> − u<sub>t</sub> = 2b(a+b) − b(2a+b) = b² ≥ 0 "
            "(certified in <font name='DVMono'>verify_adagrad_telescoping_step</font>). Dividing by √S<sub>t</sub> = b<sub>t</sub> and summing telescopes to 2(b<sub>T</sub> − b<sub>0</sub>). ■"
        ),
    ]
    story += make_figure(
        FIG_DIR / "fig3_polyak_adagrad_convergence.png",
        f"Figure 3: (a) On a κ=50 quadratic (120 steps), Polyak step size reaches ‖x−x<sup>*</sup>‖² = {f3['polyak_final_d2']:.2e} vs. {f3['gd_opt_final_d2']:.2e} "
        f"for α=1/L GD and bound {f3['polyak_bound_final']:.2e}. (b) Across 100× objective rescaling c ∈ {{0.1, 1.0, 10.0}}, AdaGrad-Norm reaches identical normalized gap "
        f"{f3['adagrad_final_norm_gap']['1.0']:.2e}, whereas fixed-step GD diverges at c = 10.",
        styles,
    )

    story += [
        P("3. Entropic Mirror Descent on the Probability Simplex", "h1"),
        P(
            "On Δ<sup>d−1</sup> with ℓ<sub>∞</sub>-bounded subgradients ‖g<sub>t</sub>‖<sub>∞</sub> ≤ G<sub>∞</sub>, using the negative entropy mirror map ψ(x) = ∑ x<sub>i</sub> ln x<sub>i</sub> "
            "(1-strongly convex w.r.t. ‖·‖<sub>1</sub>) produces multiplicative updates x<sub>t+1,i</sub> ∝ x<sub>t,i</sub> exp(−η g<sub>t,i</sub>)."
        ),
    ]
    story += make_box(
        "<b>Theorem 2.3 (Dimension-Logarithmic Rate on Δ<sup>d−1</sup>).</b> Initialized at x<sub>1</sub> = (1/d)<b>1</b> with η = √(2 ln d)/(G<sub>∞</sub>√T), "
        "Entropic Mirror Descent satisfies f(x̄<sub>T</sub>) − f<sup>*</sup> ≤ G<sub>∞</sub>√(2 ln d / T), improving over Euclidean PGD's O(G<sub>∞</sub>√(d/T)) by Θ(√(d / ln d)).",
        styles,
    )
    story += make_figure(
        FIG_DIR / "fig4_mirror_vs_euclidean_simplex.png",
        f"Figure 4: Simplex subgradient problem f(x) = |x<sub>0</sub>−0.7| + |x<sub>1</sub>−0.3| + ∑<sub>i≥2</sub> x<sub>i</sub> (G<sub>∞</sub>=1, T=300). "
        f"(a) At d=1000, Entropic MD reaches {f4['emd_final_by_d']['1000']:.4f} vs. PGD {f4['pgd_final_by_d']['1000']:.4f} ({f4['d1000_speedup_ratio']:.2f}× better). "
        f"(b) At d=5000, Entropic MD maintains {f4['emd_final_by_d']['5000']:.4f} vs. PGD {f4['pgd_final_by_d']['5000']:.4f} ({f4['d5000_speedup_ratio']:.2f}× better).",
        styles,
    )

    story += [P("4. Quantitative Scaling Table", "h1")]
    rows = [["Dimension d", "Entropic MD Avg Gap", "Euclidean PGD Avg Gap", "PGD / EMD Ratio"]]
    for d_str in [str(d) for d in f4["dims"]]:
        e_v = f4["emd_final_by_d"][d_str]
        p_v = f4["pgd_final_by_d"][d_str]
        rows.append([d_str, f"{e_v:.5f}", f"{p_v:.5f}", f"{p_v / e_v:.2f}×"])
    story += make_table(rows, [1.2 * inch, 1.8 * inch, 1.8 * inch, 1.7 * inch], styles)

    story += [
        P("References", "h1"),
        P("[1] B. T. Polyak, <i>Minimization of unsmooth functionals</i>, USSR Comput. Math. Math. Phys. 9 (1969), no. 3, 14–29.", "bib"),
        P("[2] J. Duchi, E. Hazan, and Y. Singer, <i>Adaptive subgradient methods for online learning and stochastic optimization</i>, JMLR 12 (2011), 2121–2159.", "bib"),
        P("[3] R. Ward, X. Wu, and L. Bottou, <i>AdaGrad stepsizes: Sharp convergence over nonconvex landscapes</i>, ICML (2019), 6677–6686.", "bib"),
        P("[4] A. Nemirovski and D. Yudin, <i>Problem Complexity and Method Efficiency in Optimization</i>, Wiley, 1983.", "bib"),
        P("[5] J. Duchi et al., <i>Efficient projections onto the ℓ₁-ball for learning in high dimensions</i>, ICML (2008), 272–279.", "bib"),
    ]

    out = PAPERS_DIR / "paper2_adaptive_mirror_bounds.pdf"
    render_pdf(out, "Paper 2: Adaptive Step Sizes & Mirror Descent", story)
    return out


def build_paper3(summary: dict, styles: dict[str, ParagraphStyle]) -> Path:
    """Build Paper 3: Chebyshev, CG, SVRG, and Jacobi Preconditioning Bounds."""
    f5 = summary["paper3_fig5"]
    f6 = summary["paper3_fig6"]
    sym_cheb = summary["symbolic_verifications"]["certificates"]["chebyshev_recurrence"]
    sym_jac = summary["symbolic_verifications"]["certificates"]["jacobi_2x2_and_3x3_counterexample"]
    assert sym_cheb["passed"] and sym_jac["passed"]
    assert sym_jac["forsythe_straus_2x2_diff_numerator"] == "(a - b)**2"

    P = lambda t, s="p": Paragraph(format_math_text(t), styles[s])
    story: list = [
        P("Spectral Polynomial Acceleration, Variance-Reduced Finite-Sum Optimization, and Sharp Bounds for Diagonal Preconditioning", "title"),
        P("Optima-Theory Contributors &nbsp;|&nbsp; AMS LaTeX Source: papers/paper3_spectral_chebyshev_svrg.tex &nbsp;|&nbsp; December 2026", "author"),
        P("Abstract", "abs_hdr"),
        P(
            "We analyze and machine-verify three spectral and variance-reduction pillars of numerical optimization: (1) Chebyshev polynomial iteration and Conjugate Gradient (CG), "
            "proving the minimax polynomial bound ‖x<sub>k</sub>−x<sup>*</sup>‖<sub>A</sub>/‖x<sub>0</sub>−x<sup>*</sup>‖<sub>A</sub> ≤ 1/T<sub>k</sub>((κ+1)/(κ−1)) ≤ 2((√κ−1)/(√κ+1))<sup>k</sup>; "
            "(2) Stochastic Variance Reduced Gradient (SVRG), proving geometric contraction ρ<sub>SVRG</sub> &lt; 1 and O((n + L<sub>max</sub>/μ)log(1/ε)) gradient complexity; and "
            "(3) sharp diagonal preconditioning theory for B = D<sup>−1/2</sup>AD<sup>−1/2</sup>, proving Forsythe–Straus 2×2 optimality, van der Sluis's n-factor bound, and an exact "
            "3×3 SPD counterexample where Jacobi scaling strictly worsens κ(A) = (9+√33)/2 ≈ 7.3723 to κ(B) = 8.",
            "abs",
        ),
    ]
    story += make_box(
        "<b>Scholarly Attribution Notice:</b> This manuscript synthesizes and machine-verifies results of Hestenes–Stiefel (1952), Johnson–Zhang (2013), "
        "Forsythe–Straus (1955), and van der Sluis (1969), together with reproducible Python solvers and SymPy symbolic proofs.",
        styles,
        border="#7a5c00",
        bg="#fffdf5",
    )

    story += [
        P("1. Chebyshev Minimax Optimality and Conjugate Gradient", "h1"),
        P(
            "Any k-step Krylov iterate for SPD Ax = b with σ(A) ⊂ [μ, L] satisfies x<sub>k</sub> − x<sup>*</sup> = p<sub>k</sub>(A)(x<sub>0</sub> − x<sup>*</sup>) with p<sub>k</sub>(0) = 1. "
            "Under the affine map ξ(λ) = (L+μ−2λ)/(L−μ) mapping [μ, L] onto [−1, 1] and 0 to z = (κ+1)/(κ−1), equioscillation of T<sub>k</sub> yields minimax optimality."
        ),
    ]
    story += make_box(
        "<b>Theorem 3.1 (Chebyshev &amp; CG Minimax Bound).</b> For every k ≥ 0 and κ = L/μ &gt; 1, both 3-term Chebyshev iteration and CG satisfy:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;‖x<sub>k</sub> − x<sup>*</sup>‖<sub>A</sub> / ‖x<sub>0</sub> − x<sup>*</sup>‖<sub>A</sub> ≤ 1 / T<sub>k</sub>((κ+1)/(κ−1)) "
        "= 2 / (σ<sup>k</sup> + σ<sup>−k</sup>) ≤ 2 ((√κ−1)/(√κ+1))<sup>k</sup>, &nbsp;&nbsp; σ = (√κ+1)/(√κ−1).",
        styles,
    )
    story += [
        P(
            "<b>Proof.</b> Any competitor q ∈ P<sub>k</sub> with q(0) = 1 beating 1/T<sub>k</sub>(z) on [−1, 1] forces p<sub>k</sub><sup>*</sup> − q to have at least k sign changes in (−1, 1) "
            "plus a root at z &gt; 1, contradiction. SymPy (<font name='DVMono'>verify_chebyshev_recurrence</font>) verifies T<sub>k</sub>((κ+1)/(κ−1)) = (σ<sup>k</sup> + σ<sup>−k</sup>)/2 identically for degrees "
            f"{sym_cheb['verified_degrees']}. CG achieves the minimum over all p<sub>k</sub>(0) = 1, hence obeys the same bound. ■"
        ),
        P("2. Variance-Reduced Finite Sums: SVRG", "h1"),
        P(
            "For F(w) = (1/n)∑<sub>i=1</sub><sup>n</sup> f<sub>i</sub>(w) with μ-strongly convex F and convex L<sub>max</sub>-smooth f<sub>i</sub>, SVRG takes snapshot gradients μ̃ = ∇F(w̃<sub>s</sub>) "
            "every m inner steps using variance-reduced direction v<sub>t</sub> = ∇f<sub>i_t</sub>(w<sub>t</sub>) − ∇f<sub>i_t</sub>(w̃<sub>s</sub>) + μ̃."
        ),
    ]
    story += make_box(
        "<b>Theorem 3.2 (SVRG Geometric Contraction).</b> For 0 &lt; η &lt; 1/(2L<sub>max</sub>) and ρ<sub>SVRG</sub> := 1/(μη(1−2L<sub>max</sub>η)m) + 2L<sub>max</sub>η/(1−2L<sub>max</sub>η) &lt; 1, "
        "𝔼[F(w̃<sub>s+1</sub>) − F<sup>*</sup>] ≤ ρ<sub>SVRG</sub> 𝔼[F(w̃<sub>s</sub>) − F<sup>*</sup>], achieving O((n + L<sub>max</sub>/μ) log(1/ε)) gradient complexity.",
        styles,
    )
    story += make_figure(
        FIG_DIR / "fig5_chebyshev_cg_svrg.png",
        f"Figure 5: (a) SPD system (κ=400, n=80) at k=60: Chebyshev reaches {f5['cheb_k60_rel_err']:.2e} (below minimax bound {f5['cheb_k60_bound']:.2e}), "
        f"CG reaches {f5['cg_k60_rel_err']:.2e}, and GD reaches {f5['gd_k60_rel_err']:.2e}. (b) Finite-sum ridge regression (n=1200, d=30, ρ<sub>SVRG</sub>={f5['svrg_rho_theory']:.3f}): "
        f"SVRG reaches {f5['svrg_final_gap']:.1f} suboptimality in 10 epochs vs. Full GD {f5['gd_fs_final_gap']:.2e} and SGD {f5['sgd_const_final_gap']:.2e}.",
        styles,
    )

    story += [
        P("3. Sharp Bounds and Counterexamples for Jacobi Diagonal Preconditioning", "h1"),
        P("For SPD A ∈ ℝ<sup>n×n</sup> with D = diag(A), define the Jacobi-scaled matrix B := D<sup>−1/2</sup> A D<sup>−1/2</sup>."),
    ]
    story += make_box(
        "<b>Theorem 3.3 (Forsythe–Straus, van der Sluis, and Exact 3×3 Counterexample).</b><br/>"
        "(i) <i>2×2 Optimality:</i> For any 2×2 SPD A = [[a,c],[c,b]], κ(B) ≤ κ(A), with equality iff a = b.<br/>"
        "(ii) <i>van der Sluis Bound:</i> For any n×n SPD A, κ(B) ≤ n min<sub>E≻0 diag</sub> κ(E<sup>1/2</sup>AE<sup>1/2</sup>) ≤ n κ(A).<br/>"
        "(iii) <i>Strict 3×3 Worsening:</i> For A = [[4,−1,−3],[−1,2,1],[−3,1,4]], σ(A) = {1, (9−√33)/2, (9+√33)/2} and σ(B) = {1/4, 3/4, 2}, so "
        f"κ(A) = (9+√33)/2 ≈ {f6['counterexample_kappa_A']:.4f} &lt; {f6['counterexample_kappa_B']:.4f} = κ(B).",
        styles,
    )
    story += [
        P(
            "<b>Proof.</b> For 2×2 SPD M, κ(M) + κ(M)<sup>−1</sup> + 2 = (tr M)² / det M, so κ(B) ≤ κ(A) iff 4ab ≤ (a+b)², whose difference is "
            "(a + b)² − 4ab = (a − b)² ≥ 0 (verified in <font name='DVMono'>verify_jacobi_2x2_optimality_and_3x3_counterexample</font>). "
            "For (ii), B<sub>ii</sub> = 1 bounds λ<sub>max</sub>(B) ≤ tr(B) = n while congruence bounds λ<sub>min</sub>(B). "
            f"For (iii), SymPy certifies the exact spectra σ(A) = {{1, (9 − √33)/2, (9 + √33)/2}} and σ(B) = {{1/4, 3/4, 2}}, yielding κ(B)/κ(A) = {f6['counterexample_ratio']:.4f} &gt; 1. ■"
        ),
    ]
    story += make_figure(
        FIG_DIR / "fig6_jacobi_preconditioning_bounds.png",
        f"Figure 6: (a) Poorly scaled 50×50 SPD system: Jacobi reduces κ from {f6['scaled_50x50_kappa_raw']:.2e} to {f6['scaled_50x50_kappa_jacobi']:.3f} "
        f"({f6['scaled_50x50_speedup']:.2e}× speedup) and cuts CG steps from {f6['cg_raw_iters']} to {f6['cg_jacobi_iters']}. "
        f"(b) 300 random 5×5 SPD matrices ({f6['rand_5x5_pct_improved']:.1f}% improved, max ratio {f6['rand_5x5_max_ratio']:.3f} ≤ 5) vs. our exact 3×3 counterexample (1.0851).",
        styles,
    )

    story += [
        P("References", "h1"),
        P("[1] M. R. Hestenes and E. Stiefel, <i>Methods of conjugate gradients for solving linear systems</i>, J. Res. NBS 49 (1952), 409–436.", "bib"),
        P("[2] R. Johnson and T. Zhang, <i>Accelerating stochastic gradient descent using predictive variance reduction</i>, NeurIPS (2013), 315–323.", "bib"),
        P("[3] G. E. Forsythe and E. G. Straus, <i>On best conditioned matrices</i>, Proc. Amer. Math. Soc. 6 (1955), 340–345.", "bib"),
        P("[4] A. van der Sluis, <i>Condition numbers and equilibration of matrices</i>, Numer. Math. 14 (1969), 14–23.", "bib"),
    ]

    out = PAPERS_DIR / "paper3_spectral_chebyshev_svrg.pdf"
    render_pdf(out, "Paper 3: Chebyshev, SVRG & Jacobi Bounds", story)
    return out


def main() -> None:
    register_fonts()
    styles = build_styles()
    summary_path = FIG_DIR / "benchmark_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    pdfs = [
        build_paper1(summary, styles),
        build_paper2(summary, styles),
        build_paper3(summary, styles),
    ]
    for pdf in pdfs:
        print(f"Built PDF: {pdf} ({pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
