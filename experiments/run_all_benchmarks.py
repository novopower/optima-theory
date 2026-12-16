"""Reproduce all 6 publication figures and figures/benchmark_summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from optima_theory.adaptive import (
    run_adagrad_norm,
    run_entropic_mirror_descent,
    run_polyak_step,
    run_projected_gd_simplex,
)
from optima_theory.momentum import (
    LRPPiecewiseQuadratic,
    heavy_ball_companion_spectral_radius,
    heavy_ball_optimal_params,
    nag_lyapunov_value,
    nag_optimal_params,
    run_gd,
    run_heavy_ball,
    run_nag,
    run_restarted_nag,
)
from optima_theory.spectral import (
    chebyshev_theoretical_bound,
    jacobi_precondition,
    jacobi_worsening_counterexample,
    run_chebyshev_iteration,
    run_conjugate_gradient,
    run_full_gd,
    run_sgd,
    run_svrg,
    svrg_theoretical_epoch_factor,
)
from optima_theory.symbolic_proofs import run_all_symbolic_verifications

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.titlesize": 12,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_momentum() -> dict:
    """Fig 1: Heavy Ball Schur-Cohn stability region & kappa=100 quadratic convergence."""
    mu_reg, L_reg = 1.0, 25.0
    hb_25 = heavy_ball_optimal_params(mu_reg, L_reg)

    alphaL_grid = np.linspace(0.02, 4.2, 140)
    beta_grid = np.linspace(-0.95, 0.98, 140)
    rho_map = np.zeros((beta_grid.size, alphaL_grid.size))

    lams = np.linspace(mu_reg, L_reg, 25)
    for i, beta in enumerate(beta_grid):
        for j, aL in enumerate(alphaL_grid):
            alpha = aL / L_reg
            rho_map[i, j] = max(heavy_ball_companion_spectral_radius(alpha, beta, float(lam)) for lam in lams)

    # Panel B: kappa = 100 quadratic
    rng = np.random.default_rng(42)
    d = 50
    eigs = np.geomspace(1.0, 100.0, d)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    A = (Q * eigs) @ Q.T
    A = 0.5 * (A + A.T)
    mu, L = 1.0, 100.0
    x0 = np.ones(d) / np.sqrt(d)

    def f_q(x: np.ndarray) -> float:
        return 0.5 * float(x @ (A @ x))

    def g_q(x: np.ndarray) -> np.ndarray:
        return A @ x

    n_iter = 100
    hb_p = heavy_ball_optimal_params(mu, L)
    nag_p = nag_optimal_params(mu, L)

    res_gd = run_gd(f_q, g_q, x0, alpha=2.0 / (L + mu), n_iter=n_iter)
    res_hb = run_heavy_ball(f_q, g_q, x0, alpha=hb_p.alpha, beta=hb_p.beta, n_iter=n_iter)
    res_nag = run_nag(f_q, g_q, x0, alpha=nag_p.alpha, beta=nag_p.beta, n_iter=n_iter)
    res_rnag = run_restarted_nag(f_q, g_q, x0, alpha=nag_p.alpha, n_iter=n_iter)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=240)

    clipped = np.clip(rho_map, 0.5, 1.35)
    levels = np.linspace(0.6, 1.2, 13)
    cf = ax1.contourf(alphaL_grid, beta_grid, clipped, levels=levels, cmap="viridis_r", extend="both")
    ax1.contour(alphaL_grid, beta_grid, rho_map, levels=[1.0], colors=["#d62728"], linewidths=2.0)
    b_line = np.linspace(-0.95, 0.98, 200)
    ax1.plot(2.0 * (1.0 + b_line), b_line, "--", color="#d62728", lw=1.6, label=r"Schur-Cohn: $\alpha L = 2(1+\beta)$")
    ax1.scatter([hb_25.alpha * L_reg], [hb_25.beta], color="#ff7f0e", edgecolor="black", s=95, zorder=5,
                marker="*", label=rf"Minimax $(\alpha^* L={hb_25.alpha*L_reg:.3f},\,\beta^*={hb_25.beta:.3f})$")
    ax1.set_xlim(0.02, 4.2)
    ax1.set_ylim(-0.95, 0.98)
    ax1.set_xlabel(r"Normalized Step Size $\alpha L$")
    ax1.set_ylabel(r"Momentum $\beta$")
    ax1.set_title(r"(a) Heavy Ball Spectral Radius ($\kappa = 25$)")
    ax1.legend(loc="lower right", frameon=True)
    fig.colorbar(cf, ax=ax1, label=r"$\max_{\lambda\in[\mu,L]}\rho(T(\lambda))$")

    ks = np.arange(n_iter + 1)
    ax2.semilogy(ks, np.maximum(res_gd.f_vals, 1e-18), label=f"GD optimal ({res_gd.f_vals[-1]:.2e})", lw=1.9)
    ax2.semilogy(ks, np.maximum(res_hb.f_vals, 1e-18), label=f"Heavy Ball ({res_hb.f_vals[-1]:.2e})", lw=2.0)
    ax2.semilogy(ks, np.maximum(res_nag.f_vals, 1e-18), label=f"NAG ({res_nag.f_vals[-1]:.2e})", lw=1.9)
    ax2.semilogy(ks, np.maximum(res_rnag.f_vals, 1e-18), "--", label=f"Restarted NAG ({res_rnag.f_vals[-1]:.2e})", lw=1.9)

    # Theoretical lines
    hb_bound = res_hb.f_vals[0] * (hb_p.spectral_radius ** (2.0 * ks)) * 4.0
    nag_bound = res_nag.f_vals[0] * (nag_p.lyapunov_contraction ** ks) * 2.0
    ax2.semilogy(ks, hb_bound, ":", color="#ff7f0e", lw=1.3, label=r"HB rate $\rho_*^{2k}$")
    ax2.semilogy(ks, nag_bound, ":", color="#2ca02c", lw=1.3, label=r"NAG rate $(1-1/\sqrt{\kappa})^k$")
    ax2.set_xlabel("Iteration $k$")
    ax2.set_ylabel(r"Objective Gap $f(x_k) - f^*$")
    ax2.set_title(r"(b) Ill-Conditioned Quadratic ($\kappa = 100,\,d=50$)")
    ax2.set_ylim(1e-16, 1e2)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_momentum_stability_region.png", dpi=240)
    plt.close(fig)

    return {
        "kappa_stability_panel": 25.0,
        "hb_kappa25_alpha_L": round(hb_25.alpha * L_reg, 6),
        "hb_kappa25_beta": round(hb_25.beta, 6),
        "hb_kappa25_rho": round(hb_25.spectral_radius, 6),
        "kappa_quadratic": 100.0,
        "n_iter": n_iter,
        "gd_final_gap": float(res_gd.f_vals[-1]),
        "hb_final_gap": float(res_hb.f_vals[-1]),
        "nag_final_gap": float(res_nag.f_vals[-1]),
        "restarted_nag_final_gap": float(res_rnag.f_vals[-1]),
        "restarted_nag_restarts": int(res_rnag.restarts),
    }


def make_fig2_limit_cycle() -> dict:
    """Fig 2: LRP piecewise-quadratic Heavy Ball 3-cycle vs NAG Lyapunov contraction."""
    lrp = LRPPiecewiseQuadratic()
    hb_p = heavy_ball_optimal_params(lrp.mu, lrp.L)
    nag_p = nag_optimal_params(lrp.mu, lrp.L)

    # Start at x0 = 3.3 (from rest x_{-1} = 3.3), which lies inside the attracting 3-cycle basin
    x0 = np.array([3.3])
    n_iter = 60
    res_hb = run_heavy_ball(lrp.value, lrp.grad, x0, alpha=hb_p.alpha, beta=hb_p.beta, n_iter=n_iter)
    res_nag = run_nag(lrp.value, lrp.grad, x0, alpha=nag_p.alpha, beta=nag_p.beta, n_iter=n_iter)

    # Compute exact NAG Lyapunov energy V_k along the NAG trajectory
    V_nag = []
    for k in range(n_iter + 1):
        x_k = res_nag.xs[k]
        x_prev = res_nag.xs[0] if k == 0 else res_nag.xs[k - 1]
        V_nag.append(nag_lyapunov_value(res_nag.f_vals[k], 0.0, x_k, x_prev, np.array([0.0]), lrp.mu, lrp.L))
    V_nag = np.array(V_nag)
    ks = np.arange(n_iter + 1)
    V_bound = V_nag[0] * (nag_p.lyapunov_contraction ** ks)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=240)

    ax1.semilogy(ks, np.maximum(res_hb.f_vals, 1e-18), "-o", ms=3.0, color="#d62728",
                 label=f"Heavy Ball (3-cycle gap ≈ {res_hb.f_vals[-1]:.3f})")
    ax1.semilogy(ks, np.maximum(res_nag.f_vals, 1e-18), color="#1f77b4", lw=2.0,
                 label=f"NAG $f(x_k)-f^*$ ({res_nag.f_vals[-1]:.2e})")
    ax1.semilogy(ks, np.maximum(V_nag, 1e-18), "--", color="#2ca02c", lw=1.9,
                 label=r"NAG Lyapunov $V_k$")
    ax1.semilogy(ks, V_bound, ":", color="black", lw=1.6,
                 label=r"Bound $(1-1/\sqrt{\kappa})^k V_0$ ($\kappa=25$)")
    ax1.set_xlabel("Iteration $k$")
    ax1.set_ylabel("Objective / Lyapunov Energy")
    ax1.set_title(r"(a) LRP Counterexample ($\mu=1,\,L=25$)")
    ax1.set_ylim(1e-6, 200.0)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.0)

    # Phase portrait (x_{k-1}, x_k)
    xs_1d = res_hb.xs[:, 0]
    ax2.plot(xs_1d[:-1], xs_1d[1:], "-o", ms=3.2, lw=1.1, color="#d62728", alpha=0.8, label="Heavy Ball trajectory")
    c0, c1, c2 = lrp.attracting_3cycle
    cyc_x = [c0, c1, c2, c0]
    cyc_y = [c1, c2, c0, c1]
    ax2.plot(cyc_x, cyc_y, "s-", color="black", ms=6.5, lw=1.6, label="Attracting 3-cycle (exact)")
    s0, s1, s2 = lrp.saddle_3cycle
    ax2.scatter([s0, s1, s2], [s1, s2, s0], marker="^", s=70, color="#ff7f0e", edgecolor="black", zorder=5,
                label="Unstable 3-cycle (saddle)")
    ax2.scatter([0.0], [0.0], marker="*", s=140, color="#2ca02c", edgecolor="black", zorder=6, label="Unique optimum $(0,0)$")
    ax2.set_xlabel(r"$x_{k-1}$")
    ax2.set_ylabel(r"$x_k$")
    ax2.set_title("(b) Phase-Space Limit Cycle vs. Optimum")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_heavy_ball_limit_cycle.png", dpi=240)
    plt.close(fig)

    last3 = sorted(float(v) for v in xs_1d[-3:])
    exact3 = sorted(lrp.attracting_3cycle)
    cycle_err = max(abs(a - b) for a, b in zip(last3, exact3))
    lyap_ratios = V_nag[1:] / np.maximum(V_nag[:-1], 1e-18)

    return {
        "hb_3cycle_last3_sorted": [round(v, 8) for v in last3],
        "hb_3cycle_exact_sorted": [round(v, 8) for v in exact3],
        "hb_3cycle_max_err": float(cycle_err),
        "nag_final_f": float(res_nag.f_vals[-1]),
        "nag_max_lyapunov_ratio": float(np.max(lyap_ratios)),
        "nag_theoretical_contraction": float(nag_p.lyapunov_contraction),
    }


def make_fig3_adaptive() -> dict:
    """Fig 3: Polyak step size vs GD & AdaGrad-Norm scale invariance."""
    rng = np.random.default_rng(7)
    d = 40
    eigs = np.geomspace(1.0, 50.0, d)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    A = 0.5 * ((Q * eigs) @ Q.T + ((Q * eigs) @ Q.T).T)
    mu, L = 1.0, 50.0
    x0 = np.ones(d) / np.sqrt(d)

    def f_q(x: np.ndarray) -> float:
        return 0.5 * float(x @ (A @ x))

    def g_q(x: np.ndarray) -> np.ndarray:
        return A @ x

    n_iter = 120
    res_polyak = run_polyak_step(f_q, g_q, x0, f_star=0.0, n_iter=n_iter)
    res_gd_opt = run_gd(f_q, g_q, x0, alpha=1.0 / L, n_iter=n_iter)
    res_gd_slow = run_gd(f_q, g_q, x0, alpha=0.2 / L, n_iter=n_iter)
    res_gd_over = run_gd(f_q, g_q, x0, alpha=2.05 / L, n_iter=n_iter)

    # Panel B: AdaGrad-Norm scale invariance on convex quadratic f_c(x) = c * 0.5 * ||B x||^2
    B = np.diag(np.geomspace(0.5, 4.0, 20))
    x0_b = np.ones(20) / np.sqrt(20)
    scales = [0.1, 1.0, 10.0]
    ada_res = {}
    gd_res = {}
    for c in scales:
        fc = lambda x, c=c: c * 0.5 * float(x @ (B @ x))
        gc = lambda x, c=c: c * (B @ x)
        ada_res[c] = run_adagrad_norm(fc, gc, x0_b, lr=1.2, b0=1e-4, n_iter=200)
        gd_res[c] = run_gd(fc, gc, x0_b, alpha=0.1, n_iter=200)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=240)
    ks = np.arange(n_iter + 1)
    d2_polyak = np.sum(res_polyak.xs ** 2, axis=1)
    d2_gd_opt = np.sum(res_gd_opt.xs ** 2, axis=1)
    d2_gd_slow = np.sum(res_gd_slow.xs ** 2, axis=1)
    d2_gd_over = np.sum(res_gd_over.xs ** 2, axis=1)

    ax1.semilogy(ks, np.maximum(d2_polyak, 1e-18), lw=2.2, color="#1f77b4",
                 label=f"Polyak step ({d2_polyak[-1]:.2e})")
    ax1.semilogy(ks, np.maximum(d2_gd_opt, 1e-18), lw=1.9, color="#2ca02c",
                 label=rf"GD $\alpha=1/L$ ({d2_gd_opt[-1]:.2e})")
    ax1.semilogy(ks, np.maximum(d2_gd_slow, 1e-18), "--", lw=1.6, color="#ff7f0e",
                 label=rf"GD under-tuned $0.2/L$")
    ax1.semilogy(ks, np.minimum(d2_gd_over, 1e6), ":", lw=1.6, color="#d62728",
                 label=rf"GD unstable $2.05/L$")
    ax1.semilogy(ks, d2_polyak[0] * ((1.0 - mu / L) ** ks), "k:", lw=1.3,
                 label=r"Bound $(1-\mu/L)^k \|x_0-x^*\|^2$")
    ax1.set_xlabel("Iteration $k$")
    ax1.set_ylabel(r"Squared Distance $\|x_k - x^*\|^2$")
    ax1.set_title(r"(a) Polyak Step Size vs. Tuned/Untuned GD ($\kappa=50$)")
    ax1.set_ylim(1e-12, 1e2)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.0)

    ks_b = np.arange(201)
    colors_c = {0.1: "#1f77b4", 1.0: "#2ca02c", 10.0: "#9467bd"}
    for c in scales:
        ax2.semilogy(ks_b, np.maximum(ada_res[c].f_vals / c, 1e-16), lw=2.0, color=colors_c[c],
                     label=f"AdaGrad-Norm ($c={c}$)")
        gd_norm_f = np.minimum(gd_res[c].f_vals / c, 1e4)
        ax2.semilogy(ks_b, np.maximum(gd_norm_f, 1e-16), "--", lw=1.4, color=colors_c[c], alpha=0.75,
                     label=f"Fixed GD ($c={c}$)")
    ax2.set_xlabel("Iteration $t$")
    ax2.set_ylabel(r"Normalized Suboptimality $(f(x_t)-f^*)/c$")
    ax2.set_title("(b) AdaGrad-Norm Scale Invariance Across $100\\times$ Rescaling")
    ax2.set_ylim(1e-10, 1e2)
    ax2.legend(loc="lower left", ncol=2, frameon=True, fontsize=7.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_polyak_adagrad_convergence.png", dpi=240)
    plt.close(fig)

    return {
        "polyak_final_d2": float(d2_polyak[-1]),
        "gd_opt_final_d2": float(d2_gd_opt[-1]),
        "polyak_bound_final": float(d2_polyak[0] * ((1.0 - mu / L) ** n_iter)),
        "adagrad_final_norm_gap": {str(c): float(ada_res[c].f_vals[-1] / c) for c in scales},
        "fixed_gd_c10_diverged": bool(gd_res[10.0].f_vals[-1] > 1e6),
    }


def make_fig4_mirror() -> dict:
    """Fig 4: Entropic Mirror Descent vs Euclidean PGD on the probability simplex."""
    dims = [10, 50, 200, 1000, 5000]
    n_iter = 300

    # Nonsmooth convex objective over Delta^{d-1} with exact f* = 0 at x* = (0.7, 0.3, 0, ..., 0)
    # and subgradients satisfying ||g||_inf = 1 and ||g||_2 = sqrt(d):
    # f(x) = |x_0 - 0.7| + |x_1 - 0.3| + sum_{i>=2} x_i
    def make_problem():
        def f(x: np.ndarray) -> float:
            return float(abs(x[0] - 0.7) + abs(x[1] - 0.3) + np.sum(x[2:]))

        def g(x: np.ndarray) -> np.ndarray:
            grad = np.ones_like(x)
            grad[0] = 1.0 if x[0] >= 0.7 else -1.0
            grad[1] = 1.0 if x[1] >= 0.3 else -1.0
            return grad

        return f, g

    emd_curve_1000 = None
    pgd_curve_1000 = None
    emd_avg_by_d = {}
    pgd_avg_by_d = {}

    for d in dims:
        f, g = make_problem()
        x0 = np.ones(d) / float(d)
        G_inf = 1.0
        # Theory-optimal constant step sizes for T=300:
        lr_emd = np.sqrt(2.0 * np.log(d) / n_iter) / G_inf
        lr_pgd = np.sqrt(2.0 / (d * n_iter)) / G_inf

        res_emd = run_entropic_mirror_descent(f, g, x0, lr=lr_emd, n_iter=n_iter)
        res_pgd = run_projected_gd_simplex(f, g, x0, lr=lr_pgd, n_iter=n_iter)

        # Ergodic running-average iterate gaps f(xbar_k) - f*
        emd_running_avg = np.cumsum(res_emd.xs[:-1], axis=0) / np.arange(1, n_iter + 1)[:, None]
        pgd_running_avg = np.cumsum(res_pgd.xs[:-1], axis=0) / np.arange(1, n_iter + 1)[:, None]
        gap_emd = np.array([f(xk) for xk in emd_running_avg])
        gap_pgd = np.array([f(xk) for xk in pgd_running_avg])

        emd_avg_by_d[d] = float(gap_emd[-1])
        pgd_avg_by_d[d] = float(gap_pgd[-1])

        if d == 1000:
            emd_curve_1000 = gap_emd
            pgd_curve_1000 = gap_pgd

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=240)
    ks = np.arange(1, n_iter + 1)
    ax1.semilogy(ks, emd_curve_1000, lw=2.2, color="#1f77b4",
                 label=f"Entropic Mirror Descent ({emd_curve_1000[-1]:.3e})")
    ax1.semilogy(ks, pgd_curve_1000, lw=2.2, color="#d62728",
                 label=f"Euclidean Projected GD ({pgd_curve_1000[-1]:.3e})")
    ax1.set_xlabel("Iteration $t$")
    ax1.set_ylabel(r"Average-Iterate Gap $f(\bar{x}_t) - f^*$")
    ax1.set_title(r"(a) Simplex Subgradient Optimization ($d = 1000$)")
    ax1.legend(loc="upper right", frameon=True)

    d_arr = np.array(dims, dtype=float)
    emd_vals = [emd_avg_by_d[d] for d in dims]
    pgd_vals = [pgd_avg_by_d[d] for d in dims]
    ax2.loglog(d_arr, emd_vals, "o-", lw=2.1, color="#1f77b4", label="Entropic MD (avg gap)")
    ax2.loglog(d_arr, pgd_vals, "s-", lw=2.1, color="#d62728", label="Euclidean PGD (avg gap)")
    ax2.loglog(d_arr, 0.045 * np.sqrt(np.log(d_arr)), ":", color="#1f77b4", lw=1.4, label=r"$O(\sqrt{\ln d})$ slope")
    ax2.loglog(d_arr, 0.012 * np.sqrt(d_arr), ":", color="#d62728", lw=1.4, label=r"$O(\sqrt{d})$ slope")
    ax2.set_xlabel("Simplex Dimension $d$")
    ax2.set_ylabel(r"Average-Iterate Gap ($T=300$)")
    ax2.set_title(r"(b) Dimension Scaling: $\sqrt{\ln d}$ vs. $\sqrt{d}$")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_mirror_vs_euclidean_simplex.png", dpi=240)
    plt.close(fig)

    return {
        "n_iter": n_iter,
        "dims": dims,
        "emd_final_by_d": {str(d): emd_avg_by_d[d] for d in dims},
        "pgd_final_by_d": {str(d): pgd_avg_by_d[d] for d in dims},
        "d5000_speedup_ratio": float(pgd_avg_by_d[5000] / max(emd_avg_by_d[5000], 1e-16)),
        "d1000_speedup_ratio": float(pgd_avg_by_d[1000] / max(emd_avg_by_d[1000], 1e-16)),
    }


def make_fig5_spectral_svrg() -> dict:
    """Fig 5: Chebyshev & CG vs minimax bound (kappa=400), and SVRG vs GD/SGD."""
    rng = np.random.default_rng(99)
    n_mat = 80
    mu, L = 1.0, 400.0
    kappa = L / mu
    # Place Chebyshev-spaced eigenvalues in [mu, L] so spectrum is dense and adversarial
    theta = np.linspace(0.0, np.pi, n_mat)
    eigs = 0.5 * (L + mu) - 0.5 * (L - mu) * np.cos(theta)
    Q, _ = np.linalg.qr(rng.standard_normal((n_mat, n_mat)))
    A = (Q * eigs) @ Q.T
    A = 0.5 * (A + A.T)
    x_true = rng.standard_normal(n_mat)
    b = A @ x_true
    x0 = np.zeros(n_mat)

    n_iter = 60
    res_cheb = run_chebyshev_iteration(A, b, x0, mu=mu, L=L, n_iter=n_iter, x_star=x_true)
    res_cg = run_conjugate_gradient(A, b, x0, n_iter=n_iter, tol=1e-15, x_star=x_true)
    # GD A-norm error on same system
    res_gd = run_gd(
        lambda x: 0.5 * float(x @ (A @ x)) - float(b @ x),
        lambda x: A @ x - b,
        x0,
        alpha=2.0 / (L + mu),
        n_iter=n_iter,
    )
    gd_a_err = np.array([np.sqrt(max(0.0, float((xk - x_true) @ (A @ (xk - x_true))))) for xk in res_gd.xs])
    ks = np.arange(n_iter + 1)
    cheb_bound = np.array([chebyshev_theoretical_bound(kappa, int(k)) for k in ks])

    # Panel B: SVRG vs Full GD vs SGD on finite-sum ridge regression
    n_samples, d_feat = 1200, 30
    cov_eigs = np.geomspace(0.01, 1.0, d_feat)
    U_cov, _ = np.linalg.qr(rng.standard_normal((d_feat, d_feat)))
    X = rng.standard_normal((n_samples, d_feat)) @ (U_cov * np.sqrt(cov_eigs))
    # Normalize each sample row to unit L2 norm so L_max = 1 + reg is tightly controlled
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    w_gen = rng.standard_normal(d_feat)
    y = X @ w_gen + 0.05 * rng.standard_normal(n_samples)
    reg = 0.025

    # Compute exact minimizer and Lipschitz/strong convexity constants
    H_full = (X.T @ X) / float(n_samples) + reg * np.eye(d_feat)
    w_star = np.linalg.solve(H_full, (X.T @ y) / float(n_samples))
    f_star = 0.5 * float(np.mean((X @ w_star - y) ** 2)) + 0.5 * reg * float(np.dot(w_star, w_star))
    mu_fs = float(np.min(np.linalg.eigvalsh(H_full)))
    L_max = float(np.max(np.sum(X * X, axis=1)) + reg)
    L_full = float(np.max(np.linalg.eigvalsh(H_full)))

    w0 = np.zeros(d_feat)
    lr_svrg = 1.0 / (10.0 * L_max)
    m_epoch = 2 * n_samples
    n_epochs = 10
    rho_svrg_theory = svrg_theoretical_epoch_factor(mu_fs, L_max, lr_svrg, m_epoch)

    svrg_res = run_svrg(X, y, reg, w0, lr=lr_svrg, epoch_len=m_epoch, n_epochs=n_epochs, seed=11)
    gd_steps = int(svrg_res.grad_evals[-1] // n_samples)
    gd_fs = run_full_gd(X, y, reg, w0, lr=1.0 / L_full, n_steps=gd_steps)
    sgd_const = run_sgd(X, y, reg, w0, lr0=lr_svrg, n_steps=int(svrg_res.grad_evals[-1]), record_every=500, seed=11)
    sgd_dec = run_sgd(X, y, reg, w0, lr0=0.25 / L_max, n_steps=int(svrg_res.grad_evals[-1]),
                      record_every=500, seed=11, decay=0.002)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=240)
    ax1.semilogy(ks, np.maximum(gd_a_err / gd_a_err[0], 1e-16), color="#d62728", lw=1.9,
                 label=f"GD optimal ({gd_a_err[-1]/gd_a_err[0]:.2e})")
    ax1.semilogy(ks, np.maximum(res_cheb.a_errors / res_cheb.a_errors[0], 1e-16), color="#1f77b4", lw=2.1,
                 label=f"Chebyshev ({res_cheb.a_errors[-1]/res_cheb.a_errors[0]:.2e})")
    ax1.semilogy(np.arange(res_cg.a_errors.size), np.maximum(res_cg.a_errors / res_cg.a_errors[0], 1e-16),
                 "--", color="#2ca02c", lw=2.1, label=f"CG ({res_cg.a_errors[-1]/res_cg.a_errors[0]:.2e})")
    ax1.semilogy(ks, cheb_bound, ":", color="black", lw=1.5, label=r"Minimax bound $1/T_k(\frac{\kappa+1}{\kappa-1})$")
    ax1.set_xlabel("Iteration $k$")
    ax1.set_ylabel(r"Normalized $A$-Norm Error $\|x_k-x^*\|_A / \|x_0-x^*\|_A$")
    ax1.set_title(r"(a) Spectral Acceleration ($\kappa = 400,\,n=80$)")
    ax1.set_ylim(1e-7, 2.0)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.0)

    svrg_epochs = svrg_res.grad_evals / float(n_samples)
    gd_epochs = gd_fs.grad_evals / float(n_samples)
    sgd_c_epochs = sgd_const.grad_evals / float(n_samples)
    sgd_d_epochs = sgd_dec.grad_evals / float(n_samples)

    ax2.semilogy(svrg_epochs, np.maximum(svrg_res.f_vals - f_star, 1e-16), "o-", ms=4, lw=2.1, color="#1f77b4",
                 label=f"SVRG ({svrg_res.f_vals[-1] - f_star:.2e})")
    ax2.semilogy(gd_epochs, np.maximum(gd_fs.f_vals - f_star, 1e-16), lw=2.0, color="#2ca02c",
                 label=f"Full GD ({gd_fs.f_vals[-1] - f_star:.2e})")
    ax2.semilogy(sgd_c_epochs, np.maximum(sgd_const.f_vals - f_star, 1e-16), "--", lw=1.6, color="#ff7f0e",
                 label="SGD (constant step)")
    ax2.semilogy(sgd_d_epochs, np.maximum(sgd_dec.f_vals - f_star, 1e-16), ":", lw=1.7, color="#d62728",
                 label="SGD (decaying step)")
    ax2.set_xlabel("Effective Data Passes (Gradient Evals / $n$)")
    ax2.set_ylabel(r"Suboptimality $F(w) - F(w^*)$")
    ax2.set_title(r"(b) Finite-Sum Ridge Regression ($n=1200,\,d=30$)")
    ax2.set_ylim(1e-16, 10.0)
    ax2.legend(loc="lower left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_chebyshev_cg_svrg.png", dpi=240)
    plt.close(fig)

    return {
        "cheb_kappa": kappa,
        "cheb_k60_rel_err": float(res_cheb.a_errors[-1] / res_cheb.a_errors[0]),
        "cheb_k60_bound": float(cheb_bound[-1]),
        "cg_k60_rel_err": float(res_cg.a_errors[-1] / res_cg.a_errors[0]),
        "gd_k60_rel_err": float(gd_a_err[-1] / gd_a_err[0]),
        "svrg_rho_theory": float(rho_svrg_theory),
        "svrg_final_gap": float(svrg_res.f_vals[-1] - f_star),
        "gd_fs_final_gap": float(gd_fs.f_vals[-1] - f_star),
        "sgd_const_final_gap": float(sgd_const.f_vals[-1] - f_star),
    }


def make_fig6_jacobi() -> dict:
    """Fig 6: Jacobi scaling huge speedup vs exact 3x3 worsening & van der Sluis bound."""
    rng = np.random.default_rng(2026)
    n = 50
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    B0 = (Q * np.linspace(1.0, 4.0, n)) @ Q.T
    scales = np.geomspace(1.0, 1e3, n)
    D = np.diag(scales)
    A_bad = D @ B0 @ D
    A_bad = 0.5 * (A_bad + A_bad.T)
    x_true = rng.standard_normal(n)
    b_bad = A_bad @ x_true

    d_inv_sqrt, B_jac, kA_bad, kB_jac = jacobi_precondition(A_bad)
    cg_raw = run_conjugate_gradient(A_bad, b_bad, np.zeros(n), n_iter=60, tol=1e-12, x_star=x_true)
    # Solve B z = D^{-1/2} b with x = D^{-1/2} z
    z_star = x_true / d_inv_sqrt
    cg_jac = run_conjugate_gradient(B_jac, d_inv_sqrt * b_bad, np.zeros(n), n_iter=60, tol=1e-12, x_star=z_star)

    # Panel B: 3x3 exact worsening counterexample + 300 random 5x5 SPD matrices verifying van der Sluis
    A_ce, B_ce, kA_ce, kB_ce = jacobi_worsening_counterexample()
    ratios = []
    n_rand = 5
    for _ in range(300):
        M = rng.standard_normal((n_rand, n_rand))
        S = M.T @ M + 0.2 * np.eye(n_rand)
        _, _, k_orig, k_jac = jacobi_precondition(S)
        ratios.append(k_jac / k_orig)
    ratios = np.array(ratios)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=240)
    ax1.semilogy(np.arange(cg_raw.a_errors.size), np.maximum(cg_raw.a_errors / cg_raw.a_errors[0], 1e-14),
                 color="#d62728", lw=2.0, label=rf"Raw CG ($\kappa={kA_bad:.2e}$)")
    ax1.semilogy(np.arange(cg_jac.a_errors.size), np.maximum(cg_jac.a_errors / cg_jac.a_errors[0], 1e-14),
                 color="#1f77b4", lw=2.2, label=rf"Jacobi-PCG ($\kappa={kB_jac:.2f}$)")
    ax1.set_xlabel("CG Iteration $k$")
    ax1.set_ylabel("Normalized Energy Error")
    ax1.set_title(r"(a) Poorly Scaled SPD System ($n=50$)")
    ax1.legend(loc="upper right", frameon=True)

    ax2.hist(ratios, bins=24, color="#4c72b0", edgecolor="white", alpha=0.85,
             label=r"300 random $5\times 5$ SPD ($\kappa(B)/\kappa(A)$)")
    ax2.axvline(1.0, color="black", ls="--", lw=1.6, label="Break-even $\\kappa(B)=\\kappa(A)$")
    ce_ratio = kB_ce / kA_ce
    ax2.axvline(ce_ratio, color="#d62728", ls="-", lw=2.0,
                label=rf"Exact $3\times 3$ counterexample ({ce_ratio:.4f})")
    ax2.set_xlabel(r"Condition Ratio $\kappa(D^{-1/2} A D^{-1/2}) / \kappa(A)$")
    ax2.set_ylabel("Count")
    ax2.set_title(r"(b) When Jacobi Helps vs. Hurts ($n=5$ & $3\times 3$ Counterexample)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_jacobi_preconditioning_bounds.png", dpi=240)
    plt.close(fig)

    return {
        "scaled_50x50_kappa_raw": float(kA_bad),
        "scaled_50x50_kappa_jacobi": float(kB_jac),
        "scaled_50x50_speedup": float(kA_bad / kB_jac),
        "cg_raw_iters": int(cg_raw.a_errors.size - 1),
        "cg_jacobi_iters": int(cg_jac.a_errors.size - 1),
        "counterexample_kappa_A": float(kA_ce),
        "counterexample_kappa_B": float(kB_ce),
        "counterexample_ratio": float(ce_ratio),
        "rand_5x5_pct_improved": float(100.0 * np.mean(ratios < 1.0)),
        "rand_5x5_max_ratio": float(np.max(ratios)),
    }


def main() -> None:
    sym_report = run_all_symbolic_verifications()
    if not sym_report["all_passed"]:
        raise RuntimeError("Symbolic verification failed!")

    summary = {
        "symbolic_verifications": sym_report,
        "paper1_fig1": make_fig1_momentum(),
        "paper1_fig2": make_fig2_limit_cycle(),
        "paper2_fig3": make_fig3_adaptive(),
        "paper2_fig4": make_fig4_mirror(),
        "paper3_fig5": make_fig5_spectral_svrg(),
        "paper3_fig6": make_fig6_jacobi(),
    }

    out_path = FIG_DIR / "benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Generated 6 figures and {out_path}")


if __name__ == "__main__":
    main()
