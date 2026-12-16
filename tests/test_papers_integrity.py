"""Automated integrity tests for compiled PDFs, Unicode glyph coverage, links, and placeholders."""

from __future__ import annotations

import importlib.util
import re
import unittest
from pathlib import Path

import matplotlib
from fontTools.ttLib import TTFont
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PAPERS_DIR = ROOT / "papers"


def _load_cmap(font_path: Path) -> set[int]:
    font = TTFont(str(font_path))
    cmap: set[int] = set()
    for table in font["cmap"].tables:
        if table.isUnicode():
            cmap.update(table.cmap.keys())
    return cmap


def _load_build_papers_module():
    spec = importlib.util.spec_from_file_location("build_papers", PAPERS_DIR / "build_papers.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPapersAndRepoIntegrity(unittest.TestCase):
    """Verify PDF formatting, glyph completeness, markdown links, and zero leftover placeholders."""

    PDF_NAMES = (
        "paper1_momentum_stability.pdf",
        "paper2_adaptive_mirror_bounds.pdf",
        "paper3_spectral_chebyshev_svrg.pdf",
    )

    def test_pdfs_and_tex_exist_with_balanced_pages_and_clean_prose(self) -> None:
        for pdf_name in self.PDF_NAMES:
            pdf_path = PAPERS_DIR / pdf_name
            tex_path = PAPERS_DIR / pdf_name.replace(".pdf", ".tex")
            self.assertTrue(pdf_path.exists(), f"Missing {pdf_path}")
            self.assertTrue(tex_path.exists(), f"Missing {tex_path}")
            self.assertGreater(pdf_path.stat().st_size, 100_000)

            reader = PdfReader(str(pdf_path))
            self.assertEqual(len(reader.pages), 3, f"Expected 3 pages for {pdf_name}, got {len(reader.pages)}")
            full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
            self.assertGreater(len(full_text), 2000)
            self.assertNotIn("**", full_text, f"Raw Python exponent '**' leaked into {pdf_name}")
            self.assertNotIn("['1'", full_text, f"Raw Python list literal leaked into {pdf_name}")
            self.assertNotIn("\ufffd", full_text, f"Unicode replacement char leaked into {pdf_name}")

    def test_dejavu_font_glyph_coverage_after_fallback(self) -> None:
        ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        serif_cmaps = [
            _load_cmap(ttf_dir / "DejaVuSerif.ttf"),
            _load_cmap(ttf_dir / "DejaVuSerif-Bold.ttf"),
            _load_cmap(ttf_dir / "DejaVuSerif-Italic.ttf"),
        ]
        sans_cmap = _load_cmap(ttf_dir / "DejaVuSans.ttf")

        mod = _load_build_papers_module()
        build_src = (PAPERS_DIR / "build_papers.py").read_text(encoding="utf-8")
        non_ascii_chars = {ch for ch in build_src if ord(ch) > 127}

        for ch in non_ascii_chars:
            if mod.SANS_FALLBACK_RE.match(ch):
                self.assertIn(ord(ch), sans_cmap, f"Fallback char {ch!r} missing from DejaVuSans")
            else:
                for idx, cmap in enumerate(serif_cmaps):
                    self.assertIn(ord(ch), cmap, f"Char {ch!r} (U+{ord(ch):04X}) missing from serif face {idx}")

    def test_markdown_links_and_no_placeholders(self) -> None:
        md_files = [ROOT / "README.md", ROOT / "README_ZH.md", ROOT / "GITHUB_PUBLISH_GUIDE.md"]
        for md in md_files:
            txt = md.read_text(encoding="utf-8")
            self.assertNotIn("<your-username>", txt, f"Unreplaced placeholder in {md.name}")
            for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", txt):
                target = match.group(1)
                if target.startswith(("http://", "https://", "#")):
                    continue
                resolved = (md.parent / target.split("#")[0]).resolve()
                self.assertTrue(resolved.exists(), f"Broken relative link {target!r} in {md.name}")


if __name__ == "__main__":
    unittest.main()
