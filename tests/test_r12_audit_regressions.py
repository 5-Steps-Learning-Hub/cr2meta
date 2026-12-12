"""Regression tests for R12 audit verification findings (ISS-70 compound hat/tilde/bar accents in DOCX and PDF)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest
import xml.etree.ElementTree as ET
import zipfile

REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
_HAS_PYTHON_DOCX = importlib.util.find_spec("docx") is not None
_HAS_FITZ = importlib.util.find_spec("fitz") is not None

_MALFORMED_ACCENT_CONCAT_RE = re.compile(r"(?:β|γ|θ|τ|ω|M|K|C|F|B|D|V|c|r|v)(?:hat|tilde|bar)")
_ACCENT_WORD_TOKEN_RE = re.compile(r"(?:^|[^A-Za-z])(?:hat|tilde|bar)(?:$|[^A-Za-z])", flags=re.IGNORECASE)


def _scan_docx_for_accent_defects(docx_path: Path) -> tuple[list[dict[str, object]], set[str], list[str]]:
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(docx_path, "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))

    bad: list[dict[str, object]] = []
    seen_accents: set[str] = set()
    para_texts: list[str] = []

    for p_idx, par in enumerate(root.iter(w_ns + "p")):
        pPr = par.find(w_ns + "pPr")
        is_code = pPr is not None and pPr.find(w_ns + "shd") is not None
        p_txt = "".join((node.text or "") for node in par.iter(w_ns + "t"))
        para_texts.append(p_txt)
        if is_code:
            continue

        if _MALFORMED_ACCENT_CONCAT_RE.search(p_txt):
            bad.append({"paragraph": p_idx, "kind": "concat_prose", "context": p_txt[:240]})

        for run in par.iter(w_ns + "r"):
            r_txt = "".join((node.text or "") for node in run.iter(w_ns + "t"))
            v_align = next((node.get(w_ns + "val") for node in run.iter(w_ns + "vertAlign")), None)
            if r_txt in {"hat", "tilde", "bar"} or (v_align is not None and _ACCENT_WORD_TOKEN_RE.search(r_txt)):
                bad.append(
                    {
                        "paragraph": p_idx,
                        "kind": "literal_script_run",
                        "literal_word": r_txt,
                        "vertical_alignment": v_align,
                        "context": p_txt[:240],
                    }
                )
            for req_sym in (
                "β\u0302",
                "γ\u0302",
                "θ\u0302",
                "τ\u0302",
                "ω\u0302",
                "M\u0303",
                "F\u0303",
                "K\u0303",
                "C\u0303",
                "B\u0303",
                "D\u0303",
                "V\u0303",
                "C\u0302",
                "c\u0303",
                "r\u0303",
                "v\u0304",
            ):
                if req_sym in r_txt:
                    seen_accents.add(req_sym)

    return bad, seen_accents, para_texts


class TestR12AuditRegressions(unittest.TestCase):
    """Verify compound hat/tilde/bar math symbols render as Unicode combining accents without literal script runs."""

    def test_01_iss70_compound_accent_tokenizer_and_build_guard(self) -> None:
        """ISS-70: _COMPOUND_BASES takes precedence over single-letter bases; build guard rejects literal hat/tilde runs."""
        ms_builder = PROJECT_DIR / "manuscript" / "build_manuscript.py"
        if not (_HAS_PYTHON_DOCX and ms_builder.is_file()):
            self.skipTest("Full-checkout manuscript builder or python-docx not present.")

        import docx

        sys.path.insert(0, str(PROJECT_DIR / "manuscript"))
        try:
            from build_manuscript import _populate_rich_runs, tokenize_inline_math_prose
        finally:
            if sys.path and sys.path[0] == str(PROJECT_DIR / "manuscript"):
                sys.path.pop(0)

        expected_cases = (
            ("beta_hat", [("β\u0302", "math_bi")]),
            ("beta_hat_1", [("β\u0302", "math_bi"), ("1", "sub")]),
            ("gamma_hat", [("γ\u0302", "math_bi")]),
            ("theta_hat", [("θ\u0302", "math_bi")]),
            ("tau_hat^2", [("τ\u0302", "math_i"), ("2", "sup")]),
            ("tau_hat_CE^2", [("τ\u0302", "math_i"), ("CE", "sub"), ("2", "sup")]),
            ("omega_hat_HE^2", [("ω\u0302", "math_i"), ("HE", "sub"), ("2", "sup")]),
            ("M_tilde", [("M\u0303", "math_b")]),
            ("F_tilde_j", [("F\u0303", "math_b"), ("j", "isub")]),
            ("K_tilde_Phi", [("K\u0303", "math_b"), ("Φ", "sub")]),
            ("C_tilde", [("C\u0303", "math_b")]),
            ("C_tilde_orth", [("C\u0303", "math_b"), ("orth", "sub")]),
            ("B_tilde_j", [("B\u0303", "math_b"), ("j", "isub")]),
            ("D_tilde_{Phi,k}", [("D\u0303", "math_b"), ("Φ,k", "sub")]),
            ("V_tilde^{model}", [("V\u0303", "math_b"), ("model", "sup")]),
            ("C_hat_{j,r_j}", [("C\u0302", "math_b"), ("j,rⱼ", "sub")]),
            ("c_tilde_unit", [("c\u0303", "math_b"), ("unit", "sub")]),
            ("r_tilde_j", [("r\u0303", "math_b"), ("j", "isub")]),
            ("v_bar_j", [("v\u0304", "math_i"), ("j", "isub")]),
        )
        for src_expr, exp_toks in expected_cases:
            self.assertEqual(tokenize_inline_math_prose(src_expr), exp_toks, msg=f"Mismatch on {src_expr!r}")

        # Negative control: any unregistered <letter>_hat / <letter>_tilde / <letter>_bar MUST fail fast at build time
        for malformed_expr in ("q_hat = 1", "H_tilde = 0", "z_bar = 0"):
            d_tmp = docx.Document()
            p_tmp = d_tmp.add_paragraph()
            with self.assertRaises(ValueError, msg=f"Build guard failed to reject {malformed_expr!r}"):
                _populate_rich_runs(p_tmp, malformed_expr)

    def test_02_iss70_docx_xml_and_rendered_pdf_zero_literal_hat_tilde_bar_runs(self) -> None:
        """ISS-70: DOCX XML (and LibreOffice PDF when soffice is present) has zero literal hat/tilde/bar runs."""
        docx_p = PROJECT_DIR / "manuscript" / "Kuznetsov_2026_cr2meta_F1000Research_Manuscript.docx"
        if not docx_p.is_file():
            self.skipTest("Manuscript DOCX not present in standalone repo-only checkout.")

        bad, seen_accents, para_texts = _scan_docx_for_accent_defects(docx_p)
        self.assertEqual(bad, [], msg=f"Malformed literal hat/tilde/bar runs found in DOCX: {bad[:5]}")

        required_accents = {
            "β\u0302",
            "γ\u0302",
            "θ\u0302",
            "τ\u0302",
            "ω\u0302",
            "M\u0303",
            "F\u0303",
            "K\u0303",
            "C\u0303",
            "B\u0303",
            "D\u0303",
            "V\u0303",
            "C\u0302",
            "c\u0303",
            "r\u0303",
            "v\u0304",
        }
        self.assertEqual(seen_accents, required_accents)

        # Verify specific affected paragraphs from ISS-70 contain proper combining accents
        joined_all = "\n".join(para_texts)
        for req_phrase in (
            "β\u0302 = M",
            "gKKT(θ\u0302)",
            "bread matrix M\u0303 =",
            "γ\u0302 = γOLS",
            "gives F\u0303j =",
            "K\u0303Φ =",
            "maps C\u0303 = C RX",
            "(β\u0302 = 0.4884)",
        ):
            self.assertIn(req_phrase, joined_all, msg=f"Expected accented phrase {req_phrase!r} missing from DOCX")

        # Negative control on XML scanner: injecting a literal subscript 'hat' run MUST be detected
        with tempfile.TemporaryDirectory() as td:
            mut_docx = Path(td) / "mut_hat.docx"
            w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            with zipfile.ZipFile(docx_p, "r") as zin, zipfile.ZipFile(mut_docx, "w", zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if info.filename == "word/document.xml":
                        rt = ET.fromstring(raw)
                        first_p = next(rt.iter(w_ns + "p"))
                        r_el = ET.SubElement(first_p, w_ns + "r")
                        rpr_el = ET.SubElement(r_el, w_ns + "rPr")
                        ET.SubElement(rpr_el, w_ns + "vertAlign", {w_ns + "val": "subscript"})
                        t_el = ET.SubElement(r_el, w_ns + "t")
                        t_el.text = "hat"
                        raw = ET.tostring(rt, encoding="utf-8", xml_declaration=True)
                    zout.writestr(info, raw)
            bad_mut, _, _ = _scan_docx_for_accent_defects(mut_docx)
            self.assertEqual(len(bad_mut), 1)

        # Rendered PDF verification whenever LibreOffice + PyMuPDF (fitz) or pdftotext are available on the host
        soffice_bin = shutil.which("soffice") or shutil.which("libreoffice")
        pdftotext_bin = shutil.which("pdftotext")
        if soffice_bin and (_HAS_FITZ or pdftotext_bin):
            with tempfile.TemporaryDirectory() as td_pdf:
                td_p = Path(td_pdf)
                profile_uri = (td_p / "lo_profile").as_uri()
                src_copy = td_p / docx_p.name
                shutil.copy2(docx_p, src_copy)
                subprocess.run(
                    [
                        soffice_bin,
                        "--headless",
                        f"-env:UserInstallation={profile_uri}",
                        "--convert-to",
                        "pdf",
                        "--outdir",
                        str(td_p),
                        str(src_copy),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                pdf_p = td_p / (docx_p.stem + ".pdf")
                self.assertTrue(pdf_p.is_file())
                if _HAS_FITZ:
                    import fitz  # type: ignore[import-not-found]

                    with fitz.open(pdf_p) as pdf_doc:
                        pdf_text = "\n".join(pg.get_text() for pg in pdf_doc)
                else:
                    assert pdftotext_bin is not None
                    p_txt = subprocess.run(
                        [pdftotext_bin, str(pdf_p), "-"],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    pdf_text = p_txt.stdout

                self.assertIsNone(
                    _MALFORMED_ACCENT_CONCAT_RE.search(pdf_text),
                    msg="Rendered PDF contains malformed literal hat/tilde/bar text!",
                )
                pdf_nfd = unicodedata.normalize("NFD", pdf_text)
                for req_pdf_sym in ("β\u0302", "γ\u0302", "θ\u0302", "M\u0303", "F\u0303", "K\u0303", "C\u0303"):
                    self.assertIn(req_pdf_sym, pdf_nfd, msg=f"Rendered PDF missing accented symbol {req_pdf_sym!r}")


if __name__ == "__main__":
    unittest.main()
