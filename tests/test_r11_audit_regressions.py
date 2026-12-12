"""Regression tests for R11 audit verification findings (ISS-05, ISS-14, ISS-60, ISS-68, ISS-69)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
SRC_DIR = REPO_DIR / "src"
R_SCRIPT_FILE = REPO_DIR / "r" / "cr2meta.R"
_HAS_PYTHON_DOCX = importlib.util.find_spec("docx") is not None

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (  # noqa: E402
    contrast_test,
    fit_cr2meta,
    prediction_interval,
    resolve_rscript,
)


def _run_r_snippet(r_code: str, env: dict[str, str] | None = None) -> str:
    r_exe = resolve_rscript()
    full_code = f'source("{R_SCRIPT_FILE.as_posix()}")\n' + r_code
    with tempfile.TemporaryDirectory() as td:
        script_p = Path(td) / "r11_snippet.R"
        with open(script_p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(full_code)
        proc = subprocess.run(
            [r_exe, "--vanilla", str(script_p)],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        return proc.stdout


def _stage_project_sandbox(sandbox: Path, revision: str = "R11") -> str:
    sys.path.insert(0, str(PROJECT_DIR))
    try:
        from finalize_doi import (
            CURRENT_DEFAULT_DOI,
            EXPECTED_MANUSCRIPT_MANIFEST,
            EXPECTED_REPO_MANIFEST,
            validate_directory_manifest,
        )
    finally:
        if sys.path and sys.path[0] == str(PROJECT_DIR):
            sys.path.pop(0)

    repo_files = validate_directory_manifest(REPO_DIR, EXPECTED_REPO_MANIFEST, "repo")
    ms_files = validate_directory_manifest(PROJECT_DIR / "manuscript", EXPECTED_MANUSCRIPT_MANIFEST, "manuscript")
    for rel, src_p in repo_files:
        dst_p = sandbox / "repo" / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
    for rel, src_p in ms_files:
        dst_p = sandbox / "manuscript" / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
    shutil.copy2(PROJECT_DIR / "finalize_doi.py", sandbox / "finalize_doi.py")
    (sandbox / "audit").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_DIR / "audit" / "build_packages.py", sandbox / "audit" / "build_packages.py")
    shutil.copy2(PROJECT_DIR / "audit" / "verify_all.py", sandbox / "audit" / "verify_all.py")
    shutil.copy2(
        PROJECT_DIR / "audit" / "cross_host_benchmark_receipt.json",
        sandbox / "audit" / "cross_host_benchmark_receipt.json",
    )

    with open(sandbox / "audit" / f"SELF_AUDIT_{revision}.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "revision": revision,
                    "zenodo_doi": CURRENT_DEFAULT_DOI,
                    "zenodo_url": f"https://doi.org/{CURRENT_DEFAULT_DOI}",
                    "doi_archive_and_hygiene": {
                        "zenodo_doi": CURRENT_DEFAULT_DOI,
                        "zenodo_release_zip_sha256": "0" * 64,
                        "zenodo_release_zip_bytes": 0,
                    },
                },
                indent=2,
            )
            + "\n"
        )
    subprocess.run(
        [sys.executable, "-W", "error", str(sandbox / "finalize_doi.py"), "--no-rebuild-docx"],
        cwd=str(sandbox),
        check=True,
        capture_output=True,
        text=True,
    )
    return CURRENT_DEFAULT_DOI


def _inject_docx_hyperlink(
    docx_p: Path,
    paragraph_predicate,
    target_url: str,
    replace_visible_text: tuple[str, str] | None = None,
) -> int:
    """Wrap matching paragraph run(s) in a <w:hyperlink> with an External relationship in document.xml.rels."""
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    pkg_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"

    buf = io.BytesIO()
    hits = 0
    with zipfile.ZipFile(docx_p, "r") as zin:
        doc_root = ET.fromstring(zin.read("word/document.xml"))
        rels_root = ET.fromstring(zin.read("word/_rels/document.xml.rels"))

        parent_map = {child: parent for parent in doc_root.iter() for child in parent}
        for par in doc_root.iter(w_ns + "p"):
            txt = "".join((t.text or "") for t in par.iter(w_ns + "t"))
            if not paragraph_predicate(txt):
                continue
            target_run = None
            for run in list(par.iter(w_ns + "r")):
                r_txt = "".join((t.text or "") for t in run.iter(w_ns + "t"))
                if "https://doi.org/" in r_txt or target_run is None:
                    target_run = run
                    if "https://doi.org/" in r_txt:
                        break
            assert target_run is not None
            if replace_visible_text is not None:
                old_s, new_s = replace_visible_text
                replaced = False
                for t_el in par.iter(w_ns + "t"):
                    if t_el.text and old_s in t_el.text:
                        t_el.text = t_el.text.replace(old_s, new_s, 1)
                        replaced = True
                        break
                assert replaced, f"Expected visible substring {old_s!r} in paragraph {txt!r}"

            rid = f"rIdTestLink{hits + 1}"
            run_parent = parent_map[target_run]
            run_idx = list(run_parent).index(target_run)
            run_parent.remove(target_run)
            hl_el = ET.Element(w_ns + "hyperlink", {r_ns + "id": rid})
            hl_el.append(target_run)
            run_parent.insert(run_idx, hl_el)
            ET.SubElement(
                rels_root,
                pkg_ns + "Relationship",
                {
                    "Id": rid,
                    "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                    "Target": target_url,
                    "TargetMode": "External",
                },
            )
            hits += 1
            break

        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                if info.filename == "word/document.xml":
                    data = ET.tostring(doc_root, encoding="utf-8", xml_declaration=True)
                elif info.filename == "word/_rels/document.xml.rels":
                    data = ET.tostring(rels_root, encoding="utf-8", xml_declaration=True)
                else:
                    data = zin.read(info.filename)
                zout.writestr(info, data)
    docx_p.write_bytes(buf.getvalue())
    return hits


def _ref_ldexp_ieee754(val: float, exp_i: int) -> float:
    if val == 0.0 or not math.isfinite(val):
        return val
    m, e = math.frexp(val)
    te = e + int(exp_i)
    if te > 1024:
        return math.copysign(float("inf"), val)
    if te < -1075:
        return math.copysign(0.0, val)
    return math.ldexp(m, te)


class TestR11AuditRegressions(unittest.TestCase):
    """Regression suite for R11 fixes (ISS-05, ISS-14, ISS-60, ISS-68, ISS-69)."""

    def test_01_iss05_subnormal_and_extreme_contrast_confidence_limits_py_and_r(self) -> None:
        """ISS-05: Contrast and prediction CIs preserve exact endpoints down to 2^-1074 and up to 2^1023 in Python and Base R."""
        fixtures = (
            [0.1, -0.3, 0.8, 0.3],
            [0.0, 0.0, 1.0, 1.0],
            [0.5, 0.0, 1.0, 1.5],
            [1.0, 0.0, 1.5, 2.0],
        )
        exponents = (-1074, -1073, -1068, -1025, 0, 1020, 1021, 1022, 1023)
        x = np.column_stack((np.ones(4), np.arange(4) % 2))
        py_flat: list[float] = []

        for f_idx, vals in enumerate(fixtures):
            fit = fit_cr2meta(vals, np.ones(4), np.arange(4), x, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            for k in (0, 1):
                v = np.eye(2)[k]
                c_base = contrast_test(fit, v)
                self.assertTrue(c_base.estimable)
                for ex in exponents:
                    a = contrast_test(fit, np.ldexp(v, ex))
                    ref_lo = _ref_ldexp_ieee754(float(c_base.ci_lower), ex)
                    ref_hi = _ref_ldexp_ieee754(float(c_base.ci_upper), ex)
                    if math.isfinite(ref_lo) and math.isfinite(ref_hi):
                        self.assertTrue(a.estimable, msg=f"f={f_idx}, k={k}, ex={ex}")
                        self.assertEqual(a.ci_lower, ref_lo, msg=f"f={f_idx}, k={k}, ex={ex}")
                        self.assertEqual(a.ci_upper, ref_hi, msg=f"f={f_idx}, k={k}, ex={ex}")
                        py_flat.extend([1.0, float(a.ci_lower), float(a.ci_upper)])
                    else:
                        # ISS-56: Whenever either interval endpoint overflows binary64, mark numerical_interval_overflow
                        self.assertFalse(a.estimable, msg=f"f={f_idx}, k={k}, ex={ex}")
                        self.assertEqual(a.non_estimable_reason, "numerical_interval_overflow")
                        self.assertTrue(math.isnan(a.ci_lower) and math.isnan(a.ci_upper))
                        py_flat.extend([0.0, 0.0, 0.0])

            if f_idx == 0:
                s_min = math.ldexp(1.0, -1074)
                c_min = contrast_test(fit, [s_min, 0.0])
                self.assertEqual([c_min.ci_lower, c_min.ci_upper], [-4.0 * s_min, 5.0 * s_min])
                pi_min = prediction_interval(fit, x_new=[s_min, 0.0], level=0.95)
                self.assertTrue(pi_min.estimable)
                self.assertEqual([pi_min.ci_mean_lower, pi_min.ci_mean_upper], [-4.0 * s_min, 5.0 * s_min])
                self.assertEqual([pi_min.pi_lower, pi_min.pi_upper], [-4.0 * s_min, 5.0 * s_min])

        r_out = _run_r_snippet(
            """
            fixtures <- list(
              c(0.1, -0.3, 0.8, 0.3),
              c(0.0, 0.0, 1.0, 1.0),
              c(0.5, 0.0, 1.0, 1.5),
              c(1.0, 0.0, 1.5, 2.0)
            )
            exps <- c(-1074L, -1073L, -1068L, -1025L, 0L, 1020L, 1021L, 1022L, 1023L)
            x <- cbind(rep(1.0, 4L), (0:3) %% 2L)
            out <- numeric(0L)
            for (fi in seq_along(fixtures)) {
              f <- cr2meta_fit(fixtures[[fi]], rep(1.0, 4L), 0:3, X = x, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
              for (k in c(1L, 2L)) {
                v <- diag(2L)[k, ]
                c_base <- cr2meta_contrast(f, v)
                stopifnot(isTRUE(c_base$estimable))
                for (ex in exps) {
                  a <- cr2meta_contrast(f, v * .cr2meta_ldexp(1.0, ex))
                  ref_lo_r <- .cr2meta_ldexp_scalar_exact(c_base$ci_lower, ex)
                  ref_hi_r <- .cr2meta_ldexp_scalar_exact(c_base$ci_upper, ex)
                  if (is.finite(ref_lo_r) && is.finite(ref_hi_r)) {
                    stopifnot(isTRUE(a$estimable))
                    stopifnot(identical(a$ci_lower, ref_lo_r), identical(a$ci_upper, ref_hi_r))
                    out <- c(out, 1.0, a$ci_lower, a$ci_upper)
                  } else {
                    stopifnot(!isTRUE(a$estimable), identical(a$non_estimable_reason, "numerical_interval_overflow"))
                    stopifnot(is.nan(a$ci_lower), is.nan(a$ci_upper))
                    out <- c(out, 0.0, 0.0, 0.0)
                  }
                }
              }
              if (fi == 1L) {
                s_min <- .cr2meta_ldexp(1.0, -1074L)
                pi_m <- cr2meta_predict(f, x_new = c(s_min, 0.0), level = 0.95)
                stopifnot(isTRUE(pi_m$estimable))
                stopifnot(identical(c(pi_m$ci_mean_lower, pi_m$ci_mean_upper), c(-4.0 * s_min, 5.0 * s_min)))
                stopifnot(identical(c(pi_m$pi_lower, pi_m$pi_upper), c(-4.0 * s_min, 5.0 * s_min)))
              }
            }
            cat(sprintf("%a\\n", out), sep = "")
            """
        )
        r_flat = [float.fromhex(ln) for ln in r_out.strip().splitlines() if ln.strip()]
        self.assertEqual(len(r_flat), len(py_flat))
        s_ulp = math.ldexp(1.0, -1074)
        for idx in range(0, len(py_flat), 3):
            self.assertEqual(r_flat[idx], py_flat[idx])
            for off in (1, 2):
                pv = py_flat[idx + off]
                rv = r_flat[idx + off]
                if abs(pv) <= 16.0 * s_ulp:
                    self.assertEqual(rv, pv)
                else:
                    self.assertLessEqual(abs(rv - pv), max(s_ulp, 1e-14 * max(abs(pv), abs(rv))))

    def test_02_iss60_docx_hyperlink_target_validation_all_directions(self) -> None:
        """ISS-60: Validate DOCX <w:hyperlink> destinations in both directions without masking text or non-Zenodo URLs."""
        if not ((PROJECT_DIR / "finalize_doi.py").exists() and (PROJECT_DIR / "audit" / "build_packages.py").exists()):
            self.skipTest("Project root packaging scripts not present in standalone repo-only checkout.")

        with tempfile.TemporaryDirectory() as td:
            base_sandbox = Path(td) / "base"
            active_doi = _stage_project_sandbox(base_sandbox)
            exp_url = f"https://doi.org/{active_doi}"
            wrong_jss_url = "https://doi.org/10.18637/jss.v036.i03"

            cases = (
                (
                    "correct_ref21_hyperlink",
                    lambda t: "Kuznetsov A." in t and "cr2meta:" in t and exp_url in t,
                    exp_url,
                    None,
                    True,
                ),
                (
                    "wrong_non_zenodo_ref21_hyperlink",
                    lambda t: "Kuznetsov A." in t and "cr2meta:" in t and exp_url in t,
                    wrong_jss_url,
                    None,
                    False,
                ),
                (
                    "wrong_underlying_data_hyperlink",
                    lambda t: t.startswith("Zenodo (") and exp_url in t,
                    "https://example.org/unrelated-deposit",
                    None,
                    False,
                ),
                (
                    "wrong_visible_text_with_correct_hyperlink",
                    lambda t: "Kuznetsov A." in t and "cr2meta:" in t and exp_url in t,
                    exp_url,
                    (exp_url, wrong_jss_url),
                    False,
                ),
                (
                    "unrelated_citation_hijacked_to_project_hyperlink",
                    lambda t: t.startswith("[1] Hedges LV"),
                    exp_url,
                    None,
                    False,
                ),
            )

            for case_name, pred, target_url, vis_swap, expect_ok in cases:
                case_dir = Path(td) / case_name
                shutil.copytree(base_sandbox, case_dir)
                docx_p = case_dir / "manuscript" / "Kuznetsov_2026_cr2meta_F1000Research_Manuscript.docx"
                zpath = case_dir / "Zenodo_Release" / "cr2meta_v1.0.0.zip"
                sha_before = hashlib.sha256(zpath.read_bytes()).hexdigest()

                n_hits = _inject_docx_hyperlink(docx_p, pred, target_url, replace_visible_text=vis_swap)
                self.assertEqual(n_hits, 1, msg=f"Failed to locate target paragraph for {case_name}")

                p_verify_sync = subprocess.run(
                    [
                        sys.executable,
                        "-W",
                        "error",
                        "-c",
                        f"from pathlib import Path; import finalize_doi as f; f.verify_manuscript_doi_sync(Path('.'), {active_doi!r})",
                    ],
                    cwd=str(case_dir),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                p_pkg = subprocess.run(
                    [sys.executable, "-W", "error", "audit/build_packages.py", "--revision", "R11"],
                    cwd=str(case_dir),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if expect_ok:
                    self.assertEqual(
                        p_verify_sync.returncode, 0, msg=f"{case_name} verify_manuscript_doi_sync failed:\n{p_verify_sync.stderr}"
                    )
                    self.assertEqual(p_pkg.returncode, 0, msg=f"{case_name} build_packages failed:\n{p_pkg.stderr}")
                else:
                    self.assertNotEqual(
                        p_verify_sync.returncode, 0, msg=f"{case_name} unexpectedly passed verify_manuscript_doi_sync!"
                    )
                    self.assertNotEqual(p_pkg.returncode, 0, msg=f"{case_name} unexpectedly passed build_packages!")
                    self.assertEqual(hashlib.sha256(zpath.read_bytes()).hexdigest(), sha_before)

    def test_03_iss68_mandatory_cross_host_receipt_and_unpacked_audit_zip_roundtrip(self) -> None:
        """ISS-68: Audit ZIP bundles cross_host_benchmark_receipt.json, round-trips unpacked, and fails fast if omitted."""
        if not (
            _HAS_PYTHON_DOCX
            and (PROJECT_DIR / "finalize_doi.py").exists()
            and (PROJECT_DIR / "audit" / "build_packages.py").exists()
        ):
            self.skipTest("Full-checkout manuscript/packaging environment not present.")

        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as td:
            sandbox = Path(td) / "staged"
            _stage_project_sandbox(sandbox, revision="R11")

            # 1. Missing receipt MUST fail both build_packages.py and build_manuscript.py
            no_rec_dir = Path(td) / "missing_receipt"
            shutil.copytree(sandbox, no_rec_dir)
            (no_rec_dir / "audit" / "cross_host_benchmark_receipt.json").unlink()

            p_build_missing = subprocess.run(
                [sys.executable, "-W", "error", "audit/build_packages.py", "--revision", "R11"],
                cwd=str(no_rec_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_build_missing.returncode, 0)
            self.assertIn("cross_host_benchmark_receipt.json", p_build_missing.stdout + p_build_missing.stderr)

            p_ms_missing = subprocess.run(
                [sys.executable, "-W", "error", "manuscript/build_manuscript.py"],
                cwd=str(no_rec_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_ms_missing.returncode, 0)
            self.assertIn("cross_host_benchmark_receipt.json", p_ms_missing.stdout + p_ms_missing.stderr)

            # 2. Normal build_packages.py includes receipt, and unpacking into a clean directory round-trips cleanly
            p_build_ok = subprocess.run(
                [sys.executable, "-W", "error", "audit/build_packages.py", "--revision", "R11"],
                cwd=str(sandbox),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_build_ok.returncode, 0, msg=p_build_ok.stdout + p_build_ok.stderr)

            audit_zip = sandbox / "audit" / "Revisions" / "Pkg23_cr2meta_Audit_R11.zip"
            self.assertTrue(audit_zip.is_file())
            unpacked = Path(td) / "unpacked_audit_zip"
            with zipfile.ZipFile(audit_zip, "r") as zf:
                self.assertIn("audit/cross_host_benchmark_receipt.json", zf.namelist())
                zf.extractall(unpacked)

            p_regen = subprocess.run(
                [sys.executable, "-W", "error", "manuscript/build_manuscript.py"],
                cwd=str(unpacked),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_regen.returncode, 0, msg=p_regen.stdout + p_regen.stderr)

            p_fin_unpacked = subprocess.run(
                [sys.executable, "-W", "error", "finalize_doi.py", "--no-rebuild-docx"],
                cwd=str(unpacked),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_fin_unpacked.returncode, 0, msg=p_fin_unpacked.stdout + p_fin_unpacked.stderr)

    def test_04_iss14_metafor_depends_vs_imports_accuracy_in_manuscript(self) -> None:
        """ISS-14: Introduction B017 and Table 1 accurately place Matrix, metadat, and numDeriv under metafor Depends."""
        docx_p = PROJECT_DIR / "manuscript" / "Kuznetsov_2026_cr2meta_F1000Research_Manuscript.docx"
        if not docx_p.is_file():
            self.skipTest("Manuscript DOCX not present in standalone repo-only checkout.")

        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(docx_p, "r") as zf:
            root = ET.fromstring(zf.read("word/document.xml"))
        body = root.find(w_ns + "body")
        assert body is not None

        b017_texts = [
            "".join((t.text or "") for t in el.iter(w_ns + "t"))
            for el in body.findall(w_ns + "p")
            if "Existing software spans separate ecosystems" in "".join((t.text or "") for t in el.iter(w_ns + "t"))
        ]
        self.assertEqual(len(b017_texts), 1)
        b017 = b017_texts[0]
        self.assertIn("listing Matrix, metadat, and numDeriv under Depends", b017)
        self.assertIn("mathjaxr and pbapply under Imports", b017)
        self.assertNotIn("imports such as metadat", b017)

        tbl1 = body.findall(w_ns + "tbl")[0]
        runtime_cells = []
        for tr in tbl1.findall(w_ns + "tr"):
            cells = ["".join((t.text or "") for t in tc.iter(w_ns + "t")).strip() for tc in tr.findall(w_ns + "tc")]
            if cells and cells[0] == "Runtime package requirements":
                runtime_cells = cells
                break
        self.assertTrue(runtime_cells, "Table 1 missing Runtime package requirements row.")
        self.assertIn("Depends Matrix, metadat, numDeriv", runtime_cells[2])

    def test_05_iss69_docx_inline_math_formatted_runs_zero_raw_source_tokens(self) -> None:
        """ISS-69: Zero raw ASCII/TeX math tokens remain in DOCX prose, tables, or legends; scripts use <w:vertAlign>."""
        docx_p = PROJECT_DIR / "manuscript" / "Kuznetsov_2026_cr2meta_F1000Research_Manuscript.docx"
        ms_builder = PROJECT_DIR / "manuscript" / "build_manuscript.py"
        if not (docx_p.is_file() and ms_builder.is_file()):
            self.skipTest("Manuscript DOCX/builder not present in standalone repo-only checkout.")

        sys.path.insert(0, str(PROJECT_DIR / "manuscript"))
        try:
            from build_manuscript import PROTECTED_RE
        finally:
            if sys.path and sys.path[0] == str(PROJECT_DIR / "manuscript"):
                sys.path.pop(0)

        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(docx_p, "r") as zf:
            root = ET.fromstring(zf.read("word/document.xml"))
        body = root.find(w_ns + "body")
        assert body is not None

        forbidden_raw = (
            "Phi_j^{-1}",
            "Phi_j^-1",
            "x_{1j}",
            "x_{2ji}",
            "beta_0",
            "beta_1",
            "beta_2",
            "tau_true^2",
            "omega_true^2",
            "tau_hat^2",
            "omega_hat^2",
            "df_Satt",
            "eta_AHZ",
            "CR2-t_{df_Satt}",
            "CR1-t_{J-p}",
        )

        non_eq_scripts = 0
        results_scripts = 0
        table_scripts = 0
        seen_results = False
        seen_refs = False
        set_literal_re = re.compile(r"^\{[0-9.,\s]+\}$")

        for idx, el in enumerate(body, 1):
            if el.tag == w_ns + "p":
                pPr = el.find(w_ns + "pPr")
                is_code = pPr is not None and pPr.find(w_ns + "shd") is not None
                is_eq = pPr is not None and pPr.find(w_ns + "tabs") is not None
                if is_code:
                    continue
                txt = "".join((t.text or "") for t in el.iter(w_ns + "t"))
                if txt.strip() == "Results":
                    seen_results = True
                elif txt.strip() == "Use Cases":
                    seen_results = False
                elif txt.strip() == "References":
                    seen_refs = True

                for tok in forbidden_raw:
                    self.assertNotIn(tok, txt, msg=f"Raw math token {tok!r} found in paragraph P{idx:03d}: {txt[:160]!r}")

                cleaned = PROTECTED_RE.sub("", txt)
                self.assertNotIn("^", cleaned, msg=f"Raw '^' in paragraph P{idx:03d}: {cleaned[:160]!r}")
                self.assertNotIn("_", cleaned, msg=f"Raw '_' in paragraph P{idx:03d}: {cleaned[:160]!r}")
                for m_brace in re.finditer(r"\{[^}]*\}", cleaned):
                    self.assertIsNotNone(
                        set_literal_re.match(m_brace.group(0)),
                        msg=f"Unexpected brace expression {m_brace.group(0)!r} in P{idx:03d}",
                    )

                if not is_eq:
                    n_va = len(list(el.iter(w_ns + "vertAlign")))
                    non_eq_scripts += n_va
                    if seen_results:
                        results_scripts += n_va
            elif el.tag == w_ns + "tbl":
                self.assertTrue(seen_refs)
                n_tbl_va = len(list(el.iter(w_ns + "vertAlign")))
                non_eq_scripts += n_tbl_va
                table_scripts += n_tbl_va
                for r_i, tr in enumerate(el.findall(w_ns + "tr")):
                    for c_i, tc in enumerate(tr.findall(w_ns + "tc")):
                        cell_txt = "".join((t.text or "") for t in tc.iter(w_ns + "t"))
                        for tok in forbidden_raw:
                            self.assertNotIn(tok, cell_txt, msg=f"Raw math token {tok!r} in table R{r_i}C{c_i}")
                        cleaned_cell = PROTECTED_RE.sub("", cell_txt)
                        self.assertNotIn("^", cleaned_cell, msg=f"Raw '^' in table R{r_i}C{c_i}: {cleaned_cell!r}")
                        self.assertNotIn("_", cleaned_cell, msg=f"Raw '_' in table R{r_i}C{c_i}: {cleaned_cell!r}")

        self.assertGreaterEqual(non_eq_scripts, 500)
        self.assertGreaterEqual(results_scripts, 40)
        self.assertGreaterEqual(table_scripts, 10)


if __name__ == "__main__":
    unittest.main()
