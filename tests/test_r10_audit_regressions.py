"""Regression tests for R10 audit verification findings (ISS-05, ISS-54, ISS-60, ISS-65, ISS-67)."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.linalg import block_diag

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
    resolve_rscript,
    wald_test_ahz,
)


def _run_r_snippet(r_code: str, env: dict[str, str] | None = None) -> str:
    r_exe = resolve_rscript()
    full_code = f'source("{R_SCRIPT_FILE.as_posix()}")\n' + r_code
    with tempfile.TemporaryDirectory() as td:
        script_p = Path(td) / "r10_snippet.R"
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


def _stage_project_sandbox(sandbox: Path) -> str:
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
    receipt_src = PROJECT_DIR / "audit" / "cross_host_benchmark_receipt.json"
    if receipt_src.is_file():
        shutil.copy2(receipt_src, sandbox / "audit" / "cross_host_benchmark_receipt.json")

    with open(sandbox / "audit" / "SELF_AUDIT_R10.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "revision": "R10",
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
        [sys.executable, str(sandbox / "finalize_doi.py"), "--no-rebuild-docx"],
        cwd=str(sandbox),
        check=True,
        capture_output=True,
        text=True,
    )
    return CURRENT_DEFAULT_DOI


class TestR10AuditRegressions(unittest.TestCase):
    """Tests for subnormal row scaling, multi-constraint extreme F-tails, DOI XML validation, and runtime isolation."""

    def test_01_iss05_subnormal_and_extreme_row_scaling_wald_ahz_and_contrast_py_and_r(self) -> None:
        """ISS-05: Equivalent normal and subnormal (2^-1025, 2^-1074) and huge (1.5e308) row/contrast scalings."""
        py_records: list[float] = []
        for J in (4, 5, 6, 8):
            ids = np.arange(J)
            x = np.column_stack((np.ones(J), ids % 2))
            y = np.array([0.1, -0.3, 0.8, 0.3, -0.4, 0.7, 0.1, -0.2])[:J]
            fit = fit_cr2meta(y, np.ones(J), ids, x, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            w_ord = wald_test_ahz(fit, np.eye(2), d=[0.0, 0.0])
            self.assertTrue(w_ord.estimable)
            py_records.extend([float(w_ord.F_stat), float(w_ord.eta_ahz), float(w_ord.p_value)])

            for scale, d2_base in ((math.ldexp(1.0, -1025), -0.15), (math.ldexp(1.0, -1074), -2.0), (1.5e308, -0.15)):
                c_scaled = np.eye(2, dtype=np.float64)
                c_scaled[1, :] *= scale
                w_zero = wald_test_ahz(fit, c_scaled, d=[0.0, 0.0])
                self.assertTrue(w_zero.estimable)
                self.assertAlmostEqual(w_zero.F_stat, w_ord.F_stat, places=13)
                self.assertAlmostEqual(w_zero.eta_ahz, w_ord.eta_ahz, places=13)
                self.assertAlmostEqual(w_zero.p_value, w_ord.p_value, places=13)

                w_nz_ord = wald_test_ahz(fit, np.eye(2), d=[0.25, d2_base])
                w_nz_sc = wald_test_ahz(fit, c_scaled, d=[0.25, d2_base * scale])
                self.assertTrue(w_nz_sc.estimable)
                self.assertAlmostEqual(w_nz_sc.F_stat, w_nz_ord.F_stat, places=12)
                self.assertAlmostEqual(w_nz_sc.p_value, w_nz_ord.p_value, places=12)

            for sc_1, r0 in ((math.ldexp(1.0, -1025), -0.15), (math.ldexp(1.0, -1074), -2.0)):
                ct_ord = contrast_test(fit, [0.0, 1.0], rhs=r0)
                ct_sub = contrast_test(fit, [0.0, sc_1], rhs=r0 * sc_1)
                self.assertTrue(ct_sub.estimable)
                self.assertAlmostEqual(ct_sub.t_stat, ct_ord.t_stat, places=12)
                self.assertAlmostEqual(ct_sub.df_satt, ct_ord.df_satt, places=12)
                self.assertAlmostEqual(ct_sub.p_value, ct_ord.p_value, places=12)

            w1_ord = wald_test_ahz(fit, [[0.0, 1.0]], d=[0.0])
            w1_huge = wald_test_ahz(fit, [[0.0, 1.5e308]], d=[0.0])
            self.assertTrue(w1_huge.estimable)
            self.assertAlmostEqual(w1_huge.F_stat, w1_ord.F_stat, places=12)
            self.assertAlmostEqual(w1_huge.p_value, w1_ord.p_value, places=12)

        r_out = _run_r_snippet(
            """
            vals <- numeric(0L)
            for (J in c(4L, 5L, 6L, 8L)) {
              ids <- seq_len(J) - 1L
              x <- cbind(rep(1.0, J), ids %% 2L)
              y <- c(0.1, -0.3, 0.8, 0.3, -0.4, 0.7, 0.1, -0.2)[seq_len(J)]
              f <- cr2meta_fit(y, rep(1.0, J), ids, X = x, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
              w_ord <- cr2meta_wald_ahz(f, diag(2L), c(0.0, 0.0))
              vals <- c(vals, w_ord$F_stat, w_ord$eta_ahz, w_ord$p_value)
              cases <- list(
                list(sc = .cr2meta_ldexp(1.0, -1025L), d2 = -0.15),
                list(sc = .cr2meta_ldexp(1.0, -1074L), d2 = -2.0),
                list(sc = 1.5e308, d2 = -0.15)
              )
              for (cs in cases) {
                C_sc <- diag(2L)
                C_sc[2L, ] <- C_sc[2L, ] * cs$sc
                w_sc <- cr2meta_wald_ahz(f, C_sc, c(0.0, 0.0))
                stopifnot(isTRUE(w_sc$estimable))
                stopifnot(abs(w_sc$F_stat - w_ord$F_stat) < 1e-13, abs(w_sc$p_value - w_ord$p_value) < 1e-13)
                w_nz0 <- cr2meta_wald_ahz(f, diag(2L), c(0.25, cs$d2))
                w_nzs <- cr2meta_wald_ahz(f, C_sc, c(0.25, cs$d2 * cs$sc))
                stopifnot(isTRUE(w_nzs$estimable))
                stopifnot(abs(w_nzs$F_stat - w_nz0$F_stat) < 1e-12, abs(w_nzs$p_value - w_nz0$p_value) < 1e-12)
              }
              for (cs1 in list(list(sc = .cr2meta_ldexp(1.0, -1025L), r0 = -0.15), list(sc = .cr2meta_ldexp(1.0, -1074L), r0 = -2.0))) {
                ct0 <- cr2meta_contrast(f, c(0.0, 1.0), rhs = cs1$r0)
                cts <- cr2meta_contrast(f, c(0.0, cs1$sc), rhs = cs1$r0 * cs1$sc)
                stopifnot(isTRUE(cts$estimable), abs(cts$t_stat - ct0$t_stat) < 1e-12, abs(cts$p_value - ct0$p_value) < 1e-12)
              }
              w1_ord <- cr2meta_wald_ahz(f, matrix(c(0.0, 1.0), nrow = 1L), c(0.0))
              w1_huge <- cr2meta_wald_ahz(f, matrix(c(0.0, 1.5e308), nrow = 1L), c(0.0))
              stopifnot(isTRUE(w1_huge$estimable), abs(w1_huge$F_stat - w1_ord$F_stat) < 1e-12, abs(w1_huge$p_value - w1_ord$p_value) < 1e-12)
            }
            cat(sprintf("%.17g\\n", vals), sep = "")
            """
        )
        r_vals = [float(ln) for ln in r_out.strip().splitlines() if ln.strip()]
        self.assertEqual(len(r_vals), len(py_records))
        for pv, rv in zip(py_records, r_vals):
            self.assertLessEqual(abs(pv - rv), 1e-13)

    def test_02_iss65_multiconstraint_ahz_large_rhs_log_tail_and_subnormal_pvalues_py_and_r(self) -> None:
        """ISS-65: Multi-constraint q > 1 AHZ tests with extreme RHS evaluate positive normal/subnormal tails without warning."""
        ref_moderate = {
            4: 5.2817486587789275e-75,
            5: 3.213458540182786e-149,
            6: 1.4926126126126123e-297,
            8: 0.0,
        }
        ref_large = {
            4: 1.6702355790280903e-78,
            5: 3.213458540182786e-156,
            6: 1.4926126126126124e-311,
            8: 0.0,
        }
        py_pvals: list[float] = []
        for J in (4, 5, 6, 8):
            ids = np.arange(J)
            x = np.column_stack((np.ones(J), ids % 2))
            y = np.array([0.1, -0.3, 0.8, 0.3, -0.4, 0.7, 0.1, -0.2])[:J]
            fit = fit_cr2meta(y, np.ones(J), ids, x, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)

            w_mod = wald_test_ahz(fit, np.eye(2), d=[1e148, 0.0])
            w_lrg = wald_test_ahz(fit, np.eye(2), d=[1e155, 0.0])
            self.assertTrue(w_mod.estimable and w_lrg.estimable)
            self.assertTrue(math.isfinite(w_mod.F_stat) and w_mod.F_stat > 1e295)
            self.assertTrue(math.isinf(w_lrg.F_stat) and w_lrg.F_stat > 0.0)

            for w_res, exp_p in ((w_mod, ref_moderate[J]), (w_lrg, ref_large[J])):
                py_pvals.append(float(w_res.p_value))
                if exp_p > 0.0:
                    self.assertGreater(w_res.p_value, 0.0)
                    self.assertLessEqual(abs(w_res.p_value - exp_p) / exp_p, 1e-12)
                else:
                    self.assertEqual(w_res.p_value, 0.0)

        # Also test q = 3 joint test at J = 6 (eta_ahz < 1 -> positive tail even at d = 1e305!) and J = 10 (underflow 0.0)
        ids3 = np.arange(6)
        x3 = np.column_stack([np.ones(6), np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]), np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0])])
        y3 = np.array([0.2, -0.4, 0.7, 0.1, -0.3, 0.6])
        fit3 = fit_cr2meta(y3, np.ones(6), ids3, x3, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        w_q3_155 = wald_test_ahz(fit3, np.eye(3), d=[1e155, -0.5e155, 0.0])
        w_q3_305 = wald_test_ahz(fit3, np.eye(3), d=[1e305, 0.0, 0.0])
        self.assertTrue(w_q3_155.estimable and w_q3_305.estimable)
        self.assertGreater(w_q3_155.p_value, 0.0)
        self.assertGreater(w_q3_305.p_value, 0.0)

        ids10 = np.arange(10)
        x10 = np.column_stack([np.ones(10), ids10 % 2, np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.5])])
        y10 = np.array([0.2, -0.4, 0.7, 0.1, -0.3, 0.6, -0.2, 0.5, -0.1, 0.3])
        fit10 = fit_cr2meta(y10, np.ones(10), ids10, x10, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        w_q3_udf = wald_test_ahz(fit10, np.eye(3), d=[1e305, 0.0, 0.0])
        self.assertTrue(w_q3_udf.estimable)
        self.assertEqual(w_q3_udf.p_value, 0.0)
        py_pvals.extend([float(w_q3_155.p_value), float(w_q3_305.p_value), float(w_q3_udf.p_value)])

        r_out = _run_r_snippet(
            """
            pvals <- numeric(0L)
            for (J in c(4L, 5L, 6L, 8L)) {
              ids <- seq_len(J) - 1L
              x <- cbind(rep(1.0, J), ids %% 2L)
              y <- c(0.1, -0.3, 0.8, 0.3, -0.4, 0.7, 0.1, -0.2)[seq_len(J)]
              f <- cr2meta_fit(y, rep(1.0, J), ids, X = x, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
              wm <- cr2meta_wald_ahz(f, diag(2L), c(1e148, 0.0))
              wl <- cr2meta_wald_ahz(f, diag(2L), c(1e155, 0.0))
              stopifnot(isTRUE(wm$estimable), isTRUE(wl$estimable), is.finite(wm$F_stat), is.infinite(wl$F_stat))
              pvals <- c(pvals, wm$p_value, wl$p_value)
            }
            ids3 <- 0:5
            x3 <- cbind(rep(1.0, 6L), c(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), c(-1.0, 0.0, 1.0, -1.0, 0.0, 1.0))
            y3 <- c(0.2, -0.4, 0.7, 0.1, -0.3, 0.6)
            f3 <- cr2meta_fit(y3, rep(1.0, 6L), ids3, X = x3, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
            w3_155 <- cr2meta_wald_ahz(f3, diag(3L), c(1e155, -0.5e155, 0.0))
            w3_305 <- cr2meta_wald_ahz(f3, diag(3L), c(1e305, 0.0, 0.0))
            stopifnot(isTRUE(w3_155$estimable), isTRUE(w3_305$estimable), w3_155$p_value > 0.0, w3_305$p_value > 0.0)
            ids10 <- 0:9
            x10 <- cbind(rep(1.0, 10L), ids10 %% 2L, c(-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.5))
            y10 <- c(0.2, -0.4, 0.7, 0.1, -0.3, 0.6, -0.2, 0.5, -0.1, 0.3)
            f10 <- cr2meta_fit(y10, rep(1.0, 10L), ids10, X = x10, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
            w3_udf <- cr2meta_wald_ahz(f10, diag(3L), c(1e305, 0.0, 0.0))
            stopifnot(isTRUE(w3_udf$estimable), w3_udf$p_value == 0.0)
            pvals <- c(pvals, w3_155$p_value, w3_305$p_value, w3_udf$p_value)
            cat(sprintf("%.17e\\n", pvals), sep = "")
            """
        )
        r_pvals = [float(ln) for ln in r_out.strip().splitlines() if ln.strip()]
        self.assertEqual(len(r_pvals), len(py_pvals))
        for pv, rv in zip(py_pvals, r_pvals):
            if pv == 0.0:
                self.assertEqual(rv, 0.0)
            else:
                self.assertLessEqual(abs(pv - rv) / pv, 1e-13)

    def test_03_iss65_and_iss63_collinear_ridge_companion_invariance_at_extreme_rhs_py_and_r(self) -> None:
        """ISS-63 & ISS-65: Ridge-allocation invariance holds and matches Base R when Q_wald overflows binary64."""
        J = 5
        ii = np.repeat(np.arange(J), 2)
        sg = np.tile(np.array([1.0, -1.0]), J)
        E = np.eye(J, dtype=np.float64)
        per = E[(ii + 1) % J]
        X_pair = E[ii] - sg[:, None] * per
        c_vec = np.arange(-2, 3, dtype=np.float64)
        y_pair = E[ii] @ c_vec + sg * (per @ c_vec)

        X_sing = np.column_stack([np.ones(6), np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])])
        X_comb = block_diag(X_pair, X_sing)
        y_comb = np.concatenate([y_pair, np.array([-0.8, 0.2, 0.5, 1.1, 1.9, 2.4])])
        v_comb = np.ones(16, dtype=np.float64)
        cl_comb = np.concatenate([ii, np.arange(J, J + 6)])

        fit_c = fit_cr2meta(y_comb, v_comb, cl_comb, X=X_comb, rho=0.0)
        E7 = np.eye(7, dtype=np.float64)
        w_dep = wald_test_ahz(fit_c, E7[:2], d=[1e155, 0.0])
        self.assertFalse(w_dep.estimable)
        self.assertEqual(w_dep.non_estimable_reason, "allocation_dependent_on_heterogeneity_ridge")

        w_inv = wald_test_ahz(fit_c, E7[5:7], d=[1e155, 0.0])
        self.assertTrue(w_inv.estimable)
        self.assertTrue(math.isinf(w_inv.F_stat))
        self.assertGreater(w_inv.p_value, 0.0)

        r_out = _run_r_snippet(
            """
            J <- 5L
            ii <- rep(1:J, each = 2L)
            sg <- rep(c(1, -1), J)
            E <- diag(J)
            per <- E[(ii %% J) + 1L, , drop = FALSE]
            Xp <- E[ii, , drop = FALSE] - sg * per
            yp <- as.numeric(E[ii, , drop = FALSE] %*% (-2:2)) + sg * as.numeric(per %*% (-2:2))
            Xs <- cbind(rep(1.0, 6L), c(-1.0, -1.0, -1.0, 1.0, 1.0, 1.0))
            Xc <- rbind(cbind(Xp, matrix(0.0, 10L, 2L)), cbind(matrix(0.0, 6L, 5L), Xs))
            yc <- c(yp, c(-0.8, 0.2, 0.5, 1.1, 1.9, 2.4))
            fc <- cr2meta_fit(yc, rep(1.0, 16L), c(ii, 6:11), X = Xc, model = "CHE", rho = 0.0)
            E7 <- diag(7L)
            w_dep <- cr2meta_wald_ahz(fc, E7[1:2, , drop = FALSE], c(1e155, 0.0))
            stopifnot(!isTRUE(w_dep$estimable), w_dep$non_estimable_reason == "allocation_dependent_on_heterogeneity_ridge")
            w_inv <- cr2meta_wald_ahz(fc, E7[6:7, , drop = FALSE], c(1e155, 0.0))
            stopifnot(isTRUE(w_inv$estimable), is.infinite(w_inv$F_stat), w_inv$p_value > 0.0)
            cat(sprintf("%.17e\\n", w_inv$p_value))
            """
        )
        r_p = float(r_out.strip())
        self.assertLessEqual(abs(w_inv.p_value - r_p) / w_inv.p_value, 1e-13)

    def test_04_iss54_doi_punctuation_plus_colon_tilde_idempotent_updates(self) -> None:
        """ISS-54: Syntactic DOI suffixes (+v2, :v2, ;v2, ~v2, .v2, /v2) succeed idempotently without prefix collision."""
        if not ((PROJECT_DIR / "finalize_doi.py").exists() and (PROJECT_DIR / "manuscript").is_dir()):
            self.skipTest("Project root packaging scripts not present in standalone repo-only checkout.")

        with tempfile.TemporaryDirectory() as td:
            sandbox = Path(td)
            base_doi = _stage_project_sandbox(sandbox)
            zpath = sandbox / "Zenodo_Release" / "cr2meta_v1.0.0.zip"

            for sfx in ("+v2", ":v2", ";v2", "~v2", ".v2", "/v2"):
                target_doi = base_doi + sfx
                for _ in range(2):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(sandbox / "finalize_doi.py"),
                            "--new-doi",
                            target_doi,
                            "--no-rebuild-docx",
                        ],
                        cwd=str(sandbox),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, msg=f"Suffix {sfx!r} failed:\n{proc.stdout}\n{proc.stderr}")
                cff_txt = (sandbox / "repo" / "CITATION.cff").read_text(encoding="utf-8")
                self.assertIn(f'doi: "{target_doi}"', cff_txt)
                self.assertNotIn(target_doi + sfx, cff_txt)

            # Unsafe delimiter tokens (quotes, brackets, trailing dot) must be rejected without mutating archive
            sha_before = hashlib.sha256(zpath.read_bytes()).hexdigest()
            for bad_doi in ('10.5281/zenodo.25071665"bad', "10.5281/zenodo.25071665]bad", "10.5281/zenodo.25071665."):
                bad_proc = subprocess.run(
                    [sys.executable, str(sandbox / "finalize_doi.py"), "--new-doi", bad_doi, "--no-rebuild-docx"],
                    cwd=str(sandbox),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(bad_proc.returncode, 0)
            self.assertEqual(hashlib.sha256(zpath.read_bytes()).hexdigest(), sha_before)

    def test_05_iss60_xml_structure_docx_doi_field_validation_and_split_runs(self) -> None:
        """ISS-60: Reject PyMARE DOI substituted into Reference [21] or Underlying data; accept split Word XML runs."""
        if not ((PROJECT_DIR / "finalize_doi.py").exists() and (PROJECT_DIR / "audit" / "build_packages.py").exists()):
            self.skipTest("Project root packaging scripts not present in standalone repo-only checkout.")

        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        pymare_doi = "10.5281/zenodo.23029399"

        for case_name, expect_success in (
            ("wrong_reference", False),
            ("wrong_underlying", False),
            ("split_runs", True),
        ):
            with tempfile.TemporaryDirectory() as td:
                sandbox = Path(td)
                active_doi = _stage_project_sandbox(sandbox)
                docx_p = sandbox / "manuscript" / "Kuznetsov_2026_cr2meta_F1000Research_Manuscript.docx"
                zpath = sandbox / "Zenodo_Release" / "cr2meta_v1.0.0.zip"
                sha_before = hashlib.sha256(zpath.read_bytes()).hexdigest()

                buf = io.BytesIO()
                touched = 0
                with zipfile.ZipFile(docx_p, "r") as zin, zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                    for info in zin.infolist():
                        raw = zin.read(info.filename)
                        if info.filename == "word/document.xml":
                            root_el = ET.fromstring(raw)
                            for par in root_el.iter(w_ns + "p"):
                                runs = list(par)
                                p_txt = "".join((t.text or "") for t in par.iter(w_ns + "t"))
                                if active_doi not in p_txt:
                                    continue
                                if case_name == "wrong_reference" and "Kuznetsov A." in p_txt and "cr2meta:" in p_txt:
                                    for t_el in par.iter(w_ns + "t"):
                                        if t_el.text and active_doi in t_el.text:
                                            t_el.text = t_el.text.replace(active_doi, pymare_doi)
                                            touched += 1
                                elif case_name == "wrong_underlying" and "doi.org/" in p_txt and "Underlying" not in p_txt and touched == 0:
                                    for t_el in par.iter(w_ns + "t"):
                                        if t_el.text and active_doi in t_el.text:
                                            t_el.text = t_el.text.replace(active_doi, pymare_doi)
                                            touched += 1
                                elif case_name == "split_runs":
                                    for idx_r, r_el in enumerate(list(runs)):
                                        if r_el.tag != w_ns + "r":
                                            continue
                                        t_el = r_el.find(w_ns + "t")
                                        if t_el is not None and t_el.text and active_doi in t_el.text:
                                            old_txt = t_el.text
                                            split_pos = old_txt.index(active_doi) + 8
                                            r_clone = copy.deepcopy(r_el)
                                            t_el.text = old_txt[:split_pos]
                                            t_clone = r_clone.find(w_ns + "t")
                                            assert t_clone is not None
                                            t_clone.text = old_txt[split_pos:]
                                            insert_at = list(par).index(r_el) + 1
                                            par.insert(insert_at, r_clone)
                                            touched += 1
                            raw = ET.tostring(root_el, encoding="utf-8", xml_declaration=True)
                        zout.writestr(info, raw)
                self.assertGreater(touched, 0, msg=f"Mutation {case_name} did not touch any XML run")
                docx_p.write_bytes(buf.getvalue())

                proc = subprocess.run(
                    [sys.executable, str(sandbox / "audit" / "build_packages.py"), "--revision", "R10"],
                    cwd=str(sandbox),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if expect_success:
                    self.assertEqual(proc.returncode, 0, msg=f"split_runs falsely rejected:\n{proc.stdout}\n{proc.stderr}")
                else:
                    self.assertNotEqual(proc.returncode, 0, msg=f"{case_name} falsely accepted!")
                self.assertEqual(hashlib.sha256(zpath.read_bytes()).hexdigest(), sha_before)

    def test_06_iss67_minimal_runtime_isolation_and_optional_test_extra_metadata(self) -> None:
        """ISS-67: Runtime package runs cleanly when docx/matplotlib/PIL are absent; pyproject & README document [test]."""
        pyproject_txt = (REPO_DIR / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("[project.optional-dependencies]", pyproject_txt)
        self.assertIn("python-docx", pyproject_txt)
        dep_block = pyproject_txt.split("[project.optional-dependencies]", 1)[0]
        self.assertIn("numpy>=1.22", dep_block)
        self.assertIn("scipy>=1.8", dep_block)
        self.assertNotIn("python-docx", dep_block)

        readme_txt = (REPO_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn(".[test]", readme_txt)

        iso_code = f"""
import sys
for blocked in ("docx", "matplotlib", "PIL"):
    sys.modules[blocked] = None
sys.path.insert(0, {str(SRC_DIR)!r})
import numpy as np
from cr2meta import fit_cr2meta, contrast_test, wald_test_ahz, prediction_interval, rho_sensitivity, load_csv_dataset
from cr2meta.cli import main as cli_main

csv_p = {str(REPO_DIR / "data" / "clinical_rct_multiendpoint.csv")!r}
y, v, cl, X, names, _ = load_csv_dataset(csv_p, covariate_cols=["is_biomarker", "followup_months_c"])
fit = fit_cr2meta(y, v, cl, X=X, model="CHE", rho=0.6, coef_names=names)
ct = contrast_test(fit, [0.0, 1.0, 0.0])
ahz = wald_test_ahz(fit, [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
pi = prediction_interval(fit)
sens = rho_sensitivity(y, v, cl, X=X, model="CHE", rhos=[0.2, 0.6], coef_names=names)
assert fit.converged and ct.estimable and ahz.estimable and pi.estimable and len(sens) == 2
rc = cli_main(["fit", csv_p, "--covariates", "is_biomarker", "--model", "CE", "--rho", "0.6"])
assert rc == 0
"""
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", iso_code],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Minimal runtime check failed:\n{proc.stdout}\n{proc.stderr}")

    @unittest.skipUnless(_HAS_PYTHON_DOCX, "Install cr2meta[test] (python-docx) for full-checkout DOCX rebuild tests.")
    def test_07_iss67_and_iss54_full_checkout_docx_rebuild_with_plus_suffix(self) -> None:
        """ISS-54, ISS-60 & ISS-67: Full DOCX rebuild + outer audit packaging succeeds twice with +v2 suffix."""
        if not ((PROJECT_DIR / "finalize_doi.py").exists() and (PROJECT_DIR / "manuscript" / "build_manuscript.py").exists()):
            self.skipTest("Project root packaging scripts not present in standalone repo-only checkout.")

        with tempfile.TemporaryDirectory() as td:
            sandbox = Path(td)
            base_doi = _stage_project_sandbox(sandbox)
            plus_doi = base_doi + "+v2"
            for _ in range(2):
                fin_proc = subprocess.run(
                    [sys.executable, str(sandbox / "finalize_doi.py"), "--new-doi", plus_doi],
                    cwd=str(sandbox),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(fin_proc.returncode, 0, msg=f"Full +v2 rebuild failed:\n{fin_proc.stdout}\n{fin_proc.stderr}")
            pkg_proc = subprocess.run(
                [sys.executable, str(sandbox / "audit" / "build_packages.py"), "--revision", "R10"],
                cwd=str(sandbox),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(pkg_proc.returncode, 0, msg=f"Audit packaging after +v2 failed:\n{pkg_proc.stdout}\n{pkg_proc.stderr}")
            self.assertTrue((sandbox / "audit" / "Revisions" / "Pkg23_cr2meta_Audit_R10.zip").is_file())


if __name__ == "__main__":
    unittest.main()
