"""Regression tests for R09 audit verification findings (ISS-07, ISS-54, ISS-60, ISS-63, ISS-64)."""

from __future__ import annotations

from decimal import Decimal, getcontext
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from scipy.linalg import block_diag

REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
SRC_DIR = REPO_DIR / "src"
R_SCRIPT_FILE = REPO_DIR / "r" / "cr2meta.R"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (  # noqa: E402
    contrast_test,
    fit_cr2meta,
    prediction_interval,
    resolve_rscript,
    wald_test_ahz,
)
from cr2meta.inference import _fisher_f_sf, _student_t_two_sided_pval  # noqa: E402


def _run_r_snippet(r_code: str, env: dict[str, str] | None = None) -> str:
    r_exe = resolve_rscript()
    full_code = f'source("{R_SCRIPT_FILE.as_posix()}")\n' + r_code
    with tempfile.TemporaryDirectory() as td:
        script_p = Path(td) / "r09_snippet.R"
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


class TestR09AuditRegressions(unittest.TestCase):
    def test_01_extreme_t_and_f_tail_pvalues_no_overflow_and_subnormal_precision_py_and_r(self) -> None:
        """ISS-64: Overflow-free Student-t and Fisher-F upper tails for |t| > sqrt(DBL_MAX) down to subnormals."""
        # 1. Closed-form Cauchy (df = 1): P(|T_1| >= t) = (2 / pi) * arctan(1 / t) ~ 2 / (pi * t)
        for t_big in (1e140, 1e154, 1e155, 1e165, 1e300):
            p_py = _student_t_two_sided_pval(t_big, 1.0)
            p_ref = 2.0 / (math.pi * t_big)
            self.assertGreater(p_py, 0.0)
            self.assertLessEqual(abs(p_py - p_ref) / p_ref, 1e-13)

        # 2. Closed-form df = 2 into binary64 subnormals: P(|T_2| >= t) = 1 - t / sqrt(2 + t^2) ~ 1 / t^2
        for t_sub, exp_p, rel_tol in (
            (1e154, 1e-308, 1e-13),
            (1e155, 1e-310, 1e-11),
            (1e160, 1e-320, 1e-3),
        ):
            p2 = _student_t_two_sided_pval(t_sub, 2.0)
            self.assertGreater(p2, 0.0)
            self.assertLessEqual(abs(p2 - exp_p) / exp_p, rel_tol)
        self.assertEqual(_student_t_two_sided_pval(1e165, 2.0), 0.0)

        # 3. Fractional df = 0.5 at |t| = 1e200 where z = df / t^2 = 5e-401 underflows binary64, yet z^(df/2) ~ 6.53e-101
        getcontext().prec = 60
        # I_z(1/4, 1/2) ~ z^(1/4) / (0.25 * B(1/4, 1/2))
        b_quarter_half = math.exp(math.lgamma(0.25) + math.lgamma(0.5) - math.lgamma(0.75))
        p_frac_ref = float((Decimal("0.5") / (Decimal("1e200") ** 2)) ** Decimal("0.25")) / (0.25 * b_quarter_half)
        p_frac_py = _student_t_two_sided_pval(1e200, 0.5)
        self.assertGreater(p_frac_py, 0.0)
        self.assertLessEqual(abs(p_frac_py - p_frac_ref) / p_frac_ref, 1e-13)

        # 4. Fisher-F overflow guard when dfn * f_stat > DBL_MAX (f_stat = 1e305, dfn = 3, dfd = 1 => p > 0)
        pf_big = _fisher_f_sf(1e305, 3.0, 1.0)
        pf_ref = ((1.0 / 3e305) ** 0.5) / (0.5 * math.exp(math.lgamma(0.5) + math.lgamma(1.5) - math.lgamma(2.0)))
        self.assertGreater(pf_big, 0.0)
        self.assertLessEqual(abs(pf_big - pf_ref) / pf_ref, 1e-13)

        # 5. End-to-end contrast_test and 1-df wald_test_ahz parity at |t| = 1e155 (df_Satt = 1) and |t| = 1e160 (df_Satt = 2)
        fit_df1 = fit_cr2meta([-1.0, 1.0], [1.0, 1.0], [1, 2], tau2_fixed=0.0, omega2_fixed=0.0)
        rhs_155 = 1e155 * float(fit_df1.se_cr2[0])
        ct_py = contrast_test(fit_df1, [1.0], rhs=rhs_155)
        ahz_py = wald_test_ahz(fit_df1, [[1.0]], d=[rhs_155])
        exp_end_p = 2.0 / (math.pi * 1e155)

        self.assertTrue(ct_py.estimable)
        self.assertGreater(ct_py.p_value, 0.0)
        self.assertLessEqual(abs(ct_py.p_value - exp_end_p) / exp_end_p, 1e-13)
        self.assertEqual(ahz_py.p_value, ct_py.p_value)

        fit_df2 = fit_cr2meta([-1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [1, 2, 3], tau2_fixed=0.0, omega2_fixed=0.0)
        rhs_160 = 1e160 * float(fit_df2.se_cr2[0])
        ct_df2_py = contrast_test(fit_df2, [1.0], rhs=rhs_160)
        ahz_df2_py = wald_test_ahz(fit_df2, [[1.0]], d=[rhs_160])
        self.assertTrue(ct_df2_py.estimable)
        self.assertGreater(ct_df2_py.p_value, 0.0)
        self.assertLessEqual(abs(ct_df2_py.p_value - 1e-320) / 1e-320, 1e-3)
        self.assertEqual(ahz_df2_py.p_value, ct_df2_py.p_value)

        r_out = _run_r_snippet(
            """
            vals <- c(
              .cr2meta_student_t_two_sided_pval(1e154, 1.0),
              .cr2meta_student_t_two_sided_pval(1e155, 1.0),
              .cr2meta_student_t_two_sided_pval(1e165, 1.0),
              .cr2meta_student_t_two_sided_pval(1e155, 2.0),
              .cr2meta_student_t_two_sided_pval(1e160, 2.0),
              .cr2meta_student_t_two_sided_pval(1e200, 0.5),
              .cr2meta_fisher_f_sf(1e305, 3.0, 1.0)
            )
            f1 <- cr2meta_fit(c(-1.0, 1.0), c(1.0, 1.0), c(1L, 2L), tau2_fixed = 0.0, omega2_fixed = 0.0)
            rhs1 <- 1e155 * f1$se_cr2[1L]
            ct1 <- cr2meta_contrast(f1, c(1.0), rhs = rhs1)
            w1 <- cr2meta_wald_ahz(f1, matrix(1.0, nrow = 1L, ncol = 1L), d_vec = c(rhs1))
            f2 <- cr2meta_fit(c(-1.0, 0.0, 1.0), c(1.0, 1.0, 1.0), c(1L, 2L, 3L), tau2_fixed = 0.0, omega2_fixed = 0.0)
            rhs2 <- 1e160 * f2$se_cr2[1L]
            ct2 <- cr2meta_contrast(f2, c(1.0), rhs = rhs2)
            w2 <- cr2meta_wald_ahz(f2, matrix(1.0, nrow = 1L, ncol = 1L), d_vec = c(rhs2))
            stopifnot(isTRUE(ct1$estimable), ct1$p_value > 0, identical(w1$p_value, ct1$p_value))
            stopifnot(isTRUE(ct2$estimable), ct2$p_value > 0, identical(w2$p_value, ct2$p_value))
            cat(sprintf("%.17g\\n", c(vals, ct1$p_value, ct2$p_value)), sep = "")
            """
        )
        r_vals = [float(ln) for ln in r_out.strip().splitlines() if ln.strip()]
        py_vals = [
            _student_t_two_sided_pval(1e154, 1.0),
            _student_t_two_sided_pval(1e155, 1.0),
            _student_t_two_sided_pval(1e165, 1.0),
            _student_t_two_sided_pval(1e155, 2.0),
            _student_t_two_sided_pval(1e160, 2.0),
            _student_t_two_sided_pval(1e200, 0.5),
            _fisher_f_sf(1e305, 3.0, 1.0),
            ct_py.p_value,
            ct_df2_py.p_value,
        ]
        self.assertEqual(len(r_vals), len(py_vals))
        for rv, pv in zip(r_vals, py_vals):
            self.assertGreater(rv, 0.0)
            self.assertLessEqual(abs(rv - pv) / max(pv, 1e-323), 1e-12)

    def test_02_collinear_heterogeneity_ridge_allocation_invariance_coef_contrast_and_ahz_py_and_r(self) -> None:
        """ISS-63: Allocation-dependent vs allocation-invariant contrasts and AHZ tests on c = 1 heterogeneity ridge."""
        J = 5
        ii = np.repeat(np.arange(J), 2)
        sg = np.tile([1.0, -1.0], J)
        E = np.eye(J, dtype=np.float64)
        per = E[(ii + 1) % J]
        X_pair = E[ii] - sg[:, None] * per
        y_pair = (E[ii] @ np.arange(-2.0, 3.0)) + sg * (per @ np.arange(-2.0, 3.0))
        v_pair = np.ones(len(ii), dtype=np.float64)

        for mdl, rho_val in (("CHE", 0.0), ("CHE", 0.5), ("HE", 0.0)):
            f_free = fit_cr2meta(y_pair, v_pair, ii, X=X_pair, model=mdl, rho=rho_val)
            self.assertTrue(f_free.total_heterogeneity_identifiable)
            self.assertFalse(f_free.tau2_identifiable)
            self.assertFalse(f_free.omega2_identifiable)
            self.assertEqual(list(f_free.estimable), [False] * J)
            self.assertEqual(f_free.non_estimable_reasons, ["allocation_dependent_on_heterogeneity_ridge"] * J)
            self.assertTrue(np.all(np.isnan(f_free.se_cr2)))
            self.assertTrue(np.all(np.isnan(f_free.t_cr2)))
            self.assertTrue(np.all(np.isnan(f_free.df_satt)))
            self.assertTrue(np.all(np.isnan(f_free.p_cr2)))
            self.assertTrue(np.all(np.isnan(f_free.ci_lower_cr2)))
            self.assertTrue(np.all(np.isnan(f_free.ci_upper_cr2)))
            self.assertEqual(f_free.small_df_flags, [None] * J)

            ct0 = contrast_test(f_free, E[0])
            self.assertFalse(ct0.estimable)
            self.assertEqual(ct0.non_estimable_reason, "allocation_dependent_on_heterogeneity_ridge")
            self.assertTrue(math.isnan(ct0.p_value) and math.isnan(ct0.ci_lower) and math.isnan(ct0.ci_upper))

            w1 = wald_test_ahz(f_free, E[:1])
            w2 = wald_test_ahz(f_free, E[:2])
            T_rot = np.array([[2.0, -1.0], [1.0, 3.0]], dtype=np.float64)
            w2_rot = wald_test_ahz(f_free, T_rot @ E[:2])
            # Null matched to canonical beta (so Q_wald == 0 at canonical fit, testing covariance invariance!)
            w2_zero_q = wald_test_ahz(f_free, E[:2], d=E[:2] @ f_free.beta)
            for w_res in (w1, w2, w2_rot, w2_zero_q):
                self.assertFalse(w_res.estimable)
                self.assertEqual(w_res.non_estimable_reason, "allocation_dependent_on_heterogeneity_ridge")
                self.assertTrue(math.isnan(w_res.F_stat) and math.isnan(w_res.p_value))

        # Fixed variance allocations along tau^2 + omega^2 = 7 remain estimable with identical REML log-likelihood
        f_70 = fit_cr2meta(y_pair, v_pair, ii, X=X_pair, rho=0.0, tau2_fixed=7.0, omega2_fixed=0.0)
        f_07 = fit_cr2meta(y_pair, v_pair, ii, X=X_pair, rho=0.0, tau2_fixed=0.0, omega2_fixed=7.0)
        f_35 = fit_cr2meta(y_pair, v_pair, ii, X=X_pair, rho=0.0, tau2_fixed=3.5, omega2_fixed=3.5)
        assert f_70.reml_loglik is not None and f_07.reml_loglik is not None and f_35.reml_loglik is not None
        self.assertAlmostEqual(f_70.reml_loglik, f_07.reml_loglik, places=12)
        self.assertAlmostEqual(f_70.reml_loglik, f_35.reml_loglik, places=12)
        for f_fx in (f_70, f_07, f_35):
            # Under antisymmetric (-2..2) cyclic y, index 2 has exact zero score variance while 0,1,3,4 are estimable
            self.assertEqual(list(f_fx.estimable), [True, True, False, True, True])
            self.assertEqual(f_fx.non_estimable_reasons[2], "zero_cluster_score_variance")
            self.assertTrue(wald_test_ahz(f_fx, E[:2]).estimable)

        # Block-combined 11-cluster c = 1 design: 5 paired clusters (varying) + 6 singletons with 2 predictors (invariant)
        X_sing = np.column_stack([np.ones(6), np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])])
        X_comb = block_diag(X_pair, X_sing)
        y_comb = np.concatenate([y_pair, np.array([-0.8, 0.2, 0.5, 1.1, 1.9, 2.4])])
        v_comb = np.ones(16, dtype=np.float64)
        cl_comb = np.concatenate([ii, np.arange(J, J + 6)])

        f_comb = fit_cr2meta(y_comb, v_comb, cl_comb, X=X_comb, rho=0.0)
        self.assertTrue(f_comb.total_heterogeneity_identifiable)
        self.assertEqual(list(f_comb.estimable), [False] * 5 + [True, True])
        self.assertEqual(
            f_comb.non_estimable_reasons,
            ["allocation_dependent_on_heterogeneity_ridge"] * 5 + [None, None],
        )
        E7 = np.eye(7, dtype=np.float64)
        self.assertFalse(contrast_test(f_comb, E7[0]).estimable)
        self.assertTrue(contrast_test(f_comb, E7[5]).estimable)
        self.assertFalse(wald_test_ahz(f_comb, E7[:2]).estimable)
        w_sing_py = wald_test_ahz(f_comb, E7[5:7])
        self.assertTrue(w_sing_py.estimable)
        self.assertFalse(prediction_interval(f_comb, x_new=E7[0]).estimable)
        pi_sing_py = prediction_interval(f_comb, x_new=E7[5] + E7[6])
        self.assertTrue(pi_sing_py.estimable)

        r_out = _run_r_snippet(
            """
            J <- 5L
            ii <- rep(1:J, each = 2L)
            sg <- rep(c(1, -1), J)
            E <- diag(J)
            per <- E[(ii %% J) + 1L, , drop = FALSE]
            Xp <- E[ii, , drop = FALSE] - sg * per
            yp <- as.numeric(E[ii, , drop = FALSE] %*% (-2:2)) + sg * as.numeric(per %*% (-2:2))
            vp <- rep(1.0, length(ii))

            fp <- cr2meta_fit(yp, vp, ii, X = Xp, model = "CHE", rho = 0.0)
            stopifnot(all(!fp$estimable), all(fp$non_estimable_reasons == "allocation_dependent_on_heterogeneity_ridge"))
            stopifnot(all(is.nan(fp$se_cr2)), all(is.nan(fp$p_cr2)))
            ctp <- cr2meta_contrast(fp, E[1L, ])
            wp2 <- cr2meta_wald_ahz(fp, E[1:2, , drop = FALSE])
            wpz <- cr2meta_wald_ahz(fp, E[1:2, , drop = FALSE], d_vec = as.numeric(E[1:2, , drop = FALSE] %*% fp$beta))
            stopifnot(!ctp$estimable, ctp$non_estimable_reason == "allocation_dependent_on_heterogeneity_ridge")
            stopifnot(!wp2$estimable, wp2$non_estimable_reason == "allocation_dependent_on_heterogeneity_ridge")
            stopifnot(!wpz$estimable, wpz$non_estimable_reason == "allocation_dependent_on_heterogeneity_ridge")

            Xs <- cbind(rep(1.0, 6L), c(-1.0, -1.0, -1.0, 1.0, 1.0, 1.0))
            Xc <- rbind(cbind(Xp, matrix(0.0, 10L, 2L)), cbind(matrix(0.0, 6L, 5L), Xs))
            yc <- c(yp, c(-0.8, 0.2, 0.5, 1.1, 1.9, 2.4))
            vc <- rep(1.0, 16L)
            clc <- c(ii, 6:11)
            fc <- cr2meta_fit(yc, vc, clc, X = Xc, model = "CHE", rho = 0.0)
            E7 <- diag(7L)
            ws <- cr2meta_wald_ahz(fc, E7[6:7, , drop = FALSE])
            pis <- cr2meta_predict(fc, x_new = E7[6L, ] + E7[7L, ])
            pif <- cr2meta_predict(fc, x_new = E7[1L, ])
            stopifnot(identical(fc$estimable, c(rep(FALSE, 5L), TRUE, TRUE)))
            stopifnot(isTRUE(ws$estimable), isTRUE(pis$estimable), !isTRUE(pif$estimable))
            stopifnot(pif$non_estimable_reason == "allocation_dependent_on_heterogeneity_ridge")
            cat(sprintf("%.17g\\n", c(fc$beta[6L], fc$se_cr2[6L], fc$df_satt[6L], ws$F_stat, ws$p_value, pis$pi_lower, pis$pi_upper)), sep = "")
            """
        )
        r_nums = [float(ln) for ln in r_out.strip().splitlines() if ln.strip()]
        py_nums = [
            float(f_comb.beta[5]),
            float(f_comb.se_cr2[5]),
            float(f_comb.df_satt[5]),
            float(w_sing_py.F_stat),
            float(w_sing_py.p_value),
            float(pi_sing_py.pi_lower),
            float(pi_sing_py.pi_upper),
        ]
        for rv, pv in zip(r_nums, py_nums):
            self.assertLessEqual(abs(rv - pv), 1e-12)

    def test_03_cr2meta_rscript_override_without_r_on_path(self) -> None:
        """ISS-07: CR2META_RSCRIPT override succeeds across R08 and R09 regression tests without Rscript on PATH."""
        real_rscript = resolve_rscript()
        r_parent = str(Path(real_rscript).resolve().parent).lower()

        raw_path_entries = os.environ.get("PATH", "").split(os.pathsep)
        filtered_path_entries = []
        for entry in raw_path_entries:
            if not entry:
                continue
            low = entry.strip().strip('"').lower()
            if low == r_parent or (Path(entry) / "Rscript").exists() or (Path(entry) / "Rscript.exe").exists():
                continue
            filtered_path_entries.append(entry)

        with tempfile.TemporaryDirectory() as empty_pf:
            env = dict(os.environ)
            env["CR2META_RSCRIPT"] = real_rscript
            env.pop("RSCRIPT", None)
            env.pop("RSCRIPT_EXE", None)
            env["PATH"] = os.pathsep.join(filtered_path_entries)
            env["ProgramFiles"] = empty_pf

            proc = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error",
                    "-m",
                    "unittest",
                    "tests.test_r08_audit_regressions.TestR08AuditRegressions.test_01_near_null_pvalues_and_extreme_ci_levels_python_and_r",
                    "tests.test_r08_audit_regressions.TestR08AuditRegressions.test_02_extreme_compound_symmetry_correlation_near_one_python_and_r",
                    "-v",
                ],
                cwd=str(REPO_DIR),
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"CR2META_RSCRIPT-only run failed:\n{proc.stdout}\n{proc.stderr}")

    def test_04_finalize_doi_dot_and_slash_suffixes_and_staged_package_builder_hygiene(self) -> None:
        """ISS-54 & ISS-60: .v2 and /v2 DOI suffixes, default archive preservation, and stale DOCX rejection."""
        finalize_src = PROJECT_DIR / "finalize_doi.py"
        build_pkg_src = PROJECT_DIR / "audit" / "build_packages.py"
        if not (finalize_src.exists() and build_pkg_src.exists()):
            self.skipTest("Project root packaging scripts not present in standalone repo-only checkout.")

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
        ms_dir = PROJECT_DIR / "manuscript"
        if not ms_dir.is_dir():
            self.skipTest("Manuscript directory not present in standalone repo-only checkout.")
        ms_files = validate_directory_manifest(ms_dir, EXPECTED_MANUSCRIPT_MANIFEST, "manuscript")

        with tempfile.TemporaryDirectory() as td:
            sandbox = Path(td)
            for rel, src_p in repo_files:
                dst_p = sandbox / "repo" / rel
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)
            for rel, src_p in ms_files:
                dst_p = sandbox / "manuscript" / rel
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)
            shutil.copy2(finalize_src, sandbox / "finalize_doi.py")
            (sandbox / "audit").mkdir(parents=True, exist_ok=True)
            shutil.copy2(build_pkg_src, sandbox / "audit" / "build_packages.py")
            shutil.copy2(PROJECT_DIR / "audit" / "verify_all.py", sandbox / "audit" / "verify_all.py")
            cross_host_src = PROJECT_DIR / "audit" / "cross_host_benchmark_receipt.json"
            if cross_host_src.is_file():
                shutil.copy2(cross_host_src, sandbox / "audit" / "cross_host_benchmark_receipt.json")

            # Seed initial archive + matching receipt
            (sandbox / "audit" / "SELF_AUDIT_R09.json").write_text(
                json.dumps(
                    {
                        "revision": "R09",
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
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, "finalize_doi.py", "--no-rebuild-docx"],
                cwd=str(sandbox),
                check=True,
                capture_output=True,
                text=True,
            )

            # 1. ISS-54: Same-prefix .v2 and /v2 suffixes + repeated idempotent invocations
            for suffix_doi in (f"{CURRENT_DEFAULT_DOI}.v2", f"{CURRENT_DEFAULT_DOI}/v2", CURRENT_DEFAULT_DOI):
                for _ in range(2):
                    subprocess.run(
                        [sys.executable, "finalize_doi.py", "--new-doi", suffix_doi, "--no-rebuild-docx"],
                        cwd=str(sandbox),
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                cff_txt = (sandbox / "repo" / "CITATION.cff").read_text(encoding="utf-8")
                self.assertIn(f'doi: "{suffix_doi}"', cff_txt)
                self.assertNotIn(".v2.v2", cff_txt)
                self.assertNotIn("/v2/v2", cff_txt)

            # 2. ISS-60a: Default build_packages.py (WITHOUT --skip-zenodo-rebuild) preserves valid existing deposit
            # even if compressed under a different zlib level (simulating cross-OS Linux vs Windows deflate streams)
            zen_zip = sandbox / "Zenodo_Release" / "cr2meta_v1.0.0.zip"
            alt_zip = sandbox / "Zenodo_Release" / "alt_stream.zip"
            with zipfile.ZipFile(zen_zip, "r") as zin, zipfile.ZipFile(
                alt_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
            ) as zout:
                for info in zin.infolist():
                    zout.writestr(info, zin.read(info.filename))
            alt_zip.replace(zen_zip)
            alt_sha = hashlib.sha256(zen_zip.read_bytes()).hexdigest()
            alt_len = zen_zip.stat().st_size
            (sandbox / "audit" / "SELF_AUDIT_R09.json").write_text(
                json.dumps(
                    {
                        "revision": "R09",
                        "zenodo_doi": CURRENT_DEFAULT_DOI,
                        "zenodo_url": f"https://doi.org/{CURRENT_DEFAULT_DOI}",
                        "doi_archive_and_hygiene": {
                            "zenodo_doi": CURRENT_DEFAULT_DOI,
                            "zenodo_release_zip_sha256": alt_sha,
                            "zenodo_release_zip_bytes": alt_len,
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, "audit/build_packages.py", "--revision", "R09"],
                cwd=str(sandbox),
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(hashlib.sha256(zen_zip.read_bytes()).hexdigest(), alt_sha)

            # 3. ISS-60b: Stale DOCX after --no-rebuild-docx MUST be rejected by build_packages.py without mutating deposit
            new_test_doi = "10.5281/zenodo.99999999901"
            subprocess.run(
                [sys.executable, "finalize_doi.py", "--new-doi", new_test_doi, "--no-rebuild-docx"],
                cwd=str(sandbox),
                check=True,
                capture_output=True,
                text=True,
            )
            sha_after_doi = hashlib.sha256(zen_zip.read_bytes()).hexdigest()
            proc_stale = subprocess.run(
                [sys.executable, "audit/build_packages.py", "--revision", "R09", "--skip-zenodo-rebuild"],
                cwd=str(sandbox),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_stale.returncode, 0, msg="build_packages.py accepted a stale DOCX with old DOI!")
            self.assertEqual(hashlib.sha256(zen_zip.read_bytes()).hexdigest(), sha_after_doi)


if __name__ == "__main__":
    unittest.main()
