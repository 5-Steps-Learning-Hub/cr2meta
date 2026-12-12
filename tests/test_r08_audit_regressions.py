"""Regression tests for R08 audit verification findings (ISS-45, ISS-49, ISS-54..60)."""

from __future__ import annotations

from decimal import Decimal, getcontext
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
SRC_DIR = REPO_DIR / "src"
R_SCRIPT_FILE = REPO_DIR / "r" / "cr2meta.R"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import contrast_test, fit_cr2meta, prediction_interval, resolve_rscript, wald_test_ahz


def _run_r_snippet(r_code: str) -> str:
    r_exe = resolve_rscript()
    with tempfile.TemporaryDirectory() as td:
        script_p = Path(td) / "snippet.R"
        with open(script_p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(r_code)
        proc = subprocess.run([r_exe, "--vanilla", str(script_p)], capture_output=True, text=True, check=True)
        return proc.stdout


def _exact_t4_two_sided_pval_decimal(abs_t: float) -> float:
    """Exact 60-digit two-sided Student-t p-value for df = 4: 1 - |t|(6 + t^2) / (4 + t^2)^{3/2}."""
    getcontext().prec = 70
    t_d = abs(Decimal.from_float(float(abs_t)))
    if t_d == 0:
        return 1.0
    t2 = t_d * t_d
    u = Decimal(4) + t2
    # Avoid cancellation near t = 0 via 1 - a / b = (b^2 - a^2) / (b * (b + a))
    # Here b^2 - a^2 = (4 + t^2)^3 - t^2 * (6 + t^2)^2 = 64 + 12 * t^2
    a = t_d * (Decimal(6) + t2)
    b = u * u.sqrt()
    pval = (Decimal(64) + Decimal(12) * t2) / (b * (b + a))
    return float(pval)


def _exact_t4_crit_level_decimal(level: float) -> float:
    """Exact 60-digit df = 4 critical quantile solving P(|T_4| <= x) = level via Decimal Newton."""
    getcontext().prec = 70
    lvl = Decimal.from_float(float(level))
    oml = Decimal(1) - Decimal.from_float(float(level))
    if lvl < Decimal("0.5"):
        x = (Decimal(4) * lvl) / Decimal(3)
        for _ in range(18):
            x2 = x * x
            u = Decimal(4) + x2
            cdf_c = (x * (Decimal(6) + x2)) / (u * u.sqrt())
            pdf2 = Decimal(6) / ((u * u) * u.sqrt()) * Decimal(4)  # 2 * (3/8)*(1 + x^2/4)^(-5/2) = 24 / (4+x^2)^(5/2)
            x = x - (cdf_c - lvl) / pdf2
        return float(x)
    # Upper tail: P(|T_4| >= x) = oml
    x = Decimal.from_float((16.0 / (1.0 - float(level))) ** 0.25)
    for _ in range(25):
        x2 = x * x
        u = Decimal(4) + x2
        a = x * (Decimal(6) + x2)
        b = u * u.sqrt()
        sf = (Decimal(64) + Decimal(12) * x2) / (b * (b + a))
        pdf2 = Decimal(24) / ((u * u) * u.sqrt())
        x = x + (sf - oml) / pdf2
    return float(x)


def _exact_corr_reml_loglik_decimal(y_vec: np.ndarray, rho: float) -> float:
    """Exact 75-digit analytical CHE-REML log-likelihood for the J=5, m=3 compound-symmetry fixture on exact y_vec."""
    getcontext().prec = 80
    r_d = Decimal.from_float(float(rho))
    omr = Decimal(1) - r_d
    v_par = Decimal(4) + Decimal(2) * r_d
    pi_d = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")
    ln_2pi = (Decimal(2) * pi_d).ln()
    logdet_v = Decimal(5) * (Decimal(2) * omr.ln() + v_par.ln())
    logdet_xtwx = (Decimal(15) / v_par).ln()

    y_d = [Decimal.from_float(float(yi)) for yi in y_vec]
    y_grand = sum(y_d, Decimal(0)) / Decimal(15)
    quad = Decimal(0)
    for j in range(5):
        yb = y_d[3 * j : 3 * j + 3]
        rj = [yi - y_grand for yi in yb]
        r_bar = (rj[0] + rj[1] + rj[2]) / Decimal(3)
        within_sq = sum(((ri - r_bar) * (ri - r_bar) for ri in rj), Decimal(0))
        quad += within_sq / omr + (Decimal(3) * r_bar * r_bar) / v_par
    ll = Decimal("-0.5") * (Decimal(14) * ln_2pi + logdet_v + logdet_xtwx + quad)
    return float(ll)


class TestR08AuditRegressions(unittest.TestCase):
    def test_01_near_null_pvalues_and_extreme_ci_levels_python_and_r(self) -> None:
        # ISS-55 & ISS-56: Near-null Student-t / 1-df AHZ F p-values and extreme ci_level quantiles
        y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
        v = np.ones(5, dtype=float)
        cl = [1, 2, 3, 4, 5]
        fit = fit_cr2meta(y, v, cl, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)

        t_grid = [0.0, 1e-12, 1e-10, 1e-8, 3e-8, 1e-6, 0.35]
        py_p_t = []
        py_p_f = []
        for t_target in t_grid:
            rhs = float(fit.beta[0]) - t_target * float(fit.se_cr2[0])
            ct = contrast_test(fit, [1.0], rhs=rhs)
            wt = wald_test_ahz(fit, [[1.0]], d=[rhs])
            p_ref = _exact_t4_two_sided_pval_decimal(abs(ct.t_stat))
            self.assertLessEqual(abs(ct.p_value - p_ref), 1e-15)
            self.assertLessEqual(abs(wt.p_value - p_ref), 1e-15)
            self.assertLessEqual(abs(ct.p_value - wt.p_value), 1e-15)
            if t_target in (1e-8, 3e-8, 1e-6, 0.35):
                self.assertLess(ct.p_value, 1.0)
                self.assertLess(wt.p_value, 1.0)
            py_p_t.append(ct.p_value)
            py_p_f.append(wt.p_value)

        levels = [1e-9, 1e-8, 0.95, 1.0 - (2.0**-53)]
        py_tcrit = []
        for lvl in levels:
            ct_l = contrast_test(fit, [1.0], ci_level=lvl)
            pi_l = prediction_interval(fit, level=lvl)
            self.assertTrue(ct_l.estimable)
            self.assertTrue(pi_l.estimable)
            self.assertTrue(math.isfinite(ct_l.ci_lower) and math.isfinite(ct_l.ci_upper))
            self.assertTrue(math.isfinite(pi_l.pi_lower) and math.isfinite(pi_l.pi_upper))
            tc_ref = _exact_t4_crit_level_decimal(lvl)
            self.assertLessEqual(abs(pi_l.t_crit - tc_ref) / tc_ref, 1e-13)
            half_w = 0.5 * (ct_l.ci_upper - ct_l.ci_lower)
            self.assertLessEqual(abs(half_w - tc_ref * ct_l.se_cr2) / (tc_ref * ct_l.se_cr2), 1e-13)
            py_tcrit.append(pi_l.t_crit)

        r_file_str = str(R_SCRIPT_FILE).replace("\\", "/")
        r_code = f"""
        source("{r_file_str}")
        f <- cr2meta_fit(c(-2, -1, 0, 1, 2), rep(1, 5), 1:5, rho = 0, tau2_fixed = 0, omega2_fixed = 0)
        t_grid <- c(0, 1e-12, 1e-10, 1e-8, 3e-8, 1e-6, 0.35)
        for (tg in t_grid) {{
          rhs <- f$beta[1] - tg * f$se_cr2[1]
          ct <- cr2meta_contrast(f, c(1), rhs = rhs)
          wt <- cr2meta_wald_ahz(f, matrix(1, 1, 1), d_vec = c(rhs))
          cat(sprintf("P,%.17g,%.17g\\n", ct$p_value, wt$p_value))
        }}
        lvls <- c(1e-9, 1e-8, 0.95, 1 - 2^(-53))
        for (lv in lvls) {{
          ct <- cr2meta_contrast(f, c(1), ci_level = lv)
          pi <- cr2meta_predict(f, level = lv)
          cat(sprintf("L,%d,%d,%.17g,%.17g\\n", as.integer(ct$estimable), as.integer(pi$estimable), pi$t_crit, pi$pi_upper))
        }}
        """
        stdout_1 = _run_r_snippet(r_code)
        p_rows = []
        l_rows = []
        for ln in stdout_1.strip().splitlines():
            parts = ln.strip().split(",")
            if parts[0] == "P":
                p_rows.append((float(parts[1]), float(parts[2])))
            elif parts[0] == "L":
                l_rows.append((int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])))
        self.assertEqual(len(p_rows), len(t_grid))
        self.assertEqual(len(l_rows), len(levels))
        for idx, (rp_t, rp_f) in enumerate(p_rows):
            self.assertLessEqual(abs(rp_t - py_p_t[idx]), 1e-15)
            self.assertLessEqual(abs(rp_f - py_p_f[idx]), 1e-15)
        for idx, (ec, ep, rtc, rhi) in enumerate(l_rows):
            self.assertEqual(ec, 1)
            self.assertEqual(ep, 1)
            self.assertTrue(math.isfinite(rhi))
            self.assertLessEqual(abs(rtc - py_tcrit[idx]) / py_tcrit[idx], 1e-13)

    def test_02_extreme_compound_symmetry_correlation_near_one_python_and_r(self) -> None:
        # ISS-59: Accurate REML log-likelihood and CR2 identity when rho = 1 - 2^{-k} up to k = 53
        cl = np.repeat(np.arange(5), 3)
        v = np.ones(15, dtype=float)
        ks = [18, 28, 40, 52, 53]
        py_lls = []
        for k in ks:
            rho = 1.0 - (2.0 ** (-k))
            y = np.repeat(np.arange(-2.0, 3.0), 3) + math.sqrt(1.0 - rho) * np.tile([-1.0, 0.0, 1.0], 5)
            fit = fit_cr2meta(y, v, cl, rho=rho, tau2_fixed=1.0, omega2_fixed=0.0)
            assert fit.reml_loglik is not None
            ll_ref = _exact_corr_reml_loglik_decimal(y, rho)
            self.assertLessEqual(abs(fit.reml_loglik - ll_ref), 1e-12)
            diag = fit.cr2_identity_diagnostics()
            self.assertLessEqual(diag["max_error"], 1e-13)
            py_lls.append(float(fit.reml_loglik))

        r_file_str = str(R_SCRIPT_FILE).replace("\\", "/")
        r_code = f"""
        source("{r_file_str}")
        cl <- rep(0:4, each = 3)
        v <- rep(1, 15)
        for (k in c(18, 28, 40, 52, 53)) {{
          rho <- 1 - 2^(-k)
          y <- rep(-2:2, each = 3) + sqrt(1 - rho) * rep(c(-1, 0, 1), 5)
          f <- cr2meta_fit(y, v, cl, rho = rho, tau2_fixed = 1, omega2_fixed = 0)
          cat(sprintf("%.17g,%.17g\\n", f$reml_loglik, f$cr2_identity_diagnostics$max_error))
        }}
        """
        stdout_2 = _run_r_snippet(r_code)
        lines = [ln.strip().split(",") for ln in stdout_2.strip().splitlines() if ln.strip()]
        self.assertEqual(len(lines), len(ks))
        for idx, (r_ll_s, r_err_s) in enumerate(lines):
            self.assertLessEqual(abs(float(r_ll_s) - py_lls[idx]), 1e-12)
            self.assertLessEqual(float(r_err_s), 1e-13)

    def test_03_extreme_precision_weighted_design_basis_invariance_python_and_r(self) -> None:
        # ISS-49: Un-squared whitened design SVD preserves REML under 10^17 weighted design conditioning
        cl = np.repeat(np.arange(1, 9), 2)
        g_b = np.array([float(j > 4) for j in cl], dtype=float)
        g_a = 1.0 - g_b
        X_id = np.column_stack([np.ones(16), g_b])
        X_cm = np.column_stack([g_a, g_b])
        X_ct = np.column_stack([np.ones(16), 2.0 * g_b - 1.0])
        mu = np.repeat([-3.0, -1.0, 1.0, 3.0, -3.0, -1.0, 1.0, 3.0], 2)
        within = np.tile([-0.5, 0.5], 8)
        y = 1.5 + 2.0 * g_b + mu + within

        for k in (20, 48, 54, 58):
            v = np.where(g_b > 0.5, 2.0**k, 1.0)
            f_id_0 = fit_cr2meta(y, v, cl, X=X_id, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            f_cm_0 = fit_cr2meta(y, v, cl, X=X_cm, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            f_ct_0 = fit_cr2meta(y, v, cl, X=X_ct, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            assert f_id_0.reml_loglik is not None and f_cm_0.reml_loglik is not None and f_ct_0.reml_loglik is not None
            self.assertLessEqual(abs(f_id_0.reml_loglik - f_cm_0.reml_loglik), 1e-12)
            self.assertLessEqual(abs((f_id_0.reml_loglik - f_ct_0.reml_loglik) - math.log(2.0)), 1e-12)

        # Free CHE-REML at k = 54 across Python and Base R
        v54 = np.where(g_b > 0.5, 2.0**54, 1.0)
        f_id_free = fit_cr2meta(y, v54, cl, X=X_id, rho=0.0)
        f_cm_free = fit_cr2meta(y, v54, cl, X=X_cm, rho=0.0)
        assert f_id_free.reml_loglik is not None and f_cm_free.reml_loglik is not None
        self.assertTrue(f_id_free.converged and f_cm_free.converged)
        self.assertLessEqual(abs(f_id_free.tau2 - f_cm_free.tau2), 1e-12)
        self.assertLessEqual(abs(f_id_free.reml_loglik - f_cm_free.reml_loglik), 1e-12)

        r_file_str = str(R_SCRIPT_FILE).replace("\\", "/")
        r_code = f"""
        source("{r_file_str}")
        cl <- rep(1:8, each = 2)
        gb <- as.numeric(cl > 4)
        ga <- 1 - gb
        X_id <- cbind(1, gb)
        X_cm <- cbind(ga, gb)
        y <- 1.5 + 2 * gb + rep(c(-3, -1, 1, 3, -3, -1, 1, 3), each = 2) + rep(c(-0.5, 0.5), 8)
        v54 <- ifelse(gb > 0.5, 2^54, 1)
        f1 <- cr2meta_fit(y, v54, cl, X = X_id, rho = 0)
        f2 <- cr2meta_fit(y, v54, cl, X = X_cm, rho = 0)
        v58 <- ifelse(gb > 0.5, 2^58, 1)
        f3 <- cr2meta_fit(y, v58, cl, X = X_id, rho = 0, tau2_fixed = 0, omega2_fixed = 0)
        cat(sprintf("%.17g,%.17g,%.17g,%.17g,%.17g\\n", f1$tau2, f1$reml_loglik, f2$tau2, f2$reml_loglik, f3$reml_loglik))
        """
        stdout_3 = _run_r_snippet(r_code)
        rt1, rll1, rt2, rll2, rll58 = [float(x) for x in stdout_3.strip().split(",")]
        self.assertLessEqual(abs(rt1 - f_id_free.tau2), 1e-12)
        self.assertLessEqual(abs(rt2 - f_cm_free.tau2), 1e-12)
        self.assertLessEqual(abs(rll1 - f_id_free.reml_loglik), 1e-12)
        self.assertLessEqual(abs(rll2 - f_cm_free.reml_loglik), 1e-12)
        f58_py = fit_cr2meta(y, np.where(g_b > 0.5, 2.0**58, 1.0), cl, X=X_id, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        assert f58_py.reml_loglik is not None
        self.assertLessEqual(abs(rll58 - f58_py.reml_loglik), 1e-12)

    def test_04_collinear_heterogeneity_c_near_one_and_ridge_allocation_pi_python_and_r(self) -> None:
        # ISS-45: 106-bit c == 1 threshold + ridge-allocation dependence check for prediction_interval
        J = 5
        ii = np.repeat(np.arange(J), 2)
        sg = np.tile([1.0, -1.0], J)
        E = np.eye(J, dtype=float)
        per = E[(ii + 1) % J]
        y0 = E[ii] @ np.arange(-2.0, 3.0)
        yv = per @ np.arange(-2.0, 3.0)
        v = np.ones(len(ii), dtype=float)

        for h, expect_tot_id, expect_reason in (
            (0.0, True, "allocation_dependent_on_heterogeneity_ridge"),
            (2.0**-30, False, "unidentifiable_heterogeneity_component"),
            (2.0**-38, False, "unidentifiable_heterogeneity_component"),
        ):
            b = 1.0 + h
            X = b * E[ii] - sg[:, None] * per
            y = y0 + b * sg * yv
            c_val = 2.0 / (b * b + 1.0)

            f_free = fit_cr2meta(y, v, ii, X=X, rho=0.0)
            self.assertEqual(f_free.total_heterogeneity_identifiable, expect_tot_id)
            self.assertFalse(f_free.tau2_identifiable)
            self.assertFalse(f_free.omega2_identifiable)
            pi_free = prediction_interval(f_free, x_new=E[0])
            self.assertFalse(pi_free.estimable)
            self.assertEqual(pi_free.non_estimable_reason, expect_reason)

            star = f_free.tau2
            f_t = fit_cr2meta(y, v, ii, X=X, rho=0.0, tau2_fixed=star, omega2_fixed=0.0)
            f_w = fit_cr2meta(y, v, ii, X=X, rho=0.0, tau2_fixed=0.0, omega2_fixed=c_val * star)
            pi_t = prediction_interval(f_t, x_new=E[0])
            pi_w = prediction_interval(f_w, x_new=E[0])
            self.assertTrue(pi_t.estimable)
            self.assertTrue(pi_w.estimable)
            self.assertGreater(abs(pi_t.predicted_mean - pi_w.predicted_mean), 1.0)

        # All-singleton positive control (m_j == 1 => c == 1 exact, allocation invariant => PI estimable)
        f_sing = fit_cr2meta(np.array([-2.0, -0.5, 0.2, 1.1, 2.4]), np.ones(5), [1, 2, 3, 4, 5], rho=0.0)
        self.assertTrue(f_sing.total_heterogeneity_identifiable)
        pi_sing = prediction_interval(f_sing)
        self.assertTrue(pi_sing.estimable)

        r_file_str = str(R_SCRIPT_FILE).replace("\\", "/")
        r_code = f"""
        source("{r_file_str}")
        J <- 5L
        ii <- rep(1:J, each = 2)
        sg <- rep(c(1, -1), J)
        E <- diag(J)
        per <- E[(ii %% J) + 1L, , drop = FALSE]
        y0 <- as.numeric(E[ii, , drop = FALSE] %*% (-2:2))
        yv <- as.numeric(per %*% (-2:2))
        v <- rep(1, length(ii))
        for (h in c(0, 2^(-30), 2^(-38))) {{
          b <- 1 + h
          X <- b * E[ii, , drop = FALSE] - sg * per
          y <- y0 + b * sg * yv
          f <- cr2meta_fit(y, v, ii, X = X, rho = 0)
          p <- cr2meta_predict(f, x_new = E[1L, ])
          cat(sprintf("%d,%d,%s\\n", as.integer(f$total_heterogeneity_identifiable), as.integer(p$estimable), p$non_estimable_reason))
        }}
        """
        stdout_4 = _run_r_snippet(r_code)
        r_lines = [ln.strip().split(",") for ln in stdout_4.strip().splitlines() if ln.strip()]
        self.assertEqual(
            r_lines,
            [
                ["1", "0", "allocation_dependent_on_heterogeneity_ridge"],
                ["0", "0", "unidentifiable_heterogeneity_component"],
                ["0", "0", "unidentifiable_heterogeneity_component"],
            ],
        )

    def test_05_finalize_doi_prefix_safety_idempotency_and_manifest_hygiene(self) -> None:
        # ISS-54, ISS-58, ISS-60: Test same-prefix DOI update, deterministic archive hash, and manifest hygiene
        finalize_src = PROJECT_DIR / "finalize_doi.py"
        build_pkg_src = PROJECT_DIR / "audit" / "build_packages.py"
        if not (finalize_src.exists() and build_pkg_src.exists()):
            self.skipTest("Project root packaging scripts not present in standalone repo-only checkout.")

        import re

        cff_text = (REPO_DIR / "CITATION.cff").read_text(encoding="utf-8")
        m_doi = re.search(r'^\s*doi:\s*"?([^"\s]+)"?\s*$', cff_text, flags=re.MULTILINE)
        self.assertIsNotNone(m_doi)
        assert m_doi is not None
        active_doi = m_doi.group(1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            shutil.copy2(finalize_src, tmp_root / "finalize_doi.py")
            shutil.copytree(
                REPO_DIR,
                tmp_root / "repo",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", ".pytest_cache", "build", "dist"),
            )
            shutil.copytree(
                PROJECT_DIR / "manuscript",
                tmp_root / "manuscript",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            (tmp_root / "audit").mkdir(parents=True, exist_ok=True)
            shutil.copy2(build_pkg_src, tmp_root / "audit" / "build_packages.py")
            shutil.copy2(PROJECT_DIR / "audit" / "verify_all.py", tmp_root / "audit" / "verify_all.py")
            cross_host_rec = PROJECT_DIR / "audit" / "cross_host_benchmark_receipt.json"
            if cross_host_rec.is_file():
                shutil.copy2(cross_host_rec, tmp_root / "audit" / "cross_host_benchmark_receipt.json")
            (tmp_root / "Zenodo_Release").mkdir(parents=True, exist_ok=True)
            zen_src = PROJECT_DIR / "Zenodo_Release" / "cr2meta_v1.0.0.zip"
            if zen_src.exists():
                shutil.copy2(zen_src, tmp_root / "Zenodo_Release" / "cr2meta_v1.0.0.zip")

            # Write a synthetic SELF_AUDIT_R99.json receipt so DOI & SHA-256 synchronization can be verified
            receipt_path = tmp_root / "audit" / "SELF_AUDIT_R99.json"
            with open(receipt_path, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(
                    {
                        "revision": "R99",
                        "zenodo_doi": active_doi,
                        "zenodo_url": f"https://doi.org/{active_doi}",
                        "doi_archive_and_hygiene": {
                            "zenodo_doi": active_doi,
                            "zenodo_release_zip_sha256": "0" * 64,
                            "zenodo_release_zip_bytes": 0,
                        },
                    },
                    fh,
                    indent=2,
                )

            # 1. Build/verify baseline deterministic Zenodo zip via no-change finalize_doi
            subprocess.run(
                [sys.executable, str(tmp_root / "finalize_doi.py"), "--no-rebuild-docx"],
                cwd=str(tmp_root),
                check=True,
                capture_output=True,
                text=True,
            )
            zpath = tmp_root / "Zenodo_Release" / "cr2meta_v1.0.0.zip"
            sha_1 = hashlib.sha256(zpath.read_bytes()).hexdigest()

            # Touch a tracked repo file mtime without changing contents; deterministic ZIP hash must not change
            readme_p = tmp_root / "repo" / "README.md"
            os.utime(readme_p, (1700000000, 1700000000))
            subprocess.run(
                [sys.executable, str(tmp_root / "finalize_doi.py"), "--no-rebuild-docx"],
                cwd=str(tmp_root),
                check=True,
                capture_output=True,
                text=True,
            )
            sha_2 = hashlib.sha256(zpath.read_bytes()).hexdigest()
            self.assertEqual(sha_1, sha_2)

            # 2. Same-prefix DOI replacement (active_doi -> active_doi + '0') without --old-doi + idempotent rerun
            new_doi = active_doi + "0"
            subprocess.run(
                [
                    sys.executable,
                    str(tmp_root / "finalize_doi.py"),
                    "--new-doi",
                    new_doi,
                    "--no-rebuild-docx",
                ],
                cwd=str(tmp_root),
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(tmp_root / "finalize_doi.py"),
                    "--new-doi",
                    new_doi,
                    "--no-rebuild-docx",
                ],
                cwd=str(tmp_root),
                check=True,
                capture_output=True,
                text=True,
            )
            readme_txt = readme_p.read_text(encoding="utf-8")
            self.assertIn(new_doi, readme_txt)
            self.assertNotIn(new_doi + "0", readme_txt)
            rec_updated = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(rec_updated["zenodo_doi"], new_doi)
            self.assertEqual(rec_updated["doi_archive_and_hygiene"]["zenodo_doi"], new_doi)
            self.assertEqual(
                rec_updated["doi_archive_and_hygiene"]["zenodo_release_zip_sha256"],
                hashlib.sha256(zpath.read_bytes()).hexdigest(),
            )

            # ISS-60: While DOCX is still stale (after --no-rebuild-docx), build_packages.py must refuse to package
            stale_pkg = subprocess.run(
                [
                    sys.executable,
                    str(tmp_root / "audit" / "build_packages.py"),
                    "--revision",
                    "R99",
                    "--skip-zenodo-rebuild",
                ],
                cwd=str(tmp_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(stale_pkg.returncode, 0)

            # Once DOCX is rebuilt with the new DOI (when cr2meta[test] / python-docx is installed), outer packaging succeeds
            if importlib.util.find_spec("docx") is not None:
                subprocess.run(
                    [
                        sys.executable,
                        str(tmp_root / "finalize_doi.py"),
                        "--new-doi",
                        new_doi,
                    ],
                    cwd=str(tmp_root),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    [
                        sys.executable,
                        str(tmp_root / "audit" / "build_packages.py"),
                        "--revision",
                        "R99",
                        "--skip-zenodo-rebuild",
                    ],
                    cwd=str(tmp_root),
                    check=True,
                    capture_output=True,
                    text=True,
                )

            # 3. Dirty-worktree manifest rejection: plant .git/HEAD and local_reviewer_notes.txt
            (tmp_root / "repo" / ".git").mkdir(parents=True, exist_ok=True)
            with open(tmp_root / "repo" / ".git" / "HEAD", "w", encoding="utf-8", newline="\n") as fh:
                fh.write("ref: refs/heads/main\n")
            with open(tmp_root / "manuscript" / "local_reviewer_notes.txt", "w", encoding="utf-8", newline="\n") as fh:
                fh.write("draft\n")

            bad_fin = subprocess.run(
                [
                    sys.executable,
                    str(tmp_root / "finalize_doi.py"),
                    "--new-doi",
                    new_doi,
                    "--no-rebuild-docx",
                ],
                cwd=str(tmp_root),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_fin.returncode, 0)

            bad_pkg = subprocess.run(
                [
                    sys.executable,
                    str(tmp_root / "audit" / "build_packages.py"),
                    "--revision",
                    "R99",
                    "--skip-zenodo-rebuild",
                ],
                cwd=str(tmp_root),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_pkg.returncode, 0)


if __name__ == "__main__":
    unittest.main()
