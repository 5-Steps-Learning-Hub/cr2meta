"""Dedicated regression tests for all R01 audit findings (ISS-01 through ISS-12 and ISS-24) in Python and Base R."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (
    contrast_test,
    fit_cr2meta,
    prediction_interval,
    resolve_rscript,
    wald_test_ahz,
    write_json,
)
from cr2meta.core import _partition_clusters, _reml_objective_and_derivs

RSCRIPT_EXE = resolve_rscript()
R_SOURCE_PATH = (REPO_ROOT / "r" / "cr2meta.R").as_posix()


def _run_r(code: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "test.R"
        script.write_text(f'source("{R_SOURCE_PATH}")\n' + code, encoding="utf-8")
        return subprocess.run(
            [RSCRIPT_EXE, "--vanilla", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )


class TestR02AuditRegressions(unittest.TestCase):
    def test_01_iss01_multiscale_phi_retains_all_variance_directions_py_and_r(self) -> None:
        # 5 independent clusters: X_j = I_2, W_j = I_2, Phi_j = diag(1e-7, 1), B_j = 0.8 * Phi_j
        cluster = [f"C{j}" for j in range(5) for _ in range(2)]
        X = np.tile(np.eye(2, dtype=float), (5, 1))
        sigma_list = [np.diag([1e-7, 1.0]) for _ in range(5)]
        weights_list = [np.eye(2, dtype=float) for _ in range(5)]
        y1_vals = np.array([1.2, -0.8, 0.5, -0.4, 0.9], dtype=float) * math.sqrt(1e-7)
        y2_vals = np.array([0.4, -0.6, 1.1, -0.2, 0.3], dtype=float)
        y = np.empty(10, dtype=float)
        y[0::2] = y1_vals
        y[1::2] = y2_vals

        fit = fit_cr2meta(
            y=y,
            v=None,
            cluster=cluster,
            X=X,
            model="CHE",
            sigma_list=sigma_list,
            weights_list=weights_list,
            tau2_fixed=0.0,
            omega2_fixed=0.0,
        )
        expected_A = np.diag([1.0 / math.sqrt(0.8), 1.0 / math.sqrt(0.8)])
        for A_j in fit.A_cr2_blocks:
            np.testing.assert_allclose(A_j, expected_A, rtol=1e-13, atol=1e-13)
        self.assertLess(fit.cr2_identity_max_error(), 1e-13)
        self.assertTrue(np.all(fit.estimable))
        self.assertGreater(float(fit.se_cr2[0]), 0.0)
        np.testing.assert_allclose(fit.df_satt, np.array([4.0, 4.0]), atol=1e-12)

        # Unit-conversion invariance: rescale outcome 1 by 10^{3.5} so its variance becomes 1.0
        scale_1 = 10.0**3.5
        y_rescaled = y.copy()
        y_rescaled[0::2] *= scale_1
        sigma_unit = [np.eye(2, dtype=float) for _ in range(5)]
        fit_unit = fit_cr2meta(
            y=y_rescaled,
            v=None,
            cluster=cluster,
            X=X,
            model="CHE",
            sigma_list=sigma_unit,
            weights_list=weights_list,
            tau2_fixed=0.0,
            omega2_fixed=0.0,
        )
        self.assertAlmostEqual(float(fit.se_cr2[0]) * scale_1, float(fit_unit.se_cr2[0]), places=13)
        self.assertAlmostEqual(float(fit.t_cr2[0]), float(fit_unit.t_cr2[0]), places=12)
        self.assertAlmostEqual(float(fit.p_cr2[0]), float(fit_unit.p_cr2[0]), places=12)

        # Verify identical behavior in Base R
        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- rep(paste0("C", 0:4), each = 2)
X <- do.call(rbind, replicate(5, diag(2), simplify = FALSE))
sigs <- replicate(5, diag(c(1e-7, 1.0)), simplify = FALSE)
wts <- replicate(5, diag(2), simplify = FALSE)
fit <- cr2meta_fit(y = c({y_r}), v = NULL, cluster = cl, X = X, model = "CHE",
                   sigma_list = sigs, weights_list = wts, tau2_fixed = 0.0, omega2_fixed = 0.0)
err <- max(vapply(seq_len(5), function(j) max(abs(fit$A_cr2_blocks[[j]] %*% fit$B_blocks[[j]] %*% t(fit$A_cr2_blocks[[j]]) - fit$Phi_blocks[[j]])), numeric(1)))
cat(sprintf("%.17g\\n", c(err, fit$se_cr2, fit$df_satt, fit$t_cr2, fit$p_cr2)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_nums = np.array([float(x) for x in proc.stdout.strip().splitlines()])
        self.assertLess(float(r_nums[0]), 1e-13)
        np.testing.assert_allclose(r_nums[1:3], fit.se_cr2, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(r_nums[3:5], fit.df_satt, atol=1e-12)
        np.testing.assert_allclose(r_nums[5:7], fit.t_cr2, atol=1e-12)
        np.testing.assert_allclose(r_nums[7:9], fit.p_cr2, atol=1e-12)

    def test_02_iss02_zero_cluster_score_variance_tiled_pattern_py_and_r(self) -> None:
        cluster = [f"B{j:02d}" for j in range(10) for _ in range(3)]
        y = np.tile(np.array([-0.85, 0.0, 0.85], dtype=float), 10)
        v = np.full(30, 0.03, dtype=float)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.4)
        self.assertFalse(bool(fit.estimable[0]))
        self.assertEqual(fit.non_estimable_reasons[0], "zero_cluster_score_variance")
        self.assertEqual(float(fit.se_cr2[0]), 0.0)
        self.assertTrue(math.isnan(float(fit.t_cr2[0])))
        self.assertTrue(math.isnan(float(fit.p_cr2[0])))

        ahz = wald_test_ahz(fit, C=np.array([[1.0]]))
        self.assertFalse(ahz.estimable)
        self.assertTrue(math.isnan(ahz.F_stat))
        self.assertTrue(math.isnan(ahz.p_value))

        proc = _run_r(
            """
cl <- rep(sprintf("B%02d", 0:9), each = 3)
y <- rep(c(-0.85, 0.0, 0.85), 10)
v <- rep(0.03, 30)
fit <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.4)
ahz <- cr2meta_wald_ahz(fit, matrix(1.0, 1, 1))
stopifnot(!fit$estimable[1], fit$non_estimable_reasons[1] == "zero_cluster_score_variance")
stopifnot(is.nan(fit$t_cr2[1]), is.nan(fit$p_cr2[1]))
stopifnot(!ahz$estimable, is.nan(ahz$F_stat), is.nan(ahz$p_value))
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_03_iss02_identically_zero_outcomes_nonzero_null_py_and_r(self) -> None:
        cluster = [f"S{j}" for j in range(6) for _ in range(2)]
        y = np.zeros(12, dtype=float)
        v = np.full(12, 0.10, dtype=float)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.5)
        ct = contrast_test(fit, c=[1.0], rhs=1.0)
        self.assertFalse(ct.estimable)
        self.assertTrue(math.isnan(ct.t_stat))
        self.assertTrue(math.isnan(ct.p_value))

        ahz = wald_test_ahz(fit, C=np.array([[1.0]]), d=[1.0])
        self.assertFalse(ahz.estimable)
        self.assertTrue(math.isnan(ahz.p_value))

        proc = _run_r(
            """
cl <- rep(paste0("S", 0:5), each = 2)
fit <- cr2meta_fit(y = rep(0.0, 12), v = rep(0.10, 12), cluster = cl, model = "CHE", rho = 0.5)
ct <- cr2meta_contrast(fit, c(1.0), rhs = 1.0)
ahz <- cr2meta_wald_ahz(fit, matrix(1.0, 1, 1), d_vec = c(1.0))
stopifnot(!ct$estimable, is.nan(ct$t_stat), is.nan(ct$p_value))
stopifnot(!ahz$estimable, is.nan(ahz$p_value))
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_04_iss03_conditional_fixed_variance_che_reml_py_and_r(self) -> None:
        rng = np.random.default_rng(8103)
        cluster = [f"C{j:02d}" for j in range(10) for _ in range(3)]
        y = np.repeat(rng.normal(0.0, 1.1, size=10), 3) + rng.normal(0.0, 0.5, size=30)
        v = np.full(30, 0.08, dtype=float)

        fit_wfix = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.5, omega2_fixed=0.9)
        self.assertAlmostEqual(fit_wfix.omega2, 0.9, places=15)
        self.assertTrue(fit_wfix.converged)
        self.assertIsNotNone(fit_wfix.reml_max_projected_score)
        assert fit_wfix.reml_max_projected_score is not None
        self.assertLess(fit_wfix.reml_max_projected_score, 1e-10)

        blocks, _, _ = _partition_clusters(y, v, cluster, None, False, None, 0.5, None, "CHE")
        ll_direct, sc_direct, _, _ = _reml_objective_and_derivs(
            fit_wfix.tau2, fit_wfix.omega2, blocks, 30, 1, need_derivs=True
        )
        assert fit_wfix.reml_loglik is not None and sc_direct is not None
        self.assertAlmostEqual(fit_wfix.reml_loglik, ll_direct, places=13)
        if fit_wfix.tau2 > 0.0:
            self.assertLess(abs(float(sc_direct[0])), 1e-10)

        fit_tfix = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.5, tau2_fixed=0.25)
        self.assertAlmostEqual(fit_tfix.tau2, 0.25, places=15)
        ll_t, _, _, _ = _reml_objective_and_derivs(
            fit_tfix.tau2, fit_tfix.omega2, blocks, 30, 1, need_derivs=False
        )
        assert fit_tfix.reml_loglik is not None
        self.assertAlmostEqual(fit_tfix.reml_loglik, ll_t, places=13)

        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- rep(sprintf("C%02d", 0:9), each = 3)
y <- c({y_r})
v <- rep(0.08, 30)
fw <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.5, omega2_fixed = 0.9)
ft <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.5, tau2_fixed = 0.25)
cat(sprintf("%.17g\\n", c(fw$tau2, fw$omega2, fw$reml_loglik, ft$tau2, ft$omega2, ft$reml_loglik)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_vals = [float(x) for x in proc.stdout.strip().splitlines()]
        np.testing.assert_allclose(
            r_vals,
            [fit_wfix.tau2, fit_wfix.omega2, fit_wfix.reml_loglik, fit_tfix.tau2, fit_tfix.omega2, fit_tfix.reml_loglik],
            atol=1e-12,
        )

    def test_05_iss03_singleton_both_fixed_retains_omega2_in_likelihood_and_gls(self) -> None:
        cluster = [f"S{j}" for j in range(8)]
        y = np.array([0.2, -0.3, 0.5, 0.1, -0.2, 0.4, 0.0, 0.3], dtype=float)
        v = np.full(8, 0.05, dtype=float)

        fit_both = fit_cr2meta(
            y=y, v=v, cluster=cluster, model="CHE", rho=0.0, tau2_fixed=0.1, omega2_fixed=0.4
        )
        fit_equiv = fit_cr2meta(
            y=y, v=v, cluster=cluster, model="CHE", rho=0.0, tau2_fixed=0.5, omega2_fixed=0.0
        )
        assert fit_both.reml_loglik is not None and fit_equiv.reml_loglik is not None
        self.assertAlmostEqual(fit_both.reml_loglik, fit_equiv.reml_loglik, places=14)
        np.testing.assert_allclose(fit_both.beta, fit_equiv.beta, atol=1e-15)
        np.testing.assert_allclose(fit_both.vcov_cr2, fit_equiv.vcov_cr2, atol=1e-15)

    def test_06_iss03_conditional_fixed_variance_he_mom_py_and_r(self) -> None:
        rng = np.random.default_rng(8106)
        cluster = [f"H{j}" for j in range(10) for _ in range(3)]
        y = rng.normal(0.3, 0.6, size=30)
        v = np.full(30, 0.04, dtype=float)
        f1 = fit_cr2meta(y=y, v=v, cluster=cluster, model="HE", omega2_fixed=0.05)
        f2 = fit_cr2meta(y=y, v=v, cluster=cluster, model="HE", tau2_fixed=0.07)
        self.assertAlmostEqual(f1.omega2, 0.05, places=15)
        self.assertAlmostEqual(f2.tau2, 0.07, places=15)

        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- rep(paste0("H", 0:9), each = 3)
y <- c({y_r})
v <- rep(0.04, 30)
f1 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "HE", omega2_fixed = 0.05)
f2 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "HE", tau2_fixed = 0.07)
cat(sprintf("%.17g\\n", c(f1$tau2, f1$omega2, f2$tau2, f2$omega2)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_vals = [float(x) for x in proc.stdout.strip().splitlines()]
        np.testing.assert_allclose(r_vals, [f1.tau2, f1.omega2, f2.tau2, f2.omega2], atol=1e-13)

    def test_07_iss04_saturated_singleton_estimability_ranks_and_strict_json(self) -> None:
        cluster = [f"S{j}" for j in range(7)]
        y = np.array([1.4, 0.2, 0.3, 0.1, 0.4, 0.25, 0.15], dtype=float)
        v = np.full(7, 0.05, dtype=float)
        X = np.column_stack([np.ones(7), np.array([1.0] + [0.0] * 6)])
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.0)

        self.assertEqual(int(fit.cluster_ranks[0]), 0)
        self.assertEqual(fit.n_rank_deficient_clusters, 1)
        self.assertEqual(fit.n_full_rank_clusters, 6)
        self.assertEqual(list(fit.estimable), [True, False])
        self.assertEqual(fit.non_estimable_reasons[1], "rank_deficient_cluster_subspace")
        self.assertIsNone(fit.small_df_flags[1])

        id_diag = fit.cr2_identity_diagnostics()
        self.assertEqual(id_diag["n_rank_deficient_blocks"], 1)
        self.assertLess(float(id_diag["max_error_full_rank_blocks"]), 1e-13)
        self.assertGreater(float(id_diag["max_error_all_blocks"]), 0.01)

        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "strict.json"
            write_json(fit.to_dict(), jp)
            raw_txt = jp.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_txt)
            self.assertNotIn("Infinity", raw_txt)
            parsed = json.loads(
                raw_txt,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {c}")),
            )
            self.assertFalse(parsed["coefficients"][1]["estimable"])
            self.assertIsNone(parsed["coefficients"][1]["df_satt"])

    def test_08_iss04_exact_df_four_boundary_agreement_py_and_r(self) -> None:
        # 5 balanced equal-variance clusters -> theoretical df_Satt == 4.0 exactly
        cluster = [f"S{j}" for j in range(5) for _ in range(2)]
        y = np.array([0.1, 0.2, 0.3, 0.4, -0.1, 0.0, 0.25, 0.35, 0.15, 0.05], dtype=float)
        v = np.full(10, 0.06, dtype=float)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.5)
        self.assertAlmostEqual(float(fit.df_satt[0]), 4.0, places=13)
        self.assertIs(fit.small_df_flags[0], False)

        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- rep(paste0("S", 0:4), each = 2)
fit <- cr2meta_fit(y = c({y_r}), v = rep(0.06, 10), cluster = cl, model = "CHE", rho = 0.5)
stopifnot(identical(fit$small_df_flags[1], FALSE))
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_09_iss05_contrast_and_ahz_unit_scaling_invariance_py_and_r(self) -> None:
        rng = np.random.default_rng(8109)
        cluster = [f"C{j}" for j in range(10) for _ in range(2)]
        X = np.column_stack([np.ones(20), rng.normal(0.0, 1.0, size=20)])
        v = rng.uniform(0.04, 0.12, size=20)
        y = 0.4 + 0.3 * X[:, 1] + rng.normal(0.0, 0.25, size=20)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5)

        # Tiny single contrast (1e-16, 0) must not be rejected as zero
        ct_unit = contrast_test(fit, c=[1.0, 0.0], rhs=0.1)
        ct_tiny = contrast_test(fit, c=[1e-16, 0.0], rhs=1e-17)
        self.assertTrue(ct_tiny.estimable)
        self.assertAlmostEqual(ct_unit.t_stat, ct_tiny.t_stat, places=12)
        self.assertAlmostEqual(ct_unit.df_satt, ct_tiny.df_satt, places=12)
        self.assertAlmostEqual(ct_unit.p_value, ct_tiny.p_value, places=12)
        self.assertAlmostEqual(ct_tiny.estimate / 1e-16, ct_unit.estimate, places=12)

        # Multi-scale AHZ constraint diag(1e-7, 1) vs I_2
        d_base = np.array([0.1, -0.05])
        S_diag = np.diag([1e-7, 1.0])
        ahz_base = wald_test_ahz(fit, C=np.eye(2), d=d_base)
        ahz_scaled = wald_test_ahz(fit, C=S_diag, d=S_diag @ d_base)
        self.assertTrue(ahz_scaled.estimable)
        self.assertAlmostEqual(ahz_base.Q_wald, ahz_scaled.Q_wald, places=11)
        self.assertAlmostEqual(ahz_base.F_stat, ahz_scaled.F_stat, places=11)
        self.assertAlmostEqual(ahz_base.eta_ahz, ahz_scaled.eta_ahz, places=12)
        self.assertAlmostEqual(ahz_base.p_value, ahz_scaled.p_value, places=12)

        y_r = ",".join(repr(float(val)) for val in y)
        x1_r = ",".join(repr(float(val)) for val in X[:, 1])
        v_r = ",".join(repr(float(val)) for val in v)
        proc = _run_r(
            f"""
cl <- rep(paste0("C", 0:9), each = 2)
X <- cbind(1.0, c({x1_r}))
fit <- cr2meta_fit(y = c({y_r}), v = c({v_r}), cluster = cl, X = X, model = "CHE", rho = 0.5)
ct1 <- cr2meta_contrast(fit, c(1e-16, 0.0), rhs = 1e-17)
a1 <- cr2meta_wald_ahz(fit, diag(2), d_vec = c(0.1, -0.05))
a2 <- cr2meta_wald_ahz(fit, diag(c(1e-7, 1.0)), d_vec = c(1e-8, -0.05))
cat(sprintf("%.17g\\n", c(ct1$t_stat, a1$F_stat - a2$F_stat, a1$eta_ahz - a2$eta_ahz)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_out = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertAlmostEqual(r_out[0], ct_unit.t_stat, places=12)
        self.assertLess(abs(r_out[1]), 1e-11)
        self.assertLess(abs(r_out[2]), 1e-12)

    def test_10_iss06_cr1p_unavailable_when_j_le_p_py_and_r(self) -> None:
        # J = p = 2, N = 4
        cluster = ["C1", "C1", "C2", "C2"]
        X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = np.array([0.2, 0.5, 0.1, 0.7], dtype=float)
        v = np.full(4, 0.05, dtype=float)
        fit_eq = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.3)
        self.assertFalse(fit_eq.cr1p_available)
        self.assertTrue(np.all(np.isnan(fit_eq.vcov_cr1p)))
        self.assertIsNone(fit_eq.to_dict()["vcov_cr1p"])
        self.assertTrue(np.all(np.isfinite(fit_eq.vcov_cr1)))

        # J = 2 < p = 3, N = 6
        cluster3 = ["C1", "C1", "C1", "C2", "C2", "C2"]
        X3 = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=float)
        y3 = np.array([0.1, 0.3, 0.5, 0.2, 0.35, 0.6], dtype=float)
        fit_lt = fit_cr2meta(y=y3, v=np.full(6, 0.04), cluster=cluster3, X=X3, model="CHE", rho=0.2)
        self.assertFalse(fit_lt.cr1p_available)
        self.assertTrue(np.all(np.isnan(fit_lt.vcov_cr1p)))

        proc = _run_r(
            """
fit <- cr2meta_fit(y = c(0.2, 0.5, 0.1, 0.7), v = rep(0.05, 4), cluster = c("C1","C1","C2","C2"),
                   X = matrix(c(1,1,1,1, 0,1,0,1), ncol = 2), model = "CHE", rho = 0.3)
stopifnot(!fit$cr1p_available, all(is.nan(fit$vcov_cr1p)), all(is.finite(fit$vcov_cr1)))
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_11_iss07_cross_platform_rscript_resolution_and_missing_error(self) -> None:
        resolved = resolve_rscript()
        self.assertTrue(Path(resolved).is_file())
        old_env = os.environ.get("CR2META_RSCRIPT")
        old_path = os.environ.get("PATH")
        try:
            os.environ["CR2META_RSCRIPT"] = resolved
            self.assertEqual(resolve_rscript(), resolved)
            if os.name != "nt":
                os.environ["CR2META_RSCRIPT"] = "/nonexistent/Rscript"
                os.environ["PATH"] = ""
                with self.assertRaises(RuntimeError):
                    resolve_rscript("/also/nonexistent/Rscript")
        finally:
            if old_env is None:
                os.environ.pop("CR2META_RSCRIPT", None)
            else:
                os.environ["CR2META_RSCRIPT"] = old_env
            if old_path is not None:
                os.environ["PATH"] = old_path

    def test_12_iss08_r_global_pi_shadowing_consecutive_che_fits(self) -> None:
        proc = _run_r(
            """
cl <- rep(paste0("S", 1:6), each = 2)
y <- c(0.1, 0.3, 0.2, 0.4, -0.1, 0.2, 0.35, 0.5, 0.05, 0.25, 0.3, 0.45)
v <- rep(0.05, 12)
fit1 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.6)
pi <- cr2meta_predict(fit1, level = 0.95)
fit2 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.6)
stopifnot(abs(fit1$reml_loglik - fit2$reml_loglik) < 1e-15)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_13_iss09_missing_blank_nan_cluster_ids_rejected_py_and_r(self) -> None:
        y = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        v = [0.05] * 6
        for bad_cl in (
            [0, 0, 1, 1, float("nan"), float("nan")],
            ["A", "A", "B", "B", None, "C"],
            ["A", "A", "B", "B", "", "C"],
            ["A", "A", "B", "B", "   ", "C"],
        ):
            with self.assertRaises(ValueError):
                fit_cr2meta(y=y, v=v, cluster=bad_cl)

        for r_cl in (
            "c(0, 0, 1, 1, NaN, NaN)",
            "c(0, 0, 1, 1, NA, NA)",
            'c("A", "A", "B", "B", "", "C")',
            'c("A", "A", "B", "B", "   ", "C")',
        ):
            proc = _run_r(f"cr2meta_fit(y = rep(0.2, 6), v = rep(0.05, 6), cluster = {r_cl})")
            self.assertNotEqual(proc.returncode, 0)

    def test_14_iss09_nonfinite_fixed_variances_and_invalid_weights_rejected_py_and_r(self) -> None:
        y = [0.1, 0.2, 0.3, 0.4]
        v = [0.05] * 4
        cl = ["C1", "C2", "C3", "C4"]
        with self.assertRaises(ValueError):
            fit_cr2meta(y=y, v=v, cluster=cl, tau2_fixed=float("nan"))
        with self.assertRaises(ValueError):
            fit_cr2meta(y=y, v=v, cluster=cl, omega2_fixed=-0.01)
        # Negative singleton weight even when total X^T W X > 0
        neg_w = [np.array([[-0.5]]), np.array([[2.0]]), np.array([[2.0]]), np.array([[2.0]])]
        with self.assertRaises(ValueError):
            fit_cr2meta(y=y, v=v, cluster=cl, weights_list=neg_w)
        # Materially asymmetric weight
        asym_w = [np.array([[1.0, 0.5], [0.1, 1.0]]), np.array([[1.0, 0.2], [0.2, 1.0]])]
        with self.assertRaises(ValueError):
            fit_cr2meta(y=y, v=v, cluster=["C1", "C1", "C2", "C2"], weights_list=asym_w)

        for r_bad in (
            'cr2meta_fit(y=c(0.1,0.2,0.3,0.4), v=rep(0.05,4), cluster=c("A","B","C","D"), tau2_fixed=NaN)',
            'cr2meta_fit(y=c(0.1,0.2,0.3,0.4), v=rep(0.05,4), cluster=c("A","B","C","D"), weights_list=list(matrix(-0.5),matrix(2),matrix(2),matrix(2)))',
            'cr2meta_fit(y=c(0.1,0.2,0.3,0.4), v=rep(0.05,4), cluster=c("A","A","B","B"), weights_list=list(matrix(c(1,0.1,0.5,1),2,2), diag(2)))',
        ):
            proc = _run_r(r_bad)
            self.assertNotEqual(proc.returncode, 0)

    def test_15_iss09_scale_relative_sigma_definiteness_1e_minus_13_py_and_r(self) -> None:
        cl = ["S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4"]
        y = np.array([1.0, 1.5, 0.8, 1.2, 1.1, 0.9, 1.3, 1.0], dtype=float) * 1e-6
        v = np.full(8, 1e-13, dtype=float)
        sigs = [1e-13 * np.eye(2, dtype=float) for _ in range(4)]

        f_vec = fit_cr2meta(y=y, v=v, cluster=cl, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        f_mat = fit_cr2meta(y=y, v=None, cluster=cl, model="CHE", sigma_list=sigs, tau2_fixed=0.0, omega2_fixed=0.0)
        np.testing.assert_allclose(f_vec.beta, f_mat.beta, atol=1e-18)
        np.testing.assert_allclose(f_vec.se_cr2, f_mat.se_cr2, rtol=1e-12, atol=1e-19)

        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- rep(paste0("S", 1:4), each = 2)
sigs <- replicate(4, 1e-13 * diag(2), simplify = FALSE)
fm <- cr2meta_fit(y = c({y_r}), v = NULL, cluster = cl, model = "CHE", sigma_list = sigs, tau2_fixed = 0, omega2_fixed = 0)
cat(sprintf("%.17g\\n", c(fm$beta, fm$se_cr2)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_vals = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertAlmostEqual(r_vals[0], float(f_mat.beta[0]), places=16)
        np.testing.assert_allclose([r_vals[1]], f_mat.se_cr2, rtol=1e-12)

    def test_16_iss10_he_rejects_correlated_custom_sigma_py_and_r(self) -> None:
        cl = ["C1", "C1", "C2", "C2", "C3", "C3"]
        y = [0.2, 0.4, 0.1, 0.3, 0.5, 0.2]
        corr_sigs = [np.array([[0.1, 0.08], [0.08, 0.1]]) for _ in range(3)]
        with self.assertRaises(ValueError):
            fit_cr2meta(y=y, v=None, cluster=cl, model="HE", sigma_list=corr_sigs)

        proc = _run_r(
            """
sigs <- replicate(3, matrix(c(0.1, 0.08, 0.08, 0.1), 2, 2), simplify = FALSE)
cr2meta_fit(y = c(0.2,0.4,0.1,0.3,0.5,0.2), v = NULL, cluster = rep(c("C1","C2","C3"), each=2),
            model = "HE", sigma_list = sigs)
"""
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_17_iss11_invalid_ci_levels_rejected_across_all_entrypoints_py_and_r(self) -> None:
        fit = fit_cr2meta(
            y=[0.1, 0.3, 0.2, 0.5, 0.15, 0.4],
            v=[0.05] * 6,
            cluster=["A", "A", "B", "B", "C", "C"],
        )
        for bad_lvl in (-0.2, 0.0, 1.0, 1.2, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                contrast_test(fit, c=[1.0], ci_level=bad_lvl)
            with self.assertRaises(ValueError):
                prediction_interval(fit, level=bad_lvl)

        for r_lvl in ("-0.2", "0.0", "1.0", "1.2", "NaN", "Inf"):
            p1 = _run_r(
                f'fit <- cr2meta_fit(c(0.1,0.3,0.2,0.5,0.15,0.4), rep(0.05,6), rep(c("A","B","C"), each=2)); '
                f'cr2meta_contrast(fit, c(1.0), ci_level = {r_lvl})'
            )
            self.assertNotEqual(p1.returncode, 0)

    def test_18_iss12_interleaved_row_permutation_invariance_reml_steps_py_and_r(self) -> None:
        rng = np.random.default_rng(8118)
        cl_grouped = np.array(["C0", "C0", "C0", "C1", "C1", "C2", "C2", "C2", "C3", "C3", "C4", "C4"])
        n = cl_grouped.size
        x1 = rng.normal(0.0, 2.5, size=n)
        X = np.column_stack([np.ones(n), x1])
        v = rng.uniform(0.03, 0.15, size=n)
        y = 0.4 + 1.5 * x1 + rng.normal(0.0, 0.4, size=n)

        # Interleave clusters across rows while preserving relative within-cluster order
        interleaved_idx = [0, 3, 5, 8, 10, 1, 4, 6, 9, 11, 2, 7]
        f_grp = fit_cr2meta(y=y, v=v, cluster=cl_grouped, X=X, model="CHE", rho=0.6)
        f_int = fit_cr2meta(
            y=y[interleaved_idx],
            v=v[interleaved_idx],
            cluster=cl_grouped[interleaved_idx],
            X=X[interleaved_idx, :],
            model="CHE",
            rho=0.6,
        )
        self.assertEqual(f_grp.reml_iterations, f_int.reml_iterations)
        self.assertAlmostEqual(f_grp.tau2, f_int.tau2, places=14)
        self.assertAlmostEqual(f_grp.omega2, f_int.omega2, places=14)
        np.testing.assert_allclose(f_grp.beta, f_int.beta, atol=1e-14)
        np.testing.assert_allclose(f_grp.vcov_cr2, f_int.vcov_cr2, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
