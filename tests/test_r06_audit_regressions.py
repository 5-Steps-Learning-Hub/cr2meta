"""Regression and cross-language parity tests for R05 -> R06 audit findings (ISS-02, ISS-05, ISS-15, ISS-39, ISS-41, ISS-44..ISS-47)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.linalg import block_diag

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
R_SCRIPT_FILE = REPO_ROOT / "r" / "cr2meta.R"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (  # noqa: E402
    contrast_test,
    fit_cr2meta,
    flatten_sensitivity_rows,
    load_csv_dataset,
    prediction_interval,
    resolve_rscript,
    rho_sensitivity,
    wald_test_ahz,
)
from cr2meta.cli import main as cli_main  # noqa: E402


def _run_r(code: str) -> subprocess.CompletedProcess[str]:
    rscript = resolve_rscript()
    full_code = f'source("{R_SCRIPT_FILE.as_posix()}")\n' + code
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False, encoding="utf-8") as tf:
        tf.write(full_code)
        script_path = Path(tf.name)
    try:
        return subprocess.run(
            [rscript, "--vanilla", str(script_path)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    finally:
        script_path.unlink(missing_ok=True)


class TestR06AuditRegressions(unittest.TestCase):
    """Deterministic Python + Base R regression suite for all R05 audit findings."""

    def test_01_iss44_che_reml_multimodal_global_max_and_repeated_obs_py_and_r(self) -> None:
        v0 = np.array([1.0 / 1024.0, 64.0, 0.5, 1024.0, 2.0], dtype=np.float64)
        y0 = np.array([1.75, -4.375, 1.25, -75.375, 5.0], dtype=np.float64)

        for nrep, exp_ll in ((1, -15.270715151910533), (2, -25.410585262371867), (3, None), (4, None)):
            ids = np.repeat(np.arange(1, 6), nrep)
            y = np.repeat(y0, nrep)
            v = np.repeat(v0 * float(nrep), nrep)
            X = np.ones((len(y), 1), dtype=np.float64)

            fit = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.0)
            self.assertTrue(fit.converged)
            assert fit.reml_max_projected_score is not None and fit.reml_loglik is not None
            self.assertLessEqual(fit.reml_max_projected_score, 1e-12)
            self.assertAlmostEqual(fit.tau2, 1.4794986694272, places=10)
            self.assertEqual(fit.omega2, 0.0)
            self.assertAlmostEqual(float(fit.beta[0]), 2.0954221893, places=9)
            if exp_ll is not None:
                self.assertAlmostEqual(fit.reml_loglik, exp_ll, places=9)

            pi_res = prediction_interval(fit, x_new=[1.0], level=0.95)
            self.assertTrue(pi_res.estimable)
            self.assertAlmostEqual(pi_res.pi_lower, -4.6382155581, places=8)
            self.assertAlmostEqual(pi_res.pi_upper, 8.8290599368, places=8)

        proc = _run_r(
            """
v0 <- c(1.0 / 1024.0, 64.0, 0.5, 1024.0, 2.0)
y0 <- c(1.75, -4.375, 1.25, -75.375, 5.0)
f1 <- cr2meta_fit(y0, v0, 1:5, matrix(1.0, 5L, 1L), model = "CHE", rho = 0.0)
p1 <- cr2meta_predict(f1, x_new = c(1.0), level = 0.95)
f2 <- cr2meta_fit(rep(y0, each = 2L), rep(v0 * 2.0, each = 2L), rep(1:5, each = 2L),
                  matrix(1.0, 10L, 1L), model = "CHE", rho = 0.0)
p2 <- cr2meta_predict(f2, x_new = c(1.0), level = 0.95)
stopifnot(f1$converged, f2$converged, p1$estimable, p2$estimable)
cat(sprintf("%.17g\\n", c(f1$tau2, f1$omega2, f1$reml_loglik, f1$beta[1L], p1$pi_lower, p1$pi_upper,
                          f2$tau2, f2$omega2, f2$reml_loglik, f2$beta[1L], p2$pi_lower, p2$pi_upper)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        f1_py = fit_cr2meta(y0, v0, np.arange(1, 6), np.ones((5, 1)), model="CHE", rho=0.0)
        p1_py = prediction_interval(f1_py, x_new=[1.0])
        f2_py = fit_cr2meta(np.repeat(y0, 2), np.repeat(v0 * 2.0, 2), np.repeat(np.arange(1, 6), 2), np.ones((10, 1)), model="CHE", rho=0.0)
        p2_py = prediction_interval(f2_py, x_new=[1.0])
        assert f1_py.reml_loglik is not None and f2_py.reml_loglik is not None
        py_vec = [
            f1_py.tau2, f1_py.omega2, f1_py.reml_loglik, float(f1_py.beta[0]), p1_py.pi_lower, p1_py.pi_upper,
            f2_py.tau2, f2_py.omega2, f2_py.reml_loglik, float(f2_py.beta[0]), p2_py.pi_lower, p2_py.pi_upper,
        ]
        np.testing.assert_allclose(rv, py_vec, rtol=0.0, atol=1e-12)

    def test_02_iss45_unidentifiable_tau2_under_saturated_study_fixed_effects_py_and_r(self) -> None:
        ids = np.repeat(np.arange(1, 6), 3)
        X = np.repeat(np.eye(5, dtype=np.float64), 3, axis=0)
        y = np.array(
            [5.0, -3.0, 1.0, 12.0, 4.0, 8.0, -2.0, -9.0, -1.0, 0.5, 6.5, -4.0, 3.0, 9.0, -3.0],
            dtype=np.float64,
        )
        v = np.tile([0.25, 0.5, 1.0], 5)
        perms = [
            np.arange(15),
            np.random.default_rng(101).permutation(15),
            np.arange(14, -1, -1),
        ]

        for mdl in ("CHE", "CE", "HE"):
            rho_use = 0.0 if mdl == "HE" else 0.5
            ref_fit = fit_cr2meta(y, v, ids, X, model=mdl, rho=rho_use)
            self.assertEqual(ref_fit.tau2, 0.0)
            self.assertFalse(ref_fit.tau2_identifiable)
            self.assertEqual(ref_fit.omega2_identifiable, mdl in ("CHE", "HE"))
            self.assertFalse(ref_fit.total_heterogeneity_identifiable)
            if mdl in ("CHE", "HE"):
                self.assertGreater(ref_fit.omega2, 10.0)

            pi_unid = prediction_interval(ref_fit, x_new=[0.2, 0.2, 0.2, 0.2, 0.2])
            self.assertFalse(pi_unid.estimable)
            self.assertEqual(pi_unid.non_estimable_reason, "unidentifiable_heterogeneity_component")

            for perm in perms[1:]:
                fp = fit_cr2meta(y[perm], v[perm], ids[perm], X[perm], model=mdl, rho=rho_use)
                self.assertEqual(fp.tau2, 0.0)
                self.assertAlmostEqual(fp.omega2, ref_fit.omega2, places=12)
                if mdl == "CHE":
                    assert fp.reml_loglik is not None and ref_fit.reml_loglik is not None
                    self.assertAlmostEqual(fp.reml_loglik, ref_fit.reml_loglik, places=12)

        # Flat fixed-tau2 REML profile check & identifiable total heterogeneity once tau2_fixed is user-supplied
        che_ref = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.5)
        assert che_ref.reml_loglik is not None
        for t_fixed in (0.0, 1.0, 10.0):
            f_fix = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.5, tau2_fixed=t_fixed, omega2_fixed=che_ref.omega2)
            assert f_fix.reml_loglik is not None
            self.assertAlmostEqual(f_fix.reml_loglik, che_ref.reml_loglik, places=11)
            self.assertTrue(f_fix.total_heterogeneity_identifiable)
            # Pure study indicators are single-cluster parameters, so x_new on study dummies now hits cluster-subspace guard
            pi_fix_dummy = prediction_interval(f_fix, x_new=[0.2, 0.2, 0.2, 0.2, 0.2])
            self.assertFalse(pi_fix_dummy.estimable)
            self.assertEqual(pi_fix_dummy.non_estimable_reason, "rank_deficient_cluster_subspace")

        # Adding an across-study within-cluster covariate z (with homoscedastic within-cluster v):
        # tau^2 remains unidentifiable until fixed, whereas the z contrast is estimable
        X_with_z = np.column_stack([X, np.tile([-1.0, 0.0, 1.0], 5)])
        v_eq = np.ones(15, dtype=np.float64)
        f_z_free = fit_cr2meta(y, v_eq, ids, X_with_z, model="CHE", rho=0.5)
        self.assertTrue(bool(f_z_free.estimable[5]))
        self.assertFalse(f_z_free.total_heterogeneity_identifiable)
        pi_z_free = prediction_interval(f_z_free, x_new=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertFalse(pi_z_free.estimable)
        self.assertEqual(pi_z_free.non_estimable_reason, "unidentifiable_heterogeneity_component")

        f_z_fix = fit_cr2meta(y, v_eq, ids, X_with_z, model="CHE", rho=0.5, tau2_fixed=1.0)
        self.assertTrue(bool(f_z_fix.estimable[5]))
        self.assertTrue(f_z_fix.total_heterogeneity_identifiable)
        pi_z_fix = prediction_interval(f_z_fix, x_new=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertTrue(pi_z_fix.estimable)
        self.assertTrue(math.isfinite(pi_z_fix.pi_lower) and math.isfinite(pi_z_fix.pi_upper))

        y_r = ",".join(repr(float(val)) for val in y)
        v_r = ",".join(repr(float(val)) for val in v)
        proc = _run_r(
            f"""
ids <- rep(1:5, each = 3L)
X <- diag(5L)[rep(1:5, each = 3L), ]
y <- c({y_r})
v <- c({v_r})
rev_i <- 15:1
f_che <- cr2meta_fit(y[rev_i], v[rev_i], ids[rev_i], X[rev_i, ], model = "CHE", rho = 0.5)
f_he <- cr2meta_fit(y[rev_i], v[rev_i], ids[rev_i], X[rev_i, ], model = "HE", rho = 0.0)
f_ce <- cr2meta_fit(y[rev_i], v[rev_i], ids[rev_i], X[rev_i, ], model = "CE", rho = 0.5)
p_che <- cr2meta_predict(f_che, x_new = rep(0.2, 5L))
stopifnot(f_che$tau2 == 0.0, !f_che$tau2_identifiable, f_che$omega2_identifiable, !f_che$total_heterogeneity_identifiable)
stopifnot(f_he$tau2 == 0.0, !f_he$tau2_identifiable, f_he$omega2_identifiable, !f_he$total_heterogeneity_identifiable)
stopifnot(f_ce$tau2 == 0.0, !f_ce$tau2_identifiable, !f_ce$omega2_identifiable, !f_ce$total_heterogeneity_identifiable)
stopifnot(!p_che$estimable, identical(p_che$non_estimable_reason, "unidentifiable_heterogeneity_component"))
cat(sprintf("%.17g\\n", c(f_che$omega2, f_che$reml_loglik, f_he$omega2)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        he_ref = fit_cr2meta(y, v, ids, X, model="HE", rho=0.0)
        self.assertAlmostEqual(rv[0], che_ref.omega2, places=12)
        self.assertAlmostEqual(rv[1], che_ref.reml_loglik, places=12)
        self.assertAlmostEqual(rv[2], he_ref.omega2, places=12)

    def test_03_iss02_and_iss15_fitted_group_shift_and_1e8_ahz_precision_py_and_r(self) -> None:
        X = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=np.float64)
        v = np.ones(6, dtype=np.float64)
        ids = np.arange(1, 7)
        y0 = np.array([1.0, 2.0, 0.0, 1.0, 2.0, 0.0], dtype=np.float64)
        exp_se = math.sqrt(1.0 / 3.0)

        for k in (0, 25, 47, 51):
            shift = float(2**k) if k > 0 else 0.0
            y = y0 + np.array([0.0, 0.0, 0.0, shift, shift, shift], dtype=np.float64)
            fit = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertTrue(np.all(fit.estimable))
            self.assertEqual(fit.non_estimable_reasons, [None, None])
            np.testing.assert_allclose(fit.vcov_cr2, np.diag([1.0 / 3.0, 1.0 / 3.0]), rtol=0.0, atol=1e-13)
            np.testing.assert_allclose(fit.se_cr2, [exp_se, exp_se], rtol=0.0, atol=1e-13)

            ct = contrast_test(fit, [0.0, 1.0], rhs=shift)
            self.assertTrue(ct.estimable)
            self.assertIsNone(ct.non_estimable_reason)
            self.assertAlmostEqual(ct.se_cr2, exp_se, places=13)
            self.assertAlmostEqual(ct.t_stat, math.sqrt(3.0), places=13)

            ahz = wald_test_ahz(fit, np.eye(2), d=[0.0, shift])
            self.assertTrue(ahz.estimable)
            self.assertIsNone(ahz.non_estimable_reason)
            self.assertAlmostEqual(ahz.F_stat, 2.0, places=12)
            self.assertAlmostEqual(ahz.eta_ahz, 2.0, places=12)
            self.assertAlmostEqual(ahz.p_value, 1.0 / 3.0, places=12)

        # Genuine zero-score shifted control must zero vcov_cr2 and report zero_cluster_score_variance
        sh47 = float(2**47)
        y_zero = np.array([1.0, 1.0, 1.0, 1.0 + sh47, 1.0 + sh47, 1.0 + sh47], dtype=np.float64)
        f_zero = fit_cr2meta(y_zero, v, ids, X, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        self.assertEqual(f_zero.estimable.tolist(), [False, False])
        self.assertEqual(f_zero.non_estimable_reasons, ["zero_cluster_score_variance", "zero_cluster_score_variance"])
        np.testing.assert_array_equal(f_zero.vcov_cr2, np.zeros((2, 2)))
        z_zero = wald_test_ahz(f_zero, np.eye(2), d=[0.0, sh47])
        self.assertFalse(z_zero.estimable)
        self.assertEqual(z_zero.non_estimable_reason, "zero_cluster_score_variance")

        # Noncommuting 10^8 dominant-weight stress fixture (ISS-02 F = 0.0092142780 & ISS-15 residual = 6.50971526e-10)
        rng = np.random.default_rng(381)
        ms = [3, 2, 1, 4, 2]
        n = sum(ms)
        ids_s = np.repeat(np.arange(len(ms)), ms)
        X_s = np.column_stack([np.ones(n), rng.normal(size=n)])
        y_s = rng.normal(size=n)
        wl_s, ph_s = [], []
        for j, m in enumerate(ms):
            a = rng.normal(size=(m, m))
            wl_s.append((a @ a.T / m + np.eye(m)) * (1e8 if j == 0 else 1.0))
            a = rng.normal(size=(m, m))
            ph_s.append(a @ a.T / m + np.eye(m))

        f_1e8 = fit_cr2meta(y_s, None, ids_s, X_s, sigma_list=ph_s, weights_list=wl_s, tau2_fixed=0.0, omega2_fixed=0.0)
        z_1e8 = wald_test_ahz(f_1e8, np.eye(2))
        self.assertTrue(z_1e8.estimable)
        self.assertAlmostEqual(z_1e8.F_stat, 0.00921427803381444, places=9)
        diag_1e8 = f_1e8.cr2_identity_diagnostics()
        self.assertFalse(diag_1e8["tolerance_met"])
        self.assertAlmostEqual(diag_1e8["max_error_full_rank_blocks"], 6.509715260466949e-10, delta=1e-15)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            np.savetxt(td_p / "d.csv", np.column_stack([ids_s, X_s, y_s]), fmt="%.17g", delimiter=",", header="id,icpt,x,y", comments="")
            np.savetxt(td_p / "w.csv", block_diag(*wl_s), fmt="%.17g", delimiter=",")
            np.savetxt(td_p / "p.csv", block_diag(*ph_s), fmt="%.17g", delimiter=",")
            proc = _run_r(
                f"""
X <- cbind(c(1, 1, 1, 0, 0, 0), c(0, 0, 0, 1, 1, 1))
v <- rep(1.0, 6L)
ids <- 1:6
sh <- 2.0^47
y <- c(1.0, 2.0, 0.0, 1.0 + sh, 2.0 + sh, 0.0 + sh)
f <- cr2meta_fit(y, v, ids, X, model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
ct <- cr2meta_contrast(f, c(0.0, 1.0), rhs = sh)
z <- cr2meta_wald_ahz(f, diag(2L), d_vec = c(0.0, sh))
stopifnot(all(f$estimable), ct$estimable, z$estimable,
          abs(f$se_cr2[2L] - sqrt(1.0 / 3.0)) < 1e-13, abs(z$F_stat - 2.0) < 1e-12)

fz <- cr2meta_fit(c(1, 1, 1, 1 + sh, 1 + sh, 1 + sh), v, ids, X, model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
zz <- cr2meta_wald_ahz(fz, diag(2L), d_vec = c(0.0, sh))
stopifnot(all(!fz$estimable), max(abs(fz$vcov_cr2)) == 0.0, !zz$estimable,
          identical(zz$non_estimable_reason, "zero_cluster_score_variance"))

d <- read.csv("{(td_p / 'd.csv').as_posix()}")
W <- as.matrix(read.csv("{(td_p / 'w.csv').as_posix()}", header = FALSE))
P <- as.matrix(read.csv("{(td_p / 'p.csv').as_posix()}", header = FALSE))
offs <- c(0L, 3L, 5L, 6L, 10L, 12L)
wl <- lapply(1:5, function(i) W[(offs[i]+1L):offs[i+1L], (offs[i]+1L):offs[i+1L], drop = FALSE])
ph <- lapply(1:5, function(i) P[(offs[i]+1L):offs[i+1L], (offs[i]+1L):offs[i+1L], drop = FALSE])
f8 <- cr2meta_fit(y = d$y, v = NULL, cluster = d$id, X = as.matrix(d[, c("icpt", "x")]),
                  sigma_list = ph, weights_list = wl, tau2_fixed = 0.0, omega2_fixed = 0.0)
z8 <- cr2meta_wald_ahz(f8, diag(2L))
dg8 <- cr2meta_identity_diagnostics(f8)
stopifnot(z8$estimable, !dg8$tolerance_met)
cat(sprintf("%.17g\\n", c(z8$F_stat, dg8$max_error_full_rank_blocks)), sep = "")
"""
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rv = [float(x) for x in proc.stdout.strip().splitlines()]
            self.assertAlmostEqual(rv[0], z_1e8.F_stat, places=12)
            self.assertAlmostEqual(rv[1], diag_1e8["max_error_full_rank_blocks"], places=15)

    def test_04_iss05_invertible_hypothesis_basis_change_and_dependent_rows_py_and_r(self) -> None:
        X = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=np.float64)
        v = np.ones(6, dtype=np.float64)
        ids = np.arange(1, 7)
        y = np.array([1.0, 2.0, 0.0, 1.0, 2.0, 0.0], dtype=np.float64)
        fit = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)

        d0 = np.array([0.25, -0.5], dtype=np.float64)
        ref_zero = wald_test_ahz(fit, np.eye(2))
        ref_d = wald_test_ahz(fit, np.eye(2), d=d0)

        for k in (0, 16, 32, 40, 48, 52):
            C_k = np.array([[1.0, 1.0], [1.0, 1.0 + (2.0 ** -k)]], dtype=np.float64)
            z_zero = wald_test_ahz(fit, C_k)
            self.assertTrue(z_zero.estimable, msg=f"Failed at k={k}")
            self.assertAlmostEqual(z_zero.F_stat, ref_zero.F_stat, places=12)
            self.assertAlmostEqual(z_zero.eta_ahz, ref_zero.eta_ahz, places=12)
            self.assertAlmostEqual(z_zero.p_value, ref_zero.p_value, places=12)

            d_k = C_k @ d0
            z_d = wald_test_ahz(fit, C_k, d=d_k)
            self.assertTrue(z_d.estimable, msg=f"Failed nonzero rhs at k={k}")
            self.assertAlmostEqual(z_d.F_stat, ref_d.F_stat, places=11)
            self.assertAlmostEqual(z_d.eta_ahz, ref_d.eta_ahz, places=12)
            self.assertAlmostEqual(z_d.p_value, ref_d.p_value, places=11)

        for C_dep in (
            np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float64),
            np.array([[1.0, 1.0], [1e-12, 1e-12]], dtype=np.float64),
        ):
            with self.assertRaises(ValueError):
                wald_test_ahz(fit, C_dep)

        proc = _run_r(
            """
X <- cbind(c(1, 1, 1, 0, 0, 0), c(0, 0, 0, 1, 1, 1))
v <- rep(1.0, 6L)
ids <- 1:6
y <- c(1.0, 2.0, 0.0, 1.0, 2.0, 0.0)
f <- cr2meta_fit(y, v, ids, X, model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
d0 <- c(0.25, -0.5)
zd_ref <- cr2meta_wald_ahz(f, diag(2L), d_vec = d0)
for (k in c(0L, 16L, 32L, 48L, 52L)) {
  Ck <- matrix(c(1.0, 1.0, 1.0, 1.0 + 2.0^(-k)), nrow = 2L, byrow = TRUE)
  z0 <- cr2meta_wald_ahz(f, Ck)
  zd <- cr2meta_wald_ahz(f, Ck, d_vec = as.numeric(Ck %*% d0))
  stopifnot(z0$estimable, abs(z0$F_stat - 2.0) < 1e-12, abs(z0$p_value - 1.0 / 3.0) < 1e-12)
  stopifnot(zd$estimable, abs(zd$F_stat - zd_ref$F_stat) < 1e-11, abs(zd$eta_ahz - zd_ref$eta_ahz) < 1e-12)
}
e_dep <- tryCatch({ cr2meta_wald_ahz(f, matrix(c(1, 1, 2, 2), nrow = 2L, byrow = TRUE)); FALSE }, error = function(e) TRUE)
stopifnot(e_dep)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_05_iss39_column_permutation_and_analytic_singleton_residual_py_and_r(self) -> None:
        ids = np.arange(1, 7)
        v = np.ones(6, dtype=np.float64)
        y = np.array([0.5, -2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)

        for k in (35, 44, 48, 50):
            delta = 2.0 ** (-k)
            x = np.array([2.0, 1.0 - 2.0 * delta, 1.0 - delta, 1.0, 1.0 + delta, 1.0 + 2.0 * delta], dtype=np.float64)
            b1_exact = (10.0 * delta * delta) / (1.0 + 12.0 * delta * delta)
            a1_exact = math.sqrt(1.0 / b1_exact)

            designs = [
                (np.column_stack([np.ones(6), x]), 1),
                (np.column_stack([np.ones(6), x - 1.0]), 1),
                (np.column_stack([x - 1.0, np.ones(6)]), 0),
                (np.column_stack([x, np.ones(6)]), 0),
            ]
            slope_ses: list[float] = []
            for X_d, slope_idx in designs:
                fit = fit_cr2meta(y, v, ids, X_d, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
                self.assertEqual(fit.cluster_structural_ranks.tolist(), [1, 1, 1, 1, 1, 1])
                self.assertEqual(fit.cluster_ranks.tolist(), [1, 1, 1, 1, 1, 1])
                self.assertTrue(np.all(fit.estimable))
                self.assertLess(abs(float(fit.B_blocks[0][0, 0]) - b1_exact) / b1_exact, 1e-12)
                self.assertLess(abs(float(fit.A_cr2_blocks[0][0, 0]) - a1_exact) / a1_exact, 1e-12)
                slope_ses.append(float(fit.se_cr2[slope_idx]))

            self.assertLess(max(slope_ses) - min(slope_ses), 1e-13)
            if k == 48:
                self.assertAlmostEqual(slope_ses[0], 3.2403703492039244, places=13)

        proc = _run_r(
            """
ids <- 1:6
v <- rep(1.0, 6L)
y <- c(0.5, -2.0, -1.0, 0.0, 1.0, 2.0)
dlt <- 2.0^(-48)
x <- c(2.0, 1.0 - 2.0 * dlt, 1.0 - dlt, 1.0, 1.0 + dlt, 1.0 + 2.0 * dlt)
b1_ex <- (10.0 * dlt * dlt) / (1.0 + 12.0 * dlt * dlt)
a1_ex <- sqrt(1.0 / b1_ex)
f_a <- cr2meta_fit(y, v, ids, cbind(1.0, x - 1.0), model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
f_b <- cr2meta_fit(y, v, ids, cbind(x - 1.0, 1.0), model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
f_c <- cr2meta_fit(y, v, ids, cbind(x, 1.0), model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
stopifnot(identical(f_a$cluster_structural_ranks, rep(1L, 6L)),
          identical(f_b$cluster_structural_ranks, rep(1L, 6L)),
          abs(f_a$A_cr2_blocks[[1L]][1L, 1L] - a1_ex) / a1_ex < 1e-12,
          abs(f_a$se_cr2[2L] - f_b$se_cr2[1L]) < 1e-13,
          abs(f_a$se_cr2[2L] - f_c$se_cr2[1L]) < 1e-13,
          abs(f_a$se_cr2[2L] - 3.2403703492039244) < 1e-13)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_06_iss41_stacked_design_1_plus_2m32_z_and_exact_collinear_guard_py_and_r(self) -> None:
        ids = np.repeat(np.arange(1, 7), 3)
        z = np.tile(np.array([-1.0, 0.0, 1.0], dtype=np.float64), 6)
        v = np.ones(18, dtype=np.float64)
        y = np.concatenate([np.tile([-1.0, 0.0, 1.0], 5), np.array([-1.0, 0.0, 3.0], dtype=np.float64)])

        f_ref = fit_cr2meta(y, v, ids, np.column_stack([np.ones(18), z]), model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        self.assertAlmostEqual(float(f_ref.beta[1]), 7.0 / 6.0, places=14)
        self.assertAlmostEqual(float(f_ref.se_cr2[1]), 1.0 / 6.0, places=14)

        for k in (16, 32, 40, 48):
            eps = 2.0 ** (-k)
            Xk = np.column_stack([np.ones(18), 1.0 + eps * z])
            fk = fit_cr2meta(y, v, ids, Xk, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertTrue(np.all(fk.estimable))
            self.assertAlmostEqual(float(fk.beta[1]) * eps, 7.0 / 6.0, places=12)
            self.assertAlmostEqual(float(fk.se_cr2[1]) * eps, 1.0 / 6.0, places=12)
            ck = contrast_test(fk, [0.0, eps])
            self.assertTrue(ck.estimable)
            self.assertAlmostEqual(ck.estimate, 7.0 / 6.0, places=12)
            self.assertAlmostEqual(ck.se_cr2, 1.0 / 6.0, places=12)

        with self.assertRaises(ValueError):
            fit_cr2meta(y, v, ids, np.column_stack([np.ones(18), np.full(18, 2.0)]), model="CHE", rho=0.0)

        proc = _run_r(
            """
ids <- rep(1:6, each = 3L)
z <- rep(c(-1.0, 0.0, 1.0), 6L)
v <- rep(1.0, 18L)
y <- c(rep(c(-1.0, 0.0, 1.0), 5L), c(-1.0, 0.0, 3.0))
for (k in c(16L, 32L, 48L)) {
  eps <- 2.0^(-k)
  fk <- cr2meta_fit(y, v, ids, cbind(1.0, 1.0 + eps * z), model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
  ck <- cr2meta_contrast(fk, c(0.0, eps))
  stopifnot(all(fk$estimable), ck$estimable,
            abs(fk$beta[2L] * eps - 7.0 / 6.0) < 1e-12,
            abs(fk$se_cr2[2L] * eps - 1.0 / 6.0) < 1e-12,
            abs(ck$se_cr2 - 1.0 / 6.0) < 1e-12)
}
e_col <- tryCatch({ cr2meta_fit(y, v, ids, cbind(1.0, rep(2.0, 18L)), model = "CHE", rho = 0.0); FALSE }, error = function(e) TRUE)
stopifnot(e_col)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_07_iss46_unique_coef_names_and_cli_intercept_collision_py_and_r(self) -> None:
        ids = np.arange(1, 7)
        v = np.ones(6, dtype=np.float64)
        X = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=np.float64)
        y = np.array([0.5, 1.0, 1.5, 3.5, 4.0, 4.5], dtype=np.float64)

        with self.assertRaises(ValueError):
            fit_cr2meta(y, v, ids, X, coef_names=["theta", "theta"])
        with self.assertRaises(ValueError):
            rho_sensitivity(y, v, ids, X, coef_names=["theta", "theta"])
        with self.assertRaises(ValueError):
            fit_cr2meta(y, v, ids, X, coef_names=["theta", "   "])

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "icpt_col.csv"
            x_cov = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0], dtype=np.float64)
            y_cov = 1.0 + 3.0 * x_cov + np.array([-0.1, 0.2, -0.1, 0.1, -0.2, 0.1], dtype=np.float64)
            with csv_p.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write("study_id,yi,vi,intercept\n")
                for sid, yv, xv in zip(ids, y_cov, x_cov):
                    fh.write(f"S{sid},{yv:.17g},1.0,{xv:.17g}\n")

            with self.assertRaises(ValueError):
                load_csv_dataset(csv_p, covariate_cols=["intercept"], include_intercept=True)
            with self.assertRaises(ValueError):
                load_csv_dataset(csv_p, covariate_cols=["intercept", "intercept"], include_intercept=False)

            # With include_intercept=False (--no-intercept), column literally named 'intercept' is valid and unambiguous
            y_l, v_l, cl_l, X_l, names_l, _ = load_csv_dataset(csv_p, covariate_cols=["intercept"], include_intercept=False)
            self.assertEqual(names_l, ["intercept"])
            self.assertEqual(X_l.shape, (6, 1))

            for sub_cmd in ("fit", "sensitivity"):
                out_b, err_b = io.StringIO(), io.StringIO()
                with redirect_stdout(out_b), redirect_stderr(err_b):
                    with self.assertRaises((ValueError, SystemExit)) as cm:
                        cli_main([sub_cmd, str(csv_p), "--covariates", "intercept"])
                if isinstance(cm.exception, SystemExit):
                    self.assertNotEqual(cm.exception.code, 0)

            json_no_icpt = Path(td) / "no_icpt_sens.json"
            with redirect_stdout(io.StringIO()):
                rc = cli_main(["sensitivity", str(csv_p), "--covariates", "intercept", "--no-intercept", "--json-out", str(json_no_icpt)])
            self.assertEqual(rc, 0)
            parsed = json.loads(json_no_icpt.read_text(encoding="utf-8"))
            self.assertIn("intercept", parsed[0]["coefficients"])

            proc = _run_r(
                f"""
ids <- 1:6
v <- rep(1.0, 6L)
X <- cbind(c(1, 1, 1, 0, 0, 0), c(0, 0, 0, 1, 1, 1))
y <- c(0.5, 1.0, 1.5, 3.5, 4.0, 4.5)
e1 <- tryCatch({{ cr2meta_fit(y, v, ids, X, coef_names = c("theta", "theta")); FALSE }}, error = function(e) TRUE)
e2 <- tryCatch({{ cr2meta_from_csv("{csv_p.as_posix()}", covariate_cols = "intercept", include_intercept = TRUE); FALSE }}, error = function(e) TRUE)
e3 <- tryCatch({{ cr2meta_from_csv("{csv_p.as_posix()}", covariate_cols = c("intercept", "intercept"), include_intercept = FALSE); FALSE }}, error = function(e) TRUE)
f_ok <- cr2meta_from_csv("{csv_p.as_posix()}", covariate_cols = "intercept", include_intercept = FALSE)
stopifnot(e1, e2, e3, identical(f_ok$coef_names, "intercept"))
cat("OK\\n")
"""
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_08_iss47_explicit_sigma_list_rho_metadata_and_sensitivity_py_and_r(self) -> None:
        ids = np.repeat(np.arange(1, 6), 2)
        y = np.array([1.2, 1.8, 0.9, 1.5, 2.1, 2.4, 1.0, 1.3, 2.0, 2.6], dtype=np.float64)
        X = np.ones((10, 1), dtype=np.float64)
        corrs = [-0.25, 0.1, 0.2, 0.0, 0.4]
        sigmas = [np.array([[1.0, r], [r, 1.0]], dtype=np.float64) for r in corrs]

        for mdl in ("CHE", "CE"):
            f_neg = fit_cr2meta(y, None, ids, X, model=mdl, rho=-0.8, sigma_list=sigmas)
            f_pos = fit_cr2meta(y, None, ids, X, model=mdl, rho=0.99, sigma_list=sigmas)
            f_none = fit_cr2meta(y, None, ids, X, model=mdl, rho=None, sigma_list=sigmas)

            for f_obj, exp_req in ((f_neg, -0.8), (f_pos, 0.99), (f_none, None)):
                self.assertIsNone(f_obj.rho)
                self.assertTrue(f_obj.custom_sigma)
                self.assertEqual(f_obj.requested_rho, exp_req)
                d_ser = f_obj.to_dict()
                self.assertIsNone(d_ser["rho"])
                self.assertTrue(d_ser["custom_sigma"])
                self.assertEqual(d_ser["requested_rho"], exp_req)
                self.assertIn("custom (sigma_list)", f_obj.summary_table())

            self.assertAlmostEqual(float(f_neg.beta[0]), float(f_pos.beta[0]), places=14)
            self.assertAlmostEqual(float(f_neg.beta[0]), float(f_none.beta[0]), places=14)
            self.assertAlmostEqual(float(f_neg.se_cr2[0]), float(f_none.se_cr2[0]), places=14)

            prof_custom = rho_sensitivity(y, None, ids, X, model=mdl, sigma_list=sigmas)
            self.assertEqual(len(prof_custom), 1)
            self.assertIsNone(prof_custom[0]["rho"])
            self.assertTrue(prof_custom[0]["custom_sigma"])
            flat_rows = flatten_sensitivity_rows(prof_custom)
            self.assertEqual(flat_rows[0]["rho"], "custom")

            with self.assertRaises(ValueError):
                rho_sensitivity(y, None, ids, X, rhos=[0.2, 0.6], model=mdl, sigma_list=sigmas)

        with self.assertRaises(ValueError):
            fit_cr2meta(y, np.ones(10), ids, X, model="CHE", rho=None)

        proc = _run_r(
            """
ids <- rep(1:5, each = 2L)
y <- c(1.2, 1.8, 0.9, 1.5, 2.1, 2.4, 1.0, 1.3, 2.0, 2.6)
X <- matrix(1.0, 10L, 1L)
corrs <- c(-0.25, 0.1, 0.2, 0.0, 0.4)
sigs <- lapply(corrs, function(r) matrix(c(1.0, r, r, 1.0), 2L, 2L))
for (mdl in c("CHE", "CE")) {
  fn <- cr2meta_fit(y, NULL, ids, X, model = mdl, rho = -0.8, sigma_list = sigs)
  fp <- cr2meta_fit(y, NULL, ids, X, model = mdl, rho = 0.99, sigma_list = sigs)
  f0 <- cr2meta_fit(y, NULL, ids, X, model = mdl, rho = NULL, sigma_list = sigs)
  stopifnot(is.na(fn$rho), is.na(fp$rho), is.na(f0$rho),
            fn$custom_sigma, fp$custom_sigma, f0$custom_sigma,
            fn$requested_rho == -0.8, fp$requested_rho == 0.99, is.na(f0$requested_rho),
            abs(fn$beta[1L] - f0$beta[1L]) < 1e-14, abs(fn$se_cr2[1L] - f0$se_cr2[1L]) < 1e-14)
  ps <- cr2meta_sensitivity(y, NULL, ids, X, model = mdl, sigma_list = sigs)
  stopifnot(length(ps) == 1L, is.na(ps[[1L]]$rho), ps[[1L]]$custom_sigma)
  e_grid <- tryCatch({ cr2meta_sensitivity(y, NULL, ids, X, rhos = c(0.2, 0.6), model = mdl, sigma_list = sigs); FALSE }, error = function(e) TRUE)
  stopifnot(e_grid)
}
e_null <- tryCatch({ cr2meta_fit(y, rep(1.0, 10L), ids, X, model = "CHE", rho = NULL); FALSE }, error = function(e) TRUE)
stopifnot(e_null)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
