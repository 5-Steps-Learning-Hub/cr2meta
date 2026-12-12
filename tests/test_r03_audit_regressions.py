"""Dedicated regression tests covering all mathematical, validation, and CSV parity edge cases."""

from __future__ import annotations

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
    build_sampling_cov_block,
    contrast_test,
    fit_cr2meta,
    load_csv_dataset,
    resolve_rscript,
    wald_test_ahz,
)

R_CR2META_PATH = (REPO_ROOT / "r" / "cr2meta.R").as_posix()


def _run_r(code: str) -> subprocess.CompletedProcess[str]:
    rscript_exe = resolve_rscript()
    full_script = f'source("{R_CR2META_PATH}")\n{code}\n'
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False, encoding="utf-8") as tf:
        tf.write(full_script)
        script_path = Path(tf.name)
    try:
        return subprocess.run(
            [rscript_exe, "--vanilla", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        script_path.unlink(missing_ok=True)


class TestR03AuditRegressions(unittest.TestCase):
    def test_01_dominant_weight_singleton_cr2_exact_and_row_order_invariant_py_and_r(self) -> None:
        # 5 independent singletons, intercept only, Phi = I, weights = (1e8, 1, 1, 1, 1), fixed zero heterogeneity
        y_orig = np.array([10.5, 0.2, -0.4, 0.7, -0.1], dtype=float)
        v_orig = np.ones(5, dtype=float)
        cl_orig = ["S1", "S2", "S3", "S4", "S5"]
        w_scalars = [1e8, 1.0, 1.0, 1.0, 1.0]
        w_orig = [np.array([[w]], dtype=float) for w in w_scalars]

        expected_a1 = (1e8 + 4.0) / math.sqrt(20.0)  # 22360680.669425107

        fit_fwd = fit_cr2meta(
            y=y_orig,
            v=v_orig,
            cluster=cl_orig,
            model="CHE",
            rho=0.0,
            weights_list=w_orig,
            tau2_fixed=0.0,
            omega2_fixed=0.0,
        )
        got_a1 = float(fit_fwd.A_cr2_blocks[0][0, 0])
        self.assertLess(abs(got_a1 - expected_a1) / expected_a1, 1e-14)
        diag_fwd = fit_fwd.cr2_identity_diagnostics()
        self.assertTrue(diag_fwd["tolerance_met"])
        self.assertLess(float(diag_fwd["max_error_full_rank_blocks"]), 1e-13)

        # Reverse order and middle order must give identical beta, vcov_cr2, se_cr2, df_satt, p_cr2
        for perm in ([4, 3, 2, 1, 0], [1, 3, 0, 4, 2]):
            fit_perm = fit_cr2meta(
                y=y_orig[perm],
                v=v_orig[perm],
                cluster=[cl_orig[i] for i in perm],
                model="CHE",
                rho=0.0,
                weights_list=[w_orig[i] for i in perm],
                tau2_fixed=0.0,
                omega2_fixed=0.0,
            )
            np.testing.assert_allclose(fit_perm.beta, fit_fwd.beta, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(fit_perm.vcov_cr2, fit_fwd.vcov_cr2, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(fit_perm.se_cr2, fit_fwd.se_cr2, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(fit_perm.df_satt, fit_fwd.df_satt, rtol=1e-13, atol=1e-13)

        # Base R exact parity on both forward and reversed orderings
        proc = _run_r(
            """
y <- c(10.5, 0.2, -0.4, 0.7, -0.1)
v <- rep(1.0, 5)
cl <- paste0("S", 1:5)
w_fwd <- lapply(c(1e8, 1, 1, 1, 1), function(w) matrix(w, 1, 1))
f_fwd <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.0,
                     weights_list = w_fwd, tau2_fixed = 0.0, omega2_fixed = 0.0)
rev_idx <- 5:1
f_rev <- cr2meta_fit(y = y[rev_idx], v = v[rev_idx], cluster = cl[rev_idx], model = "CHE", rho = 0.0,
                     weights_list = w_fwd[rev_idx], tau2_fixed = 0.0, omega2_fixed = 0.0)
cat(sprintf("%.17g\\n", c(
  f_fwd$A_cr2_blocks[[1]][1, 1],
  f_fwd$cr2_identity_diagnostics$max_error_full_rank_blocks,
  f_fwd$vcov_cr2[1, 1],
  f_rev$vcov_cr2[1, 1],
  f_fwd$df_satt[1],
  f_rev$df_satt[1]
)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_vals = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertLess(abs(r_vals[0] - expected_a1) / expected_a1, 1e-14)
        self.assertLess(r_vals[1], 1e-13)
        self.assertAlmostEqual(r_vals[2], float(fit_fwd.vcov_cr2[0, 0]), places=14)
        self.assertAlmostEqual(r_vals[3], float(fit_fwd.vcov_cr2[0, 0]), places=14)
        self.assertAlmostEqual(r_vals[4], float(fit_fwd.df_satt[0]), places=12)
        self.assertAlmostEqual(r_vals[5], float(fit_fwd.df_satt[0]), places=12)

    def test_02_small_positive_score_and_one_row_ahz_consistency_py_and_r(self) -> None:
        # 6 paired clusters where slope residual variation is genuine (~7e-7) while working variance is O(1)
        cluster = [f"P{j}" for j in range(6) for _ in range(2)]
        x1 = np.array([-1.0, 1.0] * 6, dtype=float)
        X = np.column_stack([np.ones(12), x1])
        deltas = np.array([1.2e-6, -0.8e-6, 1.5e-6, -1.1e-6, 0.9e-6, -0.8e-6], dtype=float)
        y = np.empty(12, dtype=float)
        for j in range(6):
            y[2 * j] = 0.2 * (j - 2.5) - deltas[j]
            y[2 * j + 1] = 0.2 * (j - 2.5) + deltas[j]
        v = np.full(12, 0.5, dtype=float)

        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.4, tau2_fixed=0.0, omega2_fixed=0.0)
        self.assertTrue(bool(fit.estimable[1]))
        self.assertGreater(float(fit.se_cr2[1]), 0.0)
        self.assertLess(float(fit.se_cr2[1]), 1e-5)

        for rhs_val in (0.0, 2.5e-7):
            ct = contrast_test(fit, [0.0, 1.0], rhs=rhs_val)
            ahz = wald_test_ahz(fit, np.array([[0.0, 1.0]]), d=[rhs_val])
            self.assertTrue(ct.estimable)
            self.assertTrue(ahz.estimable)
            self.assertAlmostEqual(ahz.F_stat, ct.t_stat * ct.t_stat, places=12)
            self.assertAlmostEqual(ahz.eta_ahz, ct.df_satt, places=12)
            self.assertAlmostEqual(ahz.p_value, ct.p_value, places=12)

        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- rep(paste0("P", 0:5), each = 2)
X <- cbind(1, rep(c(-1, 1), 6))
y <- c({y_r})
v <- rep(0.5, 12)
fit <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CHE", rho = 0.4,
                   tau2_fixed = 0.0, omega2_fixed = 0.0)
ct <- cr2meta_contrast(fit, c(0, 1), rhs = 2.5e-7)
ahz <- cr2meta_wald_ahz(fit, matrix(c(0, 1), nrow = 1), d_vec = c(2.5e-7))
stopifnot(fit$estimable[2], ct$estimable, ahz$estimable)
cat(sprintf("%.17g\\n", c(ct$se_cr2, ct$t_stat^2, ahz$F_stat, ct$df_satt, ahz$eta_ahz, ct$p_value, ahz$p_value)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertAlmostEqual(rv[0], float(fit.se_cr2[1]), places=14)
        self.assertAlmostEqual(rv[1], rv[2], places=12)
        self.assertAlmostEqual(rv[3], rv[4], places=12)
        self.assertAlmostEqual(rv[5], rv[6], places=12)

    def test_03_outcome_origin_shift_1e12_invariance_py_and_r(self) -> None:
        cluster = [f"C{j}" for j in range(6) for _ in range(2)]
        X = np.column_stack([np.ones(12), np.array([-1.0, 1.0] * 6)])
        y_base = np.array([0.4, 1.1, -0.3, 0.9, 0.2, -0.5, 0.8, 1.9, -0.4, 0.1, 0.5, 1.2], dtype=float)
        v = np.full(12, 0.2, dtype=float)

        fit_0 = fit_cr2meta(y=y_base, v=v, cluster=cluster, X=X, model="CHE", rho=0.3, tau2_fixed=0.05, omega2_fixed=0.02)
        fit_s6 = fit_cr2meta(
            y=y_base + 1e6, v=v, cluster=cluster, X=X, model="CHE", rho=0.3, tau2_fixed=0.05, omega2_fixed=0.02
        )
        self.assertAlmostEqual(float(fit_s6.beta[1]), float(fit_0.beta[1]), places=9)
        self.assertAlmostEqual(float(fit_s6.se_cr2[1]), float(fit_0.se_cr2[1]), places=9)

        fit_s = fit_cr2meta(
            y=y_base + 1e12, v=v, cluster=cluster, X=X, model="CHE", rho=0.3, tau2_fixed=0.05, omega2_fixed=0.02
        )
        self.assertTrue(bool(fit_s.estimable[1]))
        self.assertAlmostEqual(float(fit_s.se_cr2[1]), math.sqrt(float(fit_s.vcov_cr2[1, 1])), places=14)
        self.assertLess(abs(float(fit_s.beta[1]) - float(fit_0.beta[1])), 1e-3)
        self.assertLess(abs(float(fit_s.se_cr2[1]) - float(fit_0.se_cr2[1])), 1e-3)

        # Constant shifted outcome y = 1e12 must still flag zero_cluster_score_variance
        fit_const = fit_cr2meta(
            y=np.full(12, 1e12), v=v, cluster=cluster, X=X, model="CHE", rho=0.3, tau2_fixed=0.05, omega2_fixed=0.02
        )
        self.assertEqual(list(fit_const.estimable), [False, False])
        self.assertEqual(fit_const.non_estimable_reasons[1], "zero_cluster_score_variance")

        y_r = ",".join(repr(float(val)) for val in y_base)
        proc = _run_r(
            f"""
cl <- rep(paste0("C", 0:5), each = 2)
X <- cbind(1, rep(c(-1, 1), 6))
yb <- c({y_r})
v <- rep(0.2, 12)
fs <- cr2meta_fit(y = yb + 1e12, v = v, cluster = cl, X = X, model = "CHE", rho = 0.3,
                  tau2_fixed = 0.05, omega2_fixed = 0.02)
fc <- cr2meta_fit(y = rep(1e12, 12), v = v, cluster = cl, X = X, model = "CHE", rho = 0.3,
                  tau2_fixed = 0.05, omega2_fixed = 0.02)
stopifnot(fs$estimable[2], all(!fc$estimable))
cat(sprintf("%.17g\\n", c(fs$beta[2], fs$se_cr2[2])), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertAlmostEqual(rv[0], float(fit_s.beta[1]), places=13)
        self.assertAlmostEqual(rv[1], float(fit_s.se_cr2[1]), places=13)

    def test_04_singleton_all_four_fixed_free_combinations_che_and_he_py_and_r(self) -> None:
        # 5 singletons y = (-2, -1, 0, 1, 2), v = 0.2: sample variance = 2.5 -> v + tau^2 + omega^2 = 2.5
        y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
        v = np.full(5, 0.2, dtype=float)
        cl = [f"S{j}" for j in range(5)]

        exact_ll = -0.5 * (4.0 * math.log(2.0 * math.pi) + 5.0 * math.log(2.5) + math.log(2.0) + 4.0)
        # 1. Fixed tau^2 = 0.1, free omega^2 -> omega^2 = 2.2, loglik = -8.3130545528
        che_tfix = fit_cr2meta(y=y, v=v, cluster=cl, model="CHE", rho=0.0, tau2_fixed=0.1)
        he_tfix = fit_cr2meta(y=y, v=v, cluster=cl, model="HE", tau2_fixed=0.1)
        self.assertAlmostEqual(che_tfix.omega2, 2.2, places=12)
        self.assertAlmostEqual(float(che_tfix.reml_loglik), exact_ll, places=12)
        self.assertTrue(che_tfix.converged)
        self.assertLess(float(che_tfix.reml_max_projected_score), 1e-11)
        self.assertAlmostEqual(he_tfix.omega2, 2.2, places=12)

        # 2. Free tau^2, fixed omega^2 = 0.1 -> tau^2 = 2.2
        che_wfix = fit_cr2meta(y=y, v=v, cluster=cl, model="CHE", rho=0.0, omega2_fixed=0.1)
        he_wfix = fit_cr2meta(y=y, v=v, cluster=cl, model="HE", omega2_fixed=0.1)
        self.assertAlmostEqual(che_wfix.tau2, 2.2, places=12)
        self.assertAlmostEqual(float(che_wfix.reml_loglik), exact_ll, places=12)
        self.assertAlmostEqual(he_wfix.tau2, 2.2, places=12)

        # 3. Both free -> identifiable sum parameterized as tau^2 = 2.3, omega^2 = 0.0
        che_free = fit_cr2meta(y=y, v=v, cluster=cl, model="CHE", rho=0.0)
        he_free = fit_cr2meta(y=y, v=v, cluster=cl, model="HE")
        self.assertAlmostEqual(che_free.tau2, 2.3, places=12)
        self.assertAlmostEqual(che_free.omega2, 0.0, places=14)
        self.assertAlmostEqual(he_free.tau2, 2.3, places=12)
        self.assertAlmostEqual(he_free.omega2, 0.0, places=14)

        # 4. Both fixed (0.8, 1.5 -> sum 2.3)
        che_both = fit_cr2meta(y=y, v=v, cluster=cl, model="CHE", rho=0.0, tau2_fixed=0.8, omega2_fixed=1.5)
        self.assertAlmostEqual(float(che_both.reml_loglik), exact_ll, places=14)

        proc = _run_r(
            """
y <- c(-2, -1, 0, 1, 2)
v <- rep(0.2, 5)
cl <- paste0("S", 0:4)
c1 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.0, tau2_fixed = 0.1)
h1 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "HE", tau2_fixed = 0.1)
c2 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.0, omega2_fixed = 0.1)
c3 <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.0)
cat(sprintf("%.17g\\n", c(c1$omega2, c1$reml_loglik, h1$omega2, c2$tau2, c3$tau2, c3$omega2)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        np.testing.assert_allclose(
            rv, [che_tfix.omega2, float(che_tfix.reml_loglik), he_tfix.omega2, che_wfix.tau2, che_free.tau2, 0.0], atol=1e-12
        )

    def test_05_conditional_che_tight_polishing_parity_py_and_r(self) -> None:
        rng = np.random.default_rng(20260305)
        sizes = [1, 2, 3, 4, 2, 3, 5, 2, 1, 4]
        cluster = [f"K{j}" for j, m in enumerate(sizes) for _ in range(m)]
        n_tot = len(cluster)
        X = np.column_stack([np.ones(n_tot), rng.normal(0.0, 1.0, size=n_tot)])
        v = rng.uniform(0.05, 0.35, size=n_tot)
        y = rng.normal(0.4, 1.3, size=n_tot)

        f_wfix = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5, omega2_fixed=0.05)
        f_tfix = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5, tau2_fixed=0.20)

        cl_r = ",".join(f'"{c}"' for c in cluster)
        x_r = ",".join(repr(float(val)) for val in X[:, 1])
        v_r = ",".join(repr(float(val)) for val in v)
        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- c({cl_r})
X <- cbind(1, c({x_r}))
v <- c({v_r})
y <- c({y_r})
fw <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CHE", rho = 0.5, omega2_fixed = 0.05)
ft <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CHE", rho = 0.5, tau2_fixed = 0.20)
cat(sprintf("%.17g\\n", c(fw$tau2, ft$omega2)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertLess(abs(rv[0] - f_wfix.tau2), 1e-12)
        self.assertLess(abs(rv[1] - f_tfix.omega2), 1e-12)

    def test_06_ahz_nondiagonal_invertible_basis_change_with_nonzero_null_py_and_r(self) -> None:
        rng = np.random.default_rng(20260306)
        cluster = [f"B{j}" for j in range(12) for _ in range(2)]
        X = np.column_stack([np.ones(24), rng.normal(0.0, 1.0, size=24)])
        y = 0.15 + 0.25 * X[:, 1] + rng.normal(0.0, 0.4, size=24)
        v = rng.uniform(0.04, 0.12, size=24)

        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5)
        C_id = np.eye(2, dtype=float)
        d_0 = np.array([0.1, 0.3], dtype=float)
        T_mat = np.array([[1.0, 1.0], [1.0, 1.00001]], dtype=float)
        C_tr = T_mat @ C_id
        d_tr = T_mat @ d_0

        ahz_id = wald_test_ahz(fit, C=C_id, d=d_0)
        ahz_tr = wald_test_ahz(fit, C=C_tr, d=d_tr)
        self.assertTrue(ahz_id.estimable)
        self.assertTrue(ahz_tr.estimable)
        self.assertLess(abs(ahz_id.F_stat - ahz_tr.F_stat), 5e-10)
        self.assertLess(abs(ahz_id.eta_ahz - ahz_tr.eta_ahz), 5e-10)
        self.assertLess(abs(ahz_id.p_value - ahz_tr.p_value), 5e-10)

        with self.assertRaises(ValueError):
            wald_test_ahz(fit, C=np.array([[1.0, 1.0], [2.0, 2.0]]), d=[0.4, 0.8])

        x_r = ",".join(repr(float(val)) for val in X[:, 1])
        y_r = ",".join(repr(float(val)) for val in y)
        v_r = ",".join(repr(float(val)) for val in v)
        proc = _run_r(
            f"""
cl <- rep(paste0("B", 0:11), each = 2)
X <- cbind(1, c({x_r}))
y <- c({y_r})
v <- c({v_r})
fit <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CHE", rho = 0.5)
T_mat <- matrix(c(1, 1, 1, 1.00001), nrow = 2, byrow = TRUE)
d0 <- c(0.1, 0.3)
a1 <- cr2meta_wald_ahz(fit, diag(2), d_vec = d0)
a2 <- cr2meta_wald_ahz(fit, T_mat, d_vec = as.numeric(T_mat %*% d0))
err_sing <- tryCatch({{ cr2meta_wald_ahz(fit, matrix(c(1, 1, 2, 2), nrow = 2, byrow = TRUE)); FALSE }}, error = function(e) TRUE)
stopifnot(a1$estimable, a2$estimable, err_sing)
cat(sprintf("%.17g\\n", c(a1$F_stat, a2$F_stat, a1$eta_ahz, a2$eta_ahz)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertLess(abs(rv[0] - ahz_id.F_stat), 1e-12)
        self.assertLess(abs(rv[1] - ahz_tr.F_stat), 5e-10)
        self.assertLess(abs(rv[1] - ahz_id.F_stat), 5e-10)
        self.assertLess(abs(rv[2] - ahz_id.eta_ahz), 1e-12)
        self.assertLess(abs(rv[3] - ahz_tr.eta_ahz), 5e-10)

    def test_07_rscript_non_executable_override_falls_back_to_valid_path_and_reports_diagnostic(self) -> None:
        real_r = Path(resolve_rscript())
        old_cr2 = os.environ.get("CR2META_RSCRIPT")
        old_rs = os.environ.get("RSCRIPT")
        old_path = os.environ.get("PATH")
        old_pf = os.environ.get("ProgramFiles")

        with tempfile.TemporaryDirectory() as td:
            non_exec = Path(td) / "Rscript_nonexec"
            non_exec.write_text("not an executable binary\n", encoding="utf-8")
            if os.name != "nt":
                os.chmod(non_exec, 0o600)

            try:
                os.environ["CR2META_RSCRIPT"] = str(non_exec)
                os.environ.pop("RSCRIPT", None)
                os.environ["PATH"] = str(real_r.parent)
                chosen = resolve_rscript()
                self.assertNotEqual(Path(chosen).resolve(), non_exec.resolve())
                self.assertEqual(Path(chosen).resolve(), real_r.resolve())

                # When no valid runtime exists on PATH or system dirs, diagnostic identifies skipped override
                if os.name == "nt":
                    os.environ["PATH"] = str(td)
                    os.environ["ProgramFiles"] = str(Path(td) / "NoProgramFiles")
                    with self.assertRaises(RuntimeError) as ctx:
                        resolve_rscript()
                    self.assertIn("CR2META_RSCRIPT", str(ctx.exception))
            finally:
                if old_cr2 is None:
                    os.environ.pop("CR2META_RSCRIPT", None)
                else:
                    os.environ["CR2META_RSCRIPT"] = old_cr2
                if old_rs is None:
                    os.environ.pop("RSCRIPT", None)
                else:
                    os.environ["RSCRIPT"] = old_rs
                if old_path is not None:
                    os.environ["PATH"] = old_path
                if old_pf is not None:
                    os.environ["ProgramFiles"] = old_pf
                else:
                    os.environ.pop("ProgramFiles", None)

    def test_08_mixed_unit_spd_vector_and_matrix_equivalence_py_and_r(self) -> None:
        cluster = [f"M{j}" for j in range(5) for _ in range(2)]
        y = np.array([1e-6, 0.4, -2e-6, -0.2, 0.5e-6, 0.7, 1.5e-6, 0.1, -1e-6, 0.3], dtype=float)
        v = np.array([1e-13, 1.0] * 5, dtype=float)

        for rho_val in (0.0, 0.5):
            sig_blocks = [build_sampling_cov_block(np.array([1e-13, 1.0]), rho_val) for _ in range(5)]
            fit_v = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=rho_val)
            fit_s = fit_cr2meta(y=y, v=None, cluster=cluster, model="CHE", rho=rho_val, sigma_list=sig_blocks)
            self.assertAlmostEqual(fit_v.tau2, fit_s.tau2, places=13)
            self.assertAlmostEqual(fit_v.omega2, fit_s.omega2, places=13)
            np.testing.assert_allclose(fit_v.beta, fit_s.beta, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(fit_v.se_cr2, fit_s.se_cr2, rtol=1e-13, atol=1e-13)

        # Indefinite and near-singular correlation blocks must still fail cleanly
        with self.assertRaises(ValueError):
            fit_cr2meta(
                y=y[:4],
                v=None,
                cluster=["M0", "M0", "M1", "M1"],
                sigma_list=[np.diag([-1e-13, 1.0]), np.diag([1e-13, 1.0])],
            )
        with self.assertRaises(ValueError):
            bad_corr = np.array([[1.0, 1.0 - 1e-12], [1.0 - 1e-12, 1.0]])
            fit_cr2meta(y=y[:4], v=None, cluster=["M0", "M0", "M1", "M1"], sigma_list=[bad_corr, np.eye(2)])

        y_r = ",".join(repr(float(val)) for val in y)
        proc = _run_r(
            f"""
cl <- rep(paste0("M", 0:4), each = 2)
y <- c({y_r})
v <- rep(c(1e-13, 1.0), 5)
sigs <- replicate(5, cr2meta_sampling_cov_block(c(1e-13, 1.0), 0.5), simplify = FALSE)
fv <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.5)
fs <- cr2meta_fit(y = y, v = NULL, cluster = cl, model = "CHE", rho = 0.5, sigma_list = sigs)
stopifnot(abs(fv$tau2 - fs$tau2) < 1e-13, abs(fv$se_cr2[1] - fs$se_cr2[1]) < 1e-13)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_09_conflicting_v_and_sigma_list_rejected_agreeing_accepted_py_and_r(self) -> None:
        cluster = ["H1", "H1", "H2", "H2", "H3", "H3", "H4", "H4"]
        y = np.array([0.8, 1.1, 0.6, 0.9, 1.0, 0.7, 0.85, 0.95], dtype=float)
        sigs = [np.diag([1.5, 1.5]) for _ in range(4)]

        fit_only_s = fit_cr2meta(y=y, v=None, cluster=cluster, model="HE", sigma_list=sigs)
        fit_agree = fit_cr2meta(y=y, v=np.full(8, 1.5), cluster=cluster, model="HE", sigma_list=sigs)
        np.testing.assert_allclose(fit_only_s.beta, fit_agree.beta, atol=1e-15)
        np.testing.assert_allclose(fit_only_s.Phi_blocks[0], fit_agree.Phi_blocks[0], atol=1e-15)

        for mod in ("HE", "CHE", "CE"):
            with self.assertRaises(ValueError) as ctx:
                fit_cr2meta(y=y, v=np.full(8, 0.05), cluster=cluster, model=mod, sigma_list=sigs)
            self.assertIn("H1", str(ctx.exception))

        proc = _run_r(
            """
cl <- rep(paste0("H", 1:4), each = 2)
y <- c(0.8, 1.1, 0.6, 0.9, 1.0, 0.7, 0.85, 0.95)
sigs <- replicate(4, diag(c(1.5, 1.5)), simplify = FALSE)
f1 <- cr2meta_fit(y = y, v = NULL, cluster = cl, model = "HE", sigma_list = sigs)
f2 <- cr2meta_fit(y = y, v = rep(1.5, 8), cluster = cl, model = "HE", sigma_list = sigs)
err_conf <- tryCatch({
  cr2meta_fit(y = y, v = rep(0.05, 8), cluster = cl, model = "HE", sigma_list = sigs)
  FALSE
}, error = function(e) grepl("H1", conditionMessage(e)))
stopifnot(abs(f1$beta[1] - f2$beta[1]) < 1e-15, err_conf)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_10_csv_leading_zero_study_ids_and_missing_id_policy_py_and_r(self) -> None:
        csv_lines = [
            "trial_code,yi,vi,mod_x",
            "01,0.20,0.05,0.0",
            "01,0.35,0.06,1.0",
            "1,-0.10,0.04,0.0",
            "1,0.05,0.05,1.0",
            "02,0.50,0.07,0.0",
            "02,0.65,0.08,1.0",
            "2,0.15,0.05,0.0",
            "2,0.25,0.04,1.0",
            "3,0.40,0.06,0.0",
            "3,0.55,0.05,1.0",
        ]
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "leading_zeros.csv"
            csv_p.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

            y, v, cl, X, names, _ = load_csv_dataset(
                csv_p, y_col="yi", v_col="vi", cluster_col="trial_code", covariate_cols=["mod_x"]
            )
            fit_py = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="CHE", rho=0.6, coef_names=names)
            self.assertEqual(fit_py.n_clusters, 5)
            self.assertEqual(fit_py.cluster_ids, ["01", "1", "02", "2", "3"])

            proc = _run_r(
                f"""
fit_r <- cr2meta_from_csv("{csv_p.as_posix()}", y_col = "yi", v_col = "vi",
                          cluster_col = "trial_code", covariate_cols = c("mod_x"),
                          model = "CHE", rho = 0.6)
stopifnot(fit_r$n_clusters == 5L, identical(fit_r$cluster_ids, c("01", "1", "02", "2", "3")))
cat(sprintf("%.17g\\n", c(fit_r$beta, fit_r$se_cr2, fit_r$df_satt, fit_r$ci_lower_cr2, fit_r$ci_upper_cr2)), sep = "")
"""
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rv = np.array([float(x) for x in proc.stdout.strip().splitlines()])
            py_vec = np.concatenate(
                [fit_py.beta, fit_py.se_cr2, fit_py.df_satt, fit_py.ci_lower_cr2, fit_py.ci_upper_cr2]
            )
            np.testing.assert_allclose(rv, py_vec, atol=1e-13)

            # Missing / sentinel cluster IDs in CSV must be rejected in both Python and Base R
            for bad_tok in ("", "   ", "NA", "NaN"):
                bad_p = Path(td) / "bad_id.csv"
                bad_lines = list(csv_lines)
                bad_lines[3] = f"{bad_tok},-0.10,0.04,0.0"
                bad_p.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_csv_dataset(bad_p, cluster_col="trial_code", covariate_cols=["mod_x"])
                proc_bad = _run_r(
                    f"""
ok_err <- tryCatch({{
  cr2meta_from_csv("{bad_p.as_posix()}", cluster_col = "trial_code", covariate_cols = c("mod_x"))
  FALSE
}}, error = function(e) TRUE)
stopifnot(ok_err)
cat("OK\\n")
"""
                )
                self.assertEqual(proc_bad.returncode, 0, msg=proc_bad.stderr)

    def test_11_he_ce_che_measurement_unit_rescaling_equivariance_py_and_r(self) -> None:
        rng = np.random.default_rng(20260311)
        cluster = [f"U{j}" for j in range(8) for _ in range(3)]
        X = np.column_stack([np.ones(24), rng.normal(0.0, 1.0, size=24)])
        v = rng.uniform(0.04, 0.22, size=24)
        u_study = np.repeat(rng.normal(0.0, 0.35, size=8), 3)
        w_eff = rng.normal(0.0, 0.28, size=24)
        y = 0.30 + 0.18 * X[:, 1] + u_study + w_eff + rng.normal(0.0, np.sqrt(v))

        for mod in ("HE", "CE", "CHE"):
            f_base = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model=mod, rho=0.5)
            for scale_c in (1e5, 1e-5):
                f_sc = fit_cr2meta(y=y * scale_c, v=v * (scale_c * scale_c), cluster=cluster, X=X, model=mod, rho=0.5)
                self.assertAlmostEqual(f_sc.tau2 / (scale_c * scale_c), f_base.tau2, places=11)
                self.assertAlmostEqual(f_sc.omega2 / (scale_c * scale_c), f_base.omega2, places=11)
                np.testing.assert_allclose(f_sc.beta / scale_c, f_base.beta, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(f_sc.se_cr2 / scale_c, f_base.se_cr2, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(f_sc.df_satt, f_base.df_satt, rtol=1e-11, atol=1e-11)

        # Verify Base R HE unit equivariance at 1e5
        x_r = ",".join(repr(float(val)) for val in X[:, 1])
        y_r = ",".join(repr(float(val)) for val in y)
        v_r = ",".join(repr(float(val)) for val in v)
        proc = _run_r(
            f"""
cl <- rep(paste0("U", 0:7), each = 3)
X <- cbind(1, c({x_r}))
y <- c({y_r})
v <- c({v_r})
f1 <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "HE")
f2 <- cr2meta_fit(y = y * 1e5, v = v * 1e10, cluster = cl, X = X, model = "HE")
cat(sprintf("%.17g\\n", c(f1$tau2, f2$tau2 / 1e10, f1$omega2, f2$omega2 / 1e10, f1$beta[2], f2$beta[2] / 1e5)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertAlmostEqual(rv[0], rv[1], places=12)
        self.assertAlmostEqual(rv[2], rv[3], places=12)
        self.assertAlmostEqual(rv[4], rv[5], places=12)

    def test_12_all_zero_csv_matching_undefined_parity_passes(self) -> None:
        bench_dir = REPO_ROOT / "benchmarks"
        if str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
        from run_use_cases import _verify_r_parity_on_csv

        zero_csv = [
            "study_id,yi,vi,mod_x",
            "S1,0.0,0.05,0.0",
            "S1,0.0,0.06,1.0",
            "S2,0.0,0.04,0.0",
            "S2,0.0,0.05,1.0",
            "S3,0.0,0.07,0.0",
            "S3,0.0,0.08,1.0",
            "S4,0.0,0.05,0.0",
            "S4,0.0,0.04,1.0",
        ]
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "all_zero.csv"
            zp.write_text("\n".join(zero_csv) + "\n", encoding="utf-8")
            max_diff = _verify_r_parity_on_csv(
                rscript_exe=resolve_rscript(),
                csv_path=zp,
                covs=["mod_x"],
                model="CHE",
                rho=0.5,
                C_mat=np.array([[0.0, 1.0]]),
                x_pred=[1.0, 0.0],
            )
            self.assertLess(max_diff, 1e-13)


if __name__ == "__main__":
    unittest.main()
