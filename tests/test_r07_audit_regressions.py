"""Regression and cross-language parity tests for R06 audit findings (ISS-07, ISS-44, ISS-45, ISS-49, ISS-51, ISS-53)."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
R_SCRIPT_FILE = REPO_ROOT / "r" / "cr2meta.R"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (  # noqa: E402
    contrast_test,
    fit_cr2meta,
    prediction_interval,
    resolve_rscript,
    wald_test_ahz,
)
import cr2meta.inference as cr2_inf  # noqa: E402


def _run_r(code: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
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
            env=env,
        )
    finally:
        script_path.unlink(missing_ok=True)


class TestR07AuditRegressions(unittest.TestCase):
    def test_01_iss44_extended_heterogeneous_variance_multimodal_reml_py_and_r(self) -> None:
        """ISS-44: 5-study multimodal witness + 20 extreme-variance (v=2^38) singletons finds global optimum & converges."""
        y_ext = np.array([1.75, -4.375, 1.25, -75.375, 5.0] + [0.0] * 20, dtype=np.float64)
        v_ext = np.array([1.0 / 1024.0, 64.0, 0.5, 1024.0, 2.0] + [float(2**38)] * 20, dtype=np.float64)
        cl_ext = [f"S{j:02d}" for j in range(25)]

        fit = fit_cr2meta(y_ext, v_ext, cl_ext, model="CHE", rho=0.0, omega2_fixed=0.0)
        fit_zero = fit_cr2meta(y_ext, v_ext, cl_ext, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        assert fit.reml_loglik is not None and fit_zero.reml_loglik is not None
        assert fit.reml_max_projected_score is not None

        self.assertTrue(fit.converged)
        self.assertLessEqual(fit.reml_max_projected_score, 1e-10)
        self.assertAlmostEqual(fit.tau2, 1.479498668700702, places=10)
        self.assertGreater(fit.reml_loglik - fit_zero.reml_loglik, 0.025)

        proc = _run_r(
            """
y <- c(1.75, -4.375, 1.25, -75.375, 5.0, rep(0.0, 20L))
v <- c(1/1024, 64, 0.5, 1024, 2, rep(2^38, 20L))
cl <- sprintf("S%02d", 0:24)
f <- cr2meta_fit(y = y, v = v, cluster = cl, model = "CHE", rho = 0.0, omega2_fixed = 0.0)
stopifnot(isTRUE(f$converged), f$reml_max_projected_score <= 1e-10)
cat(sprintf("%.17g\\n", c(f$tau2, f$reml_loglik, f$beta[1], f$se_cr2[1], f$df_satt[1], f$ci_lower_cr2[1], f$ci_upper_cr2[1])), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_vals = [float(x) for x in proc.stdout.strip().splitlines()]
        py_vals = [
            fit.tau2,
            float(fit.reml_loglik),
            float(fit.beta[0]),
            float(fit.se_cr2[0]),
            float(fit.df_satt[0]),
            float(fit.ci_lower_cr2[0]),
            float(fit.ci_upper_cr2[0]),
        ]
        for pv, rv in zip(py_vals, r_vals):
            self.assertLess(abs(pv - rv), 1e-11)

    def test_02_iss45_near_saturated_residual_eigenvalue_identification_py_and_r(self) -> None:
        """ISS-45A: Near-saturated study columns (1+delta, 1-delta, 1) with delta=2^-18 retain tau^2 identifiability."""
        delta = 2.0 ** -18
        n_cl = 5
        blocks_x = []
        for j in range(n_cl):
            blk = np.zeros((3, n_cl), dtype=np.float64)
            blk[:, j] = [1.0 + delta, 1.0 - delta, 1.0]
            blocks_x.append(blk)
        X = np.vstack(blocks_x)
        y = np.tile(np.array([2.0, -2.0, 0.0], dtype=np.float64), n_cl)
        v = np.ones(3 * n_cl, dtype=np.float64)
        cl = np.repeat(np.arange(n_cl), 3)

        fit = fit_cr2meta(y, v, cl, X=X, model="CHE", rho=0.0, omega2_fixed=0.0)
        fit_z = fit_cr2meta(y, v, cl, X=X, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        assert fit.reml_loglik is not None and fit_z.reml_loglik is not None

        self.assertTrue(fit.tau2_identifiable)
        self.assertTrue(fit.converged)
        expected_tau2 = 3.5 / (delta * delta) - (1.0 / 3.0)
        self.assertLess(abs(fit.tau2 - expected_tau2) / expected_tau2, 1e-9)
        self.assertAlmostEqual(fit.reml_loglik - fit_z.reml_loglik, 12.30139614563, places=9)

        proc = _run_r(
            """
delta <- 2^(-18)
X <- matrix(0.0, nrow = 15L, ncol = 5L)
for (j in 1:5) {
  X[(3L * (j - 1L) + 1L):(3L * j), j] <- c(1.0 + delta, 1.0 - delta, 1.0)
}
y <- rep(c(2.0, -2.0, 0.0), 5L)
v <- rep(1.0, 15L)
cl <- rep(0:4, each = 3L)
f <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CHE", rho = 0.0, omega2_fixed = 0.0)
stopifnot(isTRUE(f$tau2_identifiable), isTRUE(f$converged))
cat(sprintf("%.17g\\n", c(f$tau2, f$reml_loglik)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_tau2, r_ll = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertLess(abs(fit.tau2 - r_tau2) / fit.tau2, 1e-12)
        self.assertLess(abs(float(fit.reml_loglik) - r_ll), 1e-11)

    def test_03_iss45_collinear_residual_design_basis_invariance_py_and_r(self) -> None:
        """ISS-45B: Exact residual collinearity P_perp G^(1) P_perp = 2 P_perp is invariant under invertible reparameterization."""
        # 4 paired clusters (m_j = 2, N = 8, p = 5): intercept + 4 within-pair contrasts => d_perp = 3, P_perp G^(1) P_perp = 2 P_perp
        X0 = np.zeros((8, 5), dtype=np.float64)
        X0[:, 0] = 1.0
        for j in range(4):
            X0[2 * j, j + 1] = 1.0
            X0[2 * j + 1, j + 1] = -1.0
        T_mat = np.array(
            [
                [3.0, -2.0, 1.0, 4.0, -1.0],
                [1.0, 5.0, -2.0, 0.0, 3.0],
                [-2.0, 1.0, 4.0, -1.0, 2.0],
                [0.0, -1.0, 2.0, 5.0, 1.0],
                [2.0, 3.0, -1.0, 1.0, 4.0],
            ],
            dtype=np.float64,
        )
        self.assertGreater(abs(np.linalg.det(T_mat)), 100.0)
        X_tr = X0 @ T_mat

        y = np.array([1.2, 0.4, -0.7, -1.1, 2.3, 1.9, -0.2, 0.6], dtype=np.float64)
        v = np.array([0.08, 0.12, 0.10, 0.09, 0.11, 0.07, 0.13, 0.10], dtype=np.float64)
        cl = ["C1", "C1", "C2", "C2", "C3", "C3", "C4", "C4"]

        f0 = fit_cr2meta(y, v, cl, X=X0, model="CHE", rho=0.0)
        f1 = fit_cr2meta(y, v, cl, X=X_tr, model="CHE", rho=0.0)
        for f_cur in (f0, f1):
            self.assertFalse(f_cur.tau2_identifiable)
            self.assertFalse(f_cur.omega2_identifiable)
            self.assertFalse(f_cur.total_heterogeneity_identifiable)
            pi_cur = prediction_interval(f_cur)
            self.assertFalse(pi_cur.estimable)
            self.assertEqual(pi_cur.non_estimable_reason, "unidentifiable_heterogeneity_component")

        self.assertLess(abs(f0.tau2 - f1.tau2), 1e-12)
        self.assertEqual(f0.omega2, 0.0)
        self.assertEqual(f1.omega2, 0.0)
        assert f0.reml_loglik is not None and f1.reml_loglik is not None
        expected_ll_shift = math.log(abs(float(np.linalg.det(T_mat))))
        self.assertLess(abs((f0.reml_loglik - f1.reml_loglik) - expected_ll_shift), 1e-11)

        t_flat = ",".join(repr(float(val)) for val in T_mat.T.reshape(-1))
        proc = _run_r(
            f"""
X0 <- matrix(0.0, nrow = 8L, ncol = 5L)
X0[, 1L] <- 1.0
for (j in 1:4) {{
  X0[2L * j - 1L, j + 1L] <- 1.0
  X0[2L * j, j + 1L] <- -1.0
}}
T_mat <- matrix(c({t_flat}), nrow = 5L, ncol = 5L)
X_tr <- X0 %*% T_mat
y <- c(1.2, 0.4, -0.7, -1.1, 2.3, 1.9, -0.2, 0.6)
v <- c(0.08, 0.12, 0.10, 0.09, 0.11, 0.07, 0.13, 0.10)
cl <- rep(c("C1", "C2", "C3", "C4"), each = 2L)
f0 <- cr2meta_fit(y = y, v = v, cluster = cl, X = X0, model = "CHE", rho = 0.0)
f1 <- cr2meta_fit(y = y, v = v, cluster = cl, X = X_tr, model = "CHE", rho = 0.0)
pi1 <- cr2meta_predict(f1)
stopifnot(!f0$tau2_identifiable, !f0$omega2_identifiable, !f0$total_heterogeneity_identifiable)
stopifnot(!f1$tau2_identifiable, !f1$omega2_identifiable, !f1$total_heterogeneity_identifiable)
stopifnot(!pi1$estimable, pi1$non_estimable_reason == "unidentifiable_heterogeneity_component")
cat(sprintf("%.17g\\n", c(f1$tau2, f1$omega2, f1$reml_loglik)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_t2, r_w2, r_ll = [float(x) for x in proc.stdout.strip().splitlines()]
        self.assertLess(abs(f1.tau2 - r_t2), 1e-11)
        self.assertEqual(r_w2, 0.0)
        self.assertLess(abs(float(f1.reml_loglik) - r_ll), 1e-11)

    def test_04_iss49_high_contrast_woodbury_likelihood_and_cr2_k8_to_k54_py_and_r(self) -> None:
        """ISS-49: Small within-study variances v=2^-k (k=8..54) with tau^2=1 evaluate without collapse and <1e-11 parity."""
        getcontext().prec = 80
        e_base = np.array([0.4, -0.3, -0.1, -0.5, 0.2, 0.3, 0.1, 0.2, -0.3, -0.2, 0.5, -0.3, 0.3, -0.1, -0.2])
        cl = np.repeat(np.arange(1, 6), 3)
        k_grid = (8, 16, 32, 48, 52, 54)

        proc = _run_r(
            """
e_base <- c(0.4, -0.3, -0.1, -0.5, 0.2, 0.3, 0.1, 0.2, -0.3, -0.2, 0.5, -0.3, 0.3, -0.1, -0.2)
cl <- rep(1:5, each = 3L)
for (k in c(8L, 16L, 32L, 48L, 52L, 54L)) {
  vk <- 2.0^(-k)
  yk <- as.numeric(cl) + sqrt(vk) * e_base
  f <- cr2meta_fit(y = yk, v = rep(vk, 15L), cluster = cl, model = "CHE", rho = 0.0, tau2_fixed = 1.0, omega2_fixed = 0.0)
  cat(sprintf("%d %.17g %.17g %.17g %.17g %.17g\\n", k, f$reml_loglik, f$beta[1], f$se_cr2[1], f$df_satt[1], f$cr2_identity_diagnostics$max_error))
}
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_by_k: dict[int, tuple[float, float, float, float, float]] = {}
        for line in proc.stdout.strip().splitlines():
            parts = line.split()
            r_by_k[int(parts[0])] = (
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
            )

        for k in k_grid:
            vk = 2.0 ** (-k)
            yk = cl.astype(np.float64) + math.sqrt(vk) * e_base
            fit = fit_cr2meta(yk, np.full(15, vk), cl, model="CHE", rho=0.0, tau2_fixed=1.0, omega2_fixed=0.0)
            assert fit.reml_loglik is not None

            vk_d = Decimal(2) ** (-k)
            yk_d = [Decimal.from_float(float(val)) for val in yk]
            ym_d = [sum(yk_d[3 * j : 3 * j + 3]) / Decimal(3) for j in range(5)]
            wss = sum(sum((yk_d[3 * j + i] - ym_d[j]) ** 2 for i in range(3)) for j in range(5))
            gm = sum(ym_d) / Decimal(5)
            bss = Decimal(3) * sum((ym - gm) ** 2 for ym in ym_d)
            ll_exact = -0.5 * (
                14.0 * math.log(2.0 * math.pi)
                + 5.0 * (2.0 * math.log(vk) + math.log(vk + 3.0))
                + math.log(15.0 / (vk + 3.0))
                + float(wss / vk_d)
                + float(bss / (vk_d + Decimal(3)))
            )

            diag = fit.cr2_identity_diagnostics()
            self.assertTrue(diag["abs_tolerance_1e12_met"])
            self.assertLess(abs(float(fit.reml_loglik) - ll_exact), 1e-11)

            r_ll, r_b, r_se, r_df, r_id = r_by_k[k]
            self.assertLessEqual(r_id, 1e-12)
            self.assertLess(abs(float(fit.reml_loglik) - r_ll), 1e-11)
            self.assertLess(abs(float(fit.beta[0]) - r_b), 1e-11)
            self.assertLess(abs(float(fit.se_cr2[0]) - r_se), 1e-11)
            self.assertLess(abs(float(fit.df_satt[0]) - r_df), 1e-11)

    def test_05_iss53_version_independent_student_t_quantile_and_f_tail_precision(self) -> None:
        """ISS-53: Halley-polished incomplete-beta quantiles eliminate SciPy 1.8.0 cephes stdtrit drift (<1e-13 vs R)."""
        df_grid = [1.15, 1.8321604110570042, 2.37, 3.99, 7.45, 28.6]
        df_r = ",".join(repr(d) for d in df_grid)
        proc = _run_r(
            f"""
dfs <- c({df_r})
for (d in dfs) {{
  cat(sprintf("%.17g %.17g %.17g\\n", stats::qt(0.975, df = d), 2.0 * stats::pt(2.35, df = d, lower.tail = FALSE), stats::pf(3.15, df1 = 2.0, df2 = d, lower.tail = FALSE)))
}}
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_rows = [[float(v) for v in ln.split()] for ln in proc.stdout.strip().splitlines()]

        orig_ppf = cr2_inf.stats.t.ppf
        try:
            # Simulate SciPy 1.8.0 cephes ~5e-10 perturbation on initial guess
            cr2_inf.stats.t.ppf = lambda q, df: float(orig_ppf(q, df=df)) * (1.0 + 1e-9)
            for df_v, (r_qt, r_pt, r_pf) in zip(df_grid, r_rows):
                py_qt = cr2_inf._student_t_ppf(0.975, df_v)
                py_pt = cr2_inf._student_t_two_sided_pval(2.35, df_v)
                py_pf = cr2_inf._fisher_f_sf(3.15, 2.0, df_v)
                self.assertLess(abs(py_qt - r_qt), 1e-13)
                self.assertLess(abs(py_pt - r_pt), 1e-14)
                self.assertLess(abs(py_pf - r_pf), 1e-14)

            # Verify full contrast & prediction-interval parity on high-leverage small-df fixture under perturbed t.ppf
            cl = [f"S{j}" for j in range(10) for _ in range(2)]
            x_lev = np.array([10.0, 10.0, 1.0, 1.0] + [0.0] * 16, dtype=np.float64)
            X = np.column_stack([np.ones(20), x_lev])
            y = np.linspace(-0.5, 0.9, 20)
            v = np.linspace(0.04, 0.12, 20)
            fit = fit_cr2meta(y, v, cl, X=X, model="CHE", rho=0.6)
            ct_res = contrast_test(fit, [0.0, 1.0])
            pi_res = cr2_inf.prediction_interval(fit, x_new=[1.0, 1.0])
            w_res = wald_test_ahz(fit, np.eye(2))
            self.assertTrue(ct_res.estimable)
            self.assertLess(ct_res.df_satt, 2.5)
            self.assertTrue(w_res.estimable)

            proc_fx = _run_r(
                """
cl <- rep(paste0("S", 0:9), each = 2L)
x_lev <- c(10.0, 10.0, 1.0, 1.0, rep(0.0, 16L))
X <- cbind(1.0, x_lev)
y <- seq(-0.5, 0.9, length.out = 20L)
v <- seq(0.04, 0.12, length.out = 20L)
f <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CHE", rho = 0.6)
ct <- cr2meta_contrast(f, c(0.0, 1.0))
pi <- cr2meta_predict(f, x_new = c(1.0, 1.0))
w <- cr2meta_wald_ahz(f, diag(2L))
cat(sprintf("%.17g\\n", c(ct$ci_lower, ct$ci_upper, ct$p_value, pi$pi_lower, pi$pi_upper, w$p_value)), sep = "")
"""
            )
            self.assertEqual(proc_fx.returncode, 0, msg=proc_fx.stderr)
            r_fx = [float(val) for val in proc_fx.stdout.strip().splitlines()]
            self.assertLess(abs(ct_res.ci_lower - r_fx[0]), 1e-12)
            self.assertLess(abs(ct_res.ci_upper - r_fx[1]), 1e-12)
            self.assertLess(abs(ct_res.p_value - r_fx[2]), 1e-13)
            self.assertLess(abs(pi_res.pi_lower - r_fx[3]), 1e-12)
            self.assertLess(abs(pi_res.pi_upper - r_fx[4]), 1e-12)
            self.assertLess(abs(w_res.p_value - r_fx[5]), 1e-13)
        finally:
            cr2_inf.stats.t.ppf = orig_ppf

    def test_06_iss07_cr2meta_rscript_override_without_path(self) -> None:
        """ISS-07: CR2META_RSCRIPT works when Rscript is absent from PATH across R-calling helpers."""
        real_r = Path(resolve_rscript()).resolve()
        old_cr2 = os.environ.get("CR2META_RSCRIPT")
        old_rs = os.environ.get("RSCRIPT")
        old_path = os.environ.get("PATH", "")

        path_parts = [
            p
            for p in old_path.split(os.pathsep)
            if p and not (Path(p) / ("Rscript.exe" if os.name == "nt" else "Rscript")).exists()
        ]
        stripped_path = os.pathsep.join(path_parts)

        with tempfile.TemporaryDirectory() as td:
            if os.name == "nt":
                wrapper = Path(td) / "custom_rscript.cmd"
                wrapper.write_text(f'@echo off\r\n"{real_r}" %*\r\n', encoding="utf-8")
            else:
                wrapper = Path(td) / "custom_rscript"
                wrapper.write_text(f'#!/bin/sh\nexec "{real_r}" "$@"\n', encoding="utf-8")
                wrapper.chmod(0o755)

            try:
                os.environ["PATH"] = stripped_path
                os.environ.pop("RSCRIPT", None)
                os.environ["CR2META_RSCRIPT"] = str(wrapper)
                self.assertIsNone(shutil.which("Rscript"))
                self.assertEqual(Path(resolve_rscript()).resolve(), wrapper.resolve())

                proc = _run_r('cat("CR2META_OVERRIDE_OK\\n")')
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn("CR2META_OVERRIDE_OK", proc.stdout)
            finally:
                os.environ["PATH"] = old_path
                if old_cr2 is None:
                    os.environ.pop("CR2META_RSCRIPT", None)
                else:
                    os.environ["CR2META_RSCRIPT"] = old_cr2
                if old_rs is None:
                    os.environ.pop("RSCRIPT", None)
                else:
                    os.environ["RSCRIPT"] = old_rs


if __name__ == "__main__":
    unittest.main()
