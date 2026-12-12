"""Unit tests for Tipton (2015) Satterthwaite df, AHZ F-tests, prediction intervals, and rho-sensitivity."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (
    compute_p_matrix_single,
    contrast_test,
    fit_cr2meta,
    prediction_interval,
    rho_sensitivity,
    wald_test_ahz,
)


class TestSatterthwaiteAndAHZ(unittest.TestCase):
    def test_01_fast_p_matrix_matches_explicit_triple_loop_che_and_ce(self) -> None:
        rng = np.random.default_rng(901)
        sizes = [3, 1, 4, 2, 3, 2, 1, 4]
        cluster = [f"C{j}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0, 1, n), rng.integers(0, 2, n).astype(float)])
        v = rng.uniform(0.03, 0.20, size=n)
        y = 0.2 + 0.3 * X[:, 1] - 0.1 * X[:, 2] + rng.normal(0, 0.3, n)
        c_vec = np.array([0.3, -1.2, 0.7], dtype=float)

        for mod in ("CHE", "CE", "HE"):
            fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model=mod, rho=0.6)
            P_fast = compute_p_matrix_single(
                c_vec=c_vec,
                M_bread=fit.M_bread,
                K_phi=fit.K_phi,
                X_blocks=fit.X_blocks,
                W_blocks=fit.W_blocks,
                Phi_half_blocks=fit.Phi_half_blocks,
                A_blocks=fit.A_cr2_blocks,
            )

            # Explicit O(J^3) triple loop G_{jk}
            J = fit.n_clusters
            L_list = [fit.M_bread @ fit.X_blocks[j].T @ fit.W_blocks[j] @ fit.A_cr2_blocks[j] for j in range(J)]
            G_grid = [[None for _ in range(J)] for _ in range(J)]
            for j in range(J):
                for k in range(J):
                    base = -L_list[j] @ fit.X_blocks[j] @ fit.M_bread @ fit.X_blocks[k].T @ fit.W_blocks[k]
                    if j == k:
                        base = base + L_list[j]
                    G_grid[j][k] = (c_vec @ base) @ fit.Phi_half_blocks[k]

            P_slow = np.zeros((J, J), dtype=float)
            for j in range(J):
                for l in range(J):
                    P_slow[j, l] = sum(float(G_grid[j][k] @ G_grid[l][k]) for k in range(J))

            np.testing.assert_allclose(P_fast, P_slow, atol=1e-14)
            # Also trace(P_c) == Var_Phi(c^T beta_hat) == c^T vcov_model c
            self.assertAlmostEqual(float(np.trace(P_fast)), float(c_vec @ fit.vcov_model @ c_vec), places=13)

    def test_02_analytical_df_j_minus_1_balanced_intercept(self) -> None:
        for J in (5, 12, 20):
            cluster = [f"S{j:02d}" for j in range(J) for _ in range(3)]
            y = np.sin(np.arange(3 * J, dtype=float))
            v = np.full(3 * J, 0.05, dtype=float)
            fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.5)
            self.assertAlmostEqual(float(fit.df_satt[0]), float(J - 1), places=12)

    def test_03_analytical_welch_satterthwaite_two_group_df(self) -> None:
        # J0 = 10 clusters in group 0 (variance v0), J1 = 4 clusters in group 1 (variance v1), tau2=omega2=0 fixed
        J0, J1 = 10, 4
        J = J0 + J1
        cluster = [f"S{j:02d}" for j in range(J)]
        grp = np.array([0.0] * J0 + [1.0] * J1)
        X = np.column_stack([np.ones(J), grp])
        v0, v1 = 0.04, 0.12
        v = np.array([v0] * J0 + [v1] * J1)
        y = np.linspace(-0.4, 0.7, J)

        fit = fit_cr2meta(
            y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0
        )
        # Group 0 mean (intercept) df = J0 - 1 = 9
        self.assertAlmostEqual(float(fit.df_satt[0]), float(J0 - 1), places=12)
        # Group 1 mean ([1, 1]) df = J1 - 1 = 3 (< 4 -> warning!)
        c_g1 = contrast_test(fit, c=[1.0, 1.0])
        self.assertAlmostEqual(c_g1.df_satt, float(J1 - 1), places=12)
        self.assertTrue(c_g1.small_df_warning)
        # Group difference (slope [0, 1]) exact analytical Welch-Satterthwaite df under known population variance ratio:
        # Var(mu1_hat) = v1/J1, Var(mu0_hat) = v0/J0 -> df_Welch = (v1/J1 + v0/J0)^2 / ((v1/J1)^2/(J1-1) + (v0/J0)^2/(J0-1))
        a1 = v1 / J1
        a0 = v0 / J0
        expected_welch_df = ((a1 + a0) ** 2) / ((a1**2) / (J1 - 1.0) + (a0**2) / (J0 - 1.0))
        self.assertAlmostEqual(float(fit.df_satt[1]), expected_welch_df, places=12)

    def test_04_small_df_diagnostic_flag_threshold_four(self) -> None:
        # Sparse binary dummy active in 3 of 18 clusters -> df_Satt < 4.0
        cluster = [f"S{j:02d}" for j in range(18) for _ in range(2)]
        d = np.repeat(np.array([1.0] * 3 + [0.0] * 15), 2)
        X = np.column_stack([np.ones(36), d])
        v = np.full(36, 0.06)
        y = 0.2 + 0.4 * d + np.sin(np.arange(36, dtype=float)) * 0.15
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.6)
        self.assertFalse(bool(fit.small_df_flags[0]))
        self.assertTrue(bool(fit.small_df_flags[1]))
        self.assertLess(float(fit.df_satt[1]), 4.0)
        self.assertIn("df<4", fit.summary_table())

    def test_05_ahz_q1_collapses_identically_to_t_squared_and_df_satt(self) -> None:
        rng = np.random.default_rng(905)
        cluster = [f"S{j:02d}" for j in range(11) for _ in range((j % 3) + 1)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
        v = rng.uniform(0.03, 0.14, size=n)
        y = 0.3 - 0.2 * X[:, 1] + 0.15 * X[:, 2] + rng.normal(0, 0.25, n)

        for mod in ("CHE", "CE", "HE"):
            fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model=mod, rho=0.55)
            c_vec = np.array([0.5, -1.1, 0.8], dtype=float)
            rhs_val = 0.12
            ct = contrast_test(fit, c=c_vec, rhs=rhs_val)
            ahz = wald_test_ahz(fit, C=c_vec.reshape(1, -1), d=[rhs_val])

            self.assertAlmostEqual(ahz.F_stat, ct.t_stat**2, places=12)
            self.assertAlmostEqual(ahz.Q_wald, ct.t_stat**2, places=12)
            self.assertAlmostEqual(ahz.eta_ahz, ct.df_satt, places=12)
            self.assertAlmostEqual(ahz.wishart_df, ct.df_satt, places=12)
            self.assertAlmostEqual(ahz.p_value, ct.p_value, places=12)

    def test_06_ahz_basis_transformation_invariance_q2_and_q3(self) -> None:
        rng = np.random.default_rng(906)
        cluster = [f"S{j:02d}" for j in range(16) for _ in range((j % 4) + 1)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0, 1, (n, 3))])
        v = rng.uniform(0.03, 0.16, size=n)
        y = X @ np.array([0.4, 0.2, -0.1, 0.25]) + rng.normal(0, 0.3, n)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.6)

        # q = 2 test
        C2 = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
        d2 = np.array([0.05, -0.10])
        T2 = np.array([[2.3, -0.9], [0.7, 1.8]])
        a2_orig = wald_test_ahz(fit, C=C2, d=d2)
        a2_trans = wald_test_ahz(fit, C=T2 @ C2, d=T2 @ d2)
        self.assertAlmostEqual(a2_orig.Q_wald, a2_trans.Q_wald, places=11)
        self.assertAlmostEqual(a2_orig.F_stat, a2_trans.F_stat, places=11)
        self.assertAlmostEqual(a2_orig.eta_ahz, a2_trans.eta_ahz, places=11)
        self.assertAlmostEqual(a2_orig.p_value, a2_trans.p_value, places=11)

        # q = 3 test
        C3 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        d3 = np.array([0.0, 0.0, 0.05])
        T3 = np.array([[1.5, -0.4, 0.8], [0.2, 2.1, -0.6], [-0.7, 0.3, 1.4]])
        a3_orig = wald_test_ahz(fit, C=C3, d=d3)
        a3_trans = wald_test_ahz(fit, C=T3 @ C3, d=T3 @ d3)
        self.assertAlmostEqual(a3_orig.Q_wald, a3_trans.Q_wald, places=11)
        self.assertAlmostEqual(a3_orig.F_stat, a3_trans.F_stat, places=11)
        self.assertAlmostEqual(a3_orig.eta_ahz, a3_trans.eta_ahz, places=11)
        self.assertAlmostEqual(a3_orig.p_value, a3_trans.p_value, places=11)

    def test_07_ahz_f_scaling_is_conservative_relative_to_q_over_q(self) -> None:
        rng = np.random.default_rng(907)
        cluster = [f"S{j:02d}" for j in range(12) for _ in range(2)]
        X = np.column_stack([np.ones(24), rng.normal(0, 1, (24, 3))])
        v = np.full(24, 0.05)
        y = rng.normal(0.0, 0.35, size=24)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5)
        C = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        ahz = wald_test_ahz(fit, C=C)
        # For q >= 2, (nu - q + 1) / nu < 1, so F_AHZ < Q / q
        self.assertLess(ahz.F_stat, ahz.Q_wald / 3.0)
        self.assertGreater(ahz.eta_ahz, 0.0)

    def test_08_prediction_interval_zero_heterogeneity_equals_mean_ci(self) -> None:
        cluster = [f"S{j:02d}" for j in range(10) for _ in range(2)]
        cluster_shift = np.repeat(np.linspace(-0.02, 0.02, 10), 2)
        y = np.full(20, 0.35) + np.tile([0.01, -0.01], 10) + cluster_shift
        v = np.full(20, 0.40)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.5)
        self.assertEqual(fit.tau2, 0.0)
        self.assertEqual(fit.omega2, 0.0)
        pi = prediction_interval(fit, level=0.95)
        self.assertTrue(pi.estimable)
        self.assertAlmostEqual(pi.pi_lower, pi.ci_mean_lower, places=14)
        self.assertAlmostEqual(pi.pi_upper, pi.ci_mean_upper, places=14)
        self.assertAlmostEqual(pi.pi_lower, float(fit.ci_lower_cr2[0]), places=14)
        self.assertAlmostEqual(pi.pi_upper, float(fit.ci_upper_cr2[0]), places=14)

    def test_09_prediction_interval_widens_with_tau2_plus_omega2(self) -> None:
        rng = np.random.default_rng(909)
        cluster = [f"S{j:02d}" for j in range(14) for _ in range(3)]
        y = rng.normal(0.3, 0.5, size=42)
        v = np.full(42, 0.04)
        fit_low = fit_cr2meta(
            y=y, v=v, cluster=cluster, model="CHE", rho=0.5, tau2_fixed=0.02, omega2_fixed=0.01
        )
        fit_high = fit_cr2meta(
            y=y, v=v, cluster=cluster, model="CHE", rho=0.5, tau2_fixed=0.15, omega2_fixed=0.08
        )
        pi_low = prediction_interval(fit_low)
        pi_high = prediction_interval(fit_high)
        self.assertGreater(pi_high.pi_upper - pi_high.pi_lower, pi_low.pi_upper - pi_low.pi_lower)
        self.assertGreater(pi_high.pi_upper - pi_high.pi_lower, pi_high.ci_mean_upper - pi_high.ci_mean_lower)

    def test_10_prediction_interval_custom_covariate_vector(self) -> None:
        rng = np.random.default_rng(910)
        cluster = [f"S{j:02d}" for j in range(15) for _ in range(2)]
        x = rng.normal(0.0, 1.0, size=30)
        v = np.full(30, 0.05)
        y = 0.25 + 0.40 * x + rng.normal(0.0, 0.35, size=30)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=x, add_intercept=True, model="CHE", rho=0.6)
        x_star = [1.0, 1.5]
        pi = prediction_interval(fit, x_new=x_star, level=0.90)
        ct = contrast_test(fit, c=x_star, ci_level=0.90)
        self.assertAlmostEqual(pi.predicted_mean, ct.estimate, places=14)
        self.assertAlmostEqual(pi.df_satt, ct.df_satt, places=14)
        self.assertAlmostEqual(pi.ci_mean_lower, ct.ci_lower, places=14)
        self.assertAlmostEqual(pi.ci_mean_upper, ct.ci_upper, places=14)

    def test_11_rho_sensitivity_default_six_point_grid(self) -> None:
        rng = np.random.default_rng(911)
        cluster = [f"S{j:02d}" for j in range(12) for _ in range(3)]
        v = rng.uniform(0.03, 0.12, size=36)
        y = rng.normal(0.4, 0.35, size=36)
        prof = rho_sensitivity(y=y, v=v, cluster=cluster, model="CHE")
        self.assertEqual([r["rho"] for r in prof], [0.0, 0.2, 0.4, 0.6, 0.8, 0.95])
        for rec in prof:
            self.assertIn("intercept", rec["coefficients"])
            self.assertGreaterEqual(rec["tau2"], 0.0)
            self.assertGreaterEqual(rec["omega2"], 0.0)
            self.assertLess(rec["pi_lower"], rec["pi_upper"])

    def test_12_contrast_matches_marginal_coefficients(self) -> None:
        rng = np.random.default_rng(912)
        cluster = [f"S{j:02d}" for j in range(10) for _ in range(3)]
        X = np.column_stack([np.ones(30), rng.normal(0, 1, (30, 2))])
        v = rng.uniform(0.04, 0.14, size=30)
        y = X @ np.array([0.3, -0.2, 0.15]) + rng.normal(0, 0.25, 30)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5)
        for k in range(3):
            e_k = [1.0 if idx == k else 0.0 for idx in range(3)]
            ct = contrast_test(fit, c=e_k)
            self.assertAlmostEqual(ct.estimate, float(fit.beta[k]), places=14)
            self.assertAlmostEqual(ct.se_cr2, float(fit.se_cr2[k]), places=14)
            self.assertAlmostEqual(ct.df_satt, float(fit.df_satt[k]), places=14)
            self.assertAlmostEqual(ct.p_value, float(fit.p_cr2[k]), places=14)
            self.assertAlmostEqual(ct.ci_lower, float(fit.ci_lower_cr2[k]), places=14)
            self.assertAlmostEqual(ct.ci_upper, float(fit.ci_upper_cr2[k]), places=14)


if __name__ == "__main__":
    unittest.main()
