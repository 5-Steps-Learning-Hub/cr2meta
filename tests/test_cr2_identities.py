"""Unit tests verifying exact Pustejovsky-Tipton CR2 matrix identities and unbiasedness."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import fit_cr2meta


class TestCR2Identities(unittest.TestCase):
    def _synthetic_meta_data(self, seed: int = 777):
        rng = np.random.default_rng(seed)
        sizes = [3, 1, 4, 2, 5, 1, 3, 2, 4, 2, 3, 1]
        cluster = [f"S{j:02d}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        x1 = np.repeat((np.arange(len(sizes)) % 3 == 0).astype(float), sizes)
        x2 = rng.normal(0.0, 1.0, size=n)
        X = np.column_stack([np.ones(n), x1, x2])
        v = rng.uniform(0.025, 0.19, size=n)
        y = 0.35 + 0.22 * x1 - 0.14 * x2 + rng.normal(0.0, 0.32, size=n)
        return y, v, cluster, X, sizes

    def test_01_aba_equals_phi_under_che_inverse_variance_weights(self) -> None:
        y, v, cluster, X, _ = self._synthetic_meta_data(11)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.65)
        self.assertLess(fit.cr2_identity_max_error(), 1e-13)
        for A_j, B_j, Phi_j in zip(fit.A_cr2_blocks, fit.B_blocks, fit.Phi_blocks):
            np.testing.assert_allclose(A_j, A_j.T, atol=1e-14)
            np.testing.assert_allclose(A_j @ B_j @ A_j.T, Phi_j, atol=1e-13)

    def test_02_aba_equals_phi_under_he_weights(self) -> None:
        y, v, cluster, X, _ = self._synthetic_meta_data(22)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="HE")
        self.assertLess(fit.cr2_identity_max_error(), 1e-13)
        for A_j, B_j, Phi_j in zip(fit.A_cr2_blocks, fit.B_blocks, fit.Phi_blocks):
            np.testing.assert_allclose(A_j @ B_j @ A_j.T, Phi_j, atol=1e-13)

    def test_03_aba_equals_phi_under_ce_non_inverse_variance_weights(self) -> None:
        y, v, cluster, X, _ = self._synthetic_meta_data(33)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CE", rho=0.75)
        # Verify explicitly that W_j != Phi_j^{-1} on multi-effect clusters while A_j B_j A_j^T == Phi_j!
        found_non_inv = False
        for W_j, Phi_j, A_j, B_j in zip(fit.W_blocks, fit.Phi_blocks, fit.A_cr2_blocks, fit.B_blocks):
            if Phi_j.shape[0] > 1:
                diff_w = np.max(np.abs(W_j @ Phi_j - np.eye(Phi_j.shape[0])))
                if diff_w > 1e-2:
                    found_non_inv = True
            np.testing.assert_allclose(A_j @ B_j @ A_j.T, Phi_j, atol=1e-13)
        self.assertTrue(found_non_inv)
        self.assertLess(fit.cr2_identity_max_error(), 1e-13)

    def test_04_aba_equals_phi_under_arbitrary_custom_spd_weights(self) -> None:
        rng = np.random.default_rng(44)
        y, v, cluster, X, sizes = self._synthetic_meta_data(44)
        custom_W = []
        for m_j in sizes:
            G = rng.normal(0.0, 1.0, size=(m_j, m_j))
            W_j = G @ G.T + 0.5 * np.eye(m_j)
            custom_W.append(W_j)

        fit = fit_cr2meta(
            y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5, weights_list=custom_W
        )
        self.assertLess(fit.cr2_identity_max_error(), 1e-13)
        for A_j, B_j, Phi_j in zip(fit.A_cr2_blocks, fit.B_blocks, fit.Phi_blocks):
            np.testing.assert_allclose(A_j @ B_j @ A_j.T, Phi_j, atol=1e-13)

    def test_05_exact_analytical_unbiasedness_of_vcov_cr2_under_arbitrary_weights(self) -> None:
        # Analytically: E_Phi[V^{CR2}] = M (sum_j X_j^T W_j A_j E_Phi[e_j e_j^T] A_j^T W_j X_j) M
        # First check B_j == exact E_Phi[e_j e_j^T] computed via full N x N projection matrix (I - H) Phi (I - H)^T!
        rng = np.random.default_rng(55)
        y, v, cluster, X, sizes = self._synthetic_meta_data(55)
        custom_W = [np.diag(rng.uniform(0.5, 2.5, size=m_j)) for m_j in sizes]
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.6, weights_list=custom_W)

        n_obs = X.shape[0]
        Phi_full = np.zeros((n_obs, n_obs), dtype=float)
        W_full = np.zeros((n_obs, n_obs), dtype=float)
        offset = 0
        slices = []
        for m_j, Phi_j, W_j in zip(sizes, fit.Phi_blocks, fit.W_blocks):
            sl = slice(offset, offset + m_j)
            slices.append(sl)
            Phi_full[sl, sl] = Phi_j
            W_full[sl, sl] = W_j
            offset += m_j

        M_full = np.linalg.inv(X.T @ W_full @ X)
        I_minus_H = np.eye(n_obs) - X @ M_full @ X.T @ W_full
        cov_e_exact = I_minus_H @ Phi_full @ I_minus_H.T
        true_var_beta = M_full @ X.T @ W_full @ Phi_full @ W_full @ X @ M_full

        expected_meat_cr2 = np.zeros((X.shape[1], X.shape[1]), dtype=float)
        for sl, B_j, A_j, W_j, X_j in zip(
            slices, fit.B_blocks, fit.A_cr2_blocks, fit.W_blocks, fit.X_blocks
        ):
            np.testing.assert_allclose(B_j, cov_e_exact[sl, sl], atol=1e-13)
            expected_meat_cr2 += X_j.T @ W_j @ A_j @ cov_e_exact[sl, sl] @ A_j.T @ W_j @ X_j

        expected_vcov_cr2 = fit.M_bread @ expected_meat_cr2 @ fit.M_bread
        np.testing.assert_allclose(expected_vcov_cr2, true_var_beta, atol=1e-13)
        np.testing.assert_allclose(fit.vcov_model, true_var_beta, atol=1e-13)

    def test_06_downward_bias_of_cr0_vs_unbiased_cr2_in_expectation(self) -> None:
        y, v, cluster, X, sizes = self._synthetic_meta_data(66)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CE", rho=0.6)
        expected_meat_cr0 = np.zeros((X.shape[1], X.shape[1]), dtype=float)
        for B_j, W_j, X_j in zip(fit.B_blocks, fit.W_blocks, fit.X_blocks):
            expected_meat_cr0 += X_j.T @ W_j @ B_j @ W_j @ X_j
        expected_vcov_cr0 = fit.M_bread @ expected_meat_cr0 @ fit.M_bread
        # E[diag(V^CR0)] is strictly smaller than true Var_Phi(beta_hat) = diag(vcov_model)
        self.assertTrue(np.all(np.diag(expected_vcov_cr0) < np.diag(fit.vcov_model)))

    def test_07_balanced_homoskedastic_intercept_cr2_equals_cr1(self) -> None:
        # For J singleton clusters with identical sampling variances and intercept-only X, CR2 == CR1 identically
        J = 9
        cluster = [f"C{j}" for j in range(J)]
        y = np.array([0.1, -0.2, 0.4, 0.3, 0.0, 0.5, -0.1, 0.2, 0.35], dtype=float)
        v = np.full(J, 0.08, dtype=float)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.0)
        np.testing.assert_allclose(fit.vcov_cr2, fit.vcov_cr1, atol=1e-14)
        sample_se = np.std(y, ddof=1) / np.sqrt(J)
        self.assertAlmostEqual(float(fit.se_cr2[0]), float(sample_se), places=14)

    def test_08_cr1_cr1p_cr1s_exact_scaling_factors(self) -> None:
        y, v, cluster, X, _ = self._synthetic_meta_data(88)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5)
        J = fit.n_clusters
        N = fit.n_obs
        p = fit.n_params
        np.testing.assert_allclose(fit.vcov_cr1, (J / (J - 1.0)) * fit.vcov_cr0, atol=1e-15)
        np.testing.assert_allclose(fit.vcov_cr1p, (J / (J - p)) * fit.vcov_cr0, atol=1e-15)
        np.testing.assert_allclose(
            fit.vcov_cr1s,
            ((J * (N - 1.0)) / ((J - 1.0) * (N - p))) * fit.vcov_cr0,
            atol=1e-15,
        )

    def test_09_rank_deficient_cluster_isolated_dummy_handled_cleanly(self) -> None:
        # Dummy equals 1 ONLY in singleton cluster S00 -> residual e_0 = 0 and B_0 = [[0]]
        cluster = [f"S{j:02d}" for j in range(8)]
        y = np.array([1.2, 0.2, 0.3, 0.1, 0.4, 0.25, 0.15, 0.35], dtype=float)
        v = np.full(8, 0.05, dtype=float)
        d_iso = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        X = np.column_stack([np.ones(8), d_iso])

        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.0)
        self.assertTrue(np.all(np.isfinite(fit.beta)))
        self.assertTrue(np.all(np.isfinite(fit.vcov_cr2)))
        # Intercept (= mean of clusters S01..S07) remains unbiased with df_Satt = 7 - 1 = 6
        self.assertAlmostEqual(float(fit.beta[0]), float(np.mean(y[1:])), places=13)
        self.assertAlmostEqual(float(fit.df_satt[0]), 6.0, places=12)

    def test_10_rank_deficient_multi_effect_cluster_dummy_no_nan(self) -> None:
        # Dummy equals 1 ONLY in 3-effect cluster S0 -> B_0 has rank 2 (< m_0 = 3)
        cluster = ["S0"] * 3 + ["S1"] * 2 + ["S2"] * 2 + ["S3"] * 3 + ["S4"] * 2 + ["S5"] * 2
        n = len(cluster)
        d0 = np.array([1.0 if c == "S0" else 0.0 for c in cluster])
        X = np.column_stack([np.ones(n), d0])
        v = np.full(n, 0.06, dtype=float)
        y = np.linspace(-0.3, 0.8, n)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CE", rho=0.5)
        self.assertTrue(np.all(np.isfinite(fit.vcov_cr2)))
        self.assertAlmostEqual(float(fit.A_cr2_blocks[0].shape[0]), 3.0)

    def test_11_symmetry_and_psd_of_all_covariance_estimators(self) -> None:
        y, v, cluster, X, _ = self._synthetic_meta_data(111)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.6)
        for mat in (fit.vcov_cr0, fit.vcov_cr1, fit.vcov_cr1p, fit.vcov_cr1s, fit.vcov_cr2, fit.vcov_model):
            np.testing.assert_allclose(mat, mat.T, atol=1e-15)
            min_ev = float(np.min(np.linalg.eigvalsh(mat)))
            self.assertGreaterEqual(min_ev, -1e-15)

    def test_12_location_shift_equivariance_and_se_invariance(self) -> None:
        y, v, cluster, X, _ = self._synthetic_meta_data(121)
        fit1 = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.6)
        delta_beta = np.array([1.5, -0.8, 0.4])
        y_shifted = y + X @ delta_beta
        fit2 = fit_cr2meta(y=y_shifted, v=v, cluster=cluster, X=X, model="CHE", rho=0.6)
        self.assertAlmostEqual(fit1.tau2, fit2.tau2, places=13)
        self.assertAlmostEqual(fit1.omega2, fit2.omega2, places=13)
        np.testing.assert_allclose(fit2.beta, fit1.beta + delta_beta, atol=1e-13)
        np.testing.assert_allclose(fit2.vcov_cr2, fit1.vcov_cr2, atol=1e-13)
        np.testing.assert_allclose(fit2.df_satt, fit1.df_satt, atol=1e-13)

    def test_13_scale_equivariance_of_y_and_v(self) -> None:
        y, v, cluster, X, _ = self._synthetic_meta_data(131)
        c_scale = 3.5
        fit1 = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.5)
        fit2 = fit_cr2meta(y=c_scale * y, v=(c_scale**2) * v, cluster=cluster, X=X, model="CHE", rho=0.5)
        self.assertAlmostEqual(fit2.tau2, (c_scale**2) * fit1.tau2, places=11)
        self.assertAlmostEqual(fit2.omega2, (c_scale**2) * fit1.omega2, places=11)
        np.testing.assert_allclose(fit2.beta, c_scale * fit1.beta, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(fit2.se_cr2, c_scale * fit1.se_cr2, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(fit2.df_satt, fit1.df_satt, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(fit2.t_cr2, fit1.t_cr2, rtol=1e-11, atol=1e-11)

    def test_14_custom_sigma_cr2_identity(self) -> None:
        rng = np.random.default_rng(141)
        sizes = [2, 3, 1, 4, 2, 3]
        cluster = [f"K{j}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0.0, 1.0, size=n)])
        sigmas = []
        for m in sizes:
            F = rng.normal(0.0, 0.2, size=(m, m))
            sigmas.append(F @ F.T + 0.04 * np.eye(m))
        y = rng.normal(0.2, 0.4, size=n)
        fit = fit_cr2meta(y=y, v=None, cluster=cluster, X=X, sigma_list=sigmas, model="CHE")
        self.assertLess(fit.cr2_identity_max_error(), 1e-13)


if __name__ == "__main__":
    unittest.main()
