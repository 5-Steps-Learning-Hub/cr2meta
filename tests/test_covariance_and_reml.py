"""Unit tests for covariance blocks, symmetric matrix roots, CHE-REML, CE, and HE estimators."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta.core import (
    _partition_clusters,
    _reml_objective_and_derivs,
    build_sampling_cov_block,
    fit_cr2meta,
    sym_inv_sqrt,
    sym_solve_spd,
    sym_sqrt,
)


class TestCovarianceAndREML(unittest.TestCase):
    def test_01_sampling_cov_block_properties(self) -> None:
        v = np.array([0.04, 0.09, 0.16], dtype=float)
        S = build_sampling_cov_block(v, rho=0.6)
        self.assertEqual(S.shape, (3, 3))
        np.testing.assert_allclose(np.diag(S), v, atol=1e-15)
        np.testing.assert_allclose(S, S.T, atol=1e-15)
        self.assertAlmostEqual(float(S[0, 1]), 0.6 * 0.2 * 0.3, places=15)
        self.assertAlmostEqual(float(S[1, 2]), 0.6 * 0.3 * 0.4, places=15)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(S))), 0.0)

    def test_02_sampling_cov_singleton_and_bounds(self) -> None:
        S1 = build_sampling_cov_block(np.array([0.125]), rho=0.99)
        self.assertEqual(S1.shape, (1, 1))
        self.assertAlmostEqual(float(S1[0, 0]), 0.125, places=15)
        with self.assertRaises(ValueError):
            build_sampling_cov_block(np.array([0.1, 0.2, 0.3]), rho=-0.5)
        with self.assertRaises(ValueError):
            build_sampling_cov_block(np.array([0.1, 0.2]), rho=1.0)

    def test_03_sym_sqrt_and_inv_sqrt_full_rank(self) -> None:
        A = np.array([[2.5, 0.8, -0.3], [0.8, 1.9, 0.4], [-0.3, 0.4, 1.4]], dtype=float)
        Ah = sym_sqrt(A)
        np.testing.assert_allclose(Ah, Ah.T, atol=1e-15)
        np.testing.assert_allclose(Ah @ Ah, A, atol=1e-14)
        Aih, rank = sym_inv_sqrt(A)
        self.assertEqual(rank, 3)
        np.testing.assert_allclose(Aih @ A @ Aih, np.eye(3), atol=1e-14)

    def test_04_sym_inv_sqrt_rank_deficient_and_tiny_scale(self) -> None:
        u1 = np.array([1.0, 0.0, 0.0])
        u2 = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
        scale = 1e-10
        M = scale * (4.0 * np.outer(u1, u1) + 9.0 * np.outer(u2, u2))
        Mih, rank = sym_inv_sqrt(M)
        self.assertEqual(rank, 2)
        proj = Mih @ M @ Mih
        expected_proj = np.outer(u1, u1) + np.outer(u2, u2)
        np.testing.assert_allclose(proj, expected_proj, atol=1e-13)

    def test_05_sym_solve_spd_inverse_and_linear_system(self) -> None:
        A = np.array([[3.2, -0.7], [-0.7, 2.1]], dtype=float)
        b = np.array([1.5, -2.0], dtype=float)
        x = sym_solve_spd(A, b)
        np.testing.assert_allclose(A @ x, b, atol=1e-14)
        A_inv = sym_solve_spd(A)
        np.testing.assert_allclose(A_inv @ A, np.eye(2), atol=1e-14)

    def test_06_reml_analytical_score_and_hessian_match_finite_differences(self) -> None:
        rng = np.random.default_rng(101)
        cluster = ["C1"] * 3 + ["C2"] * 2 + ["C3"] * 4 + ["C4"] * 1 + ["C5"] * 3 + ["C6"] * 2
        n_obs = len(cluster)
        X = np.column_stack([np.ones(n_obs), rng.normal(0.0, 1.0, size=n_obs)])
        v = rng.uniform(0.04, 0.18, size=n_obs)
        y = 0.4 + 0.2 * X[:, 1] + rng.normal(0.0, 0.35, size=n_obs)
        blocks, X_mat, _ = _partition_clusters(y, v, cluster, X, False, ["b0", "b1"], 0.55, None)

        t2, w2 = 0.075, 0.042
        ll, score, _, obs_info = _reml_objective_and_derivs(
            t2, w2, blocks, n_obs, 2, True, need_derivs=True
        )
        assert score is not None and obs_info is not None
        self.assertTrue(np.isfinite(ll))

        eps = 1e-6
        ll_tp, sc_tp, _, _ = _reml_objective_and_derivs(t2 + eps, w2, blocks, n_obs, 2, True, True)
        ll_tm, sc_tm, _, _ = _reml_objective_and_derivs(t2 - eps, w2, blocks, n_obs, 2, True, True)
        ll_wp, sc_wp, _, _ = _reml_objective_and_derivs(t2, w2 + eps, blocks, n_obs, 2, True, True)
        ll_wm, sc_wm, _, _ = _reml_objective_and_derivs(t2, w2 - eps, blocks, n_obs, 2, True, True)
        assert sc_tp is not None and sc_tm is not None and sc_wp is not None and sc_wm is not None

        fd_score = np.array([(ll_tp - ll_tm) / (2.0 * eps), (ll_wp - ll_wm) / (2.0 * eps)])
        np.testing.assert_allclose(score, fd_score, rtol=1e-7, atol=1e-8)

        fd_neg_hess = np.column_stack(
            [-(sc_tp - sc_tm) / (2.0 * eps), -(sc_wp - sc_wm) / (2.0 * eps)]
        )
        np.testing.assert_allclose(obs_info, fd_neg_hess, rtol=1e-5, atol=1e-6)

    def test_07_che_reml_interior_kkt_conditions(self) -> None:
        rng = np.random.default_rng(202)
        cluster = [f"S{j:02d}" for j in range(14) for _ in range(3)]
        n_obs = len(cluster)
        u_st = np.repeat(rng.normal(0.0, 0.45, size=14), 3)
        u_wi = rng.normal(0.0, 0.35, size=n_obs)
        v = np.full(n_obs, 0.03, dtype=float)
        y = 0.5 + u_st + u_wi + rng.normal(0.0, np.sqrt(0.03), size=n_obs)

        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.4)
        self.assertTrue(fit.converged)
        self.assertGreater(fit.tau2, 0.01)
        self.assertGreater(fit.omega2, 0.01)

        blocks, _, _ = _partition_clusters(y, v, cluster, None, False, None, 0.4, None)
        _, sc, _, _ = _reml_objective_and_derivs(fit.tau2, fit.omega2, blocks, n_obs, 1, True, True)
        assert sc is not None
        self.assertLess(float(np.max(np.abs(sc))), 1e-11)

    def test_08_che_reml_boundary_zero_heterogeneity(self) -> None:
        # Very small residual variation relative to large sampling variances -> tau2 = omega2 = 0
        cluster = [f"S{j:02d}" for j in range(8) for _ in range(3)]
        y = np.array([0.10 + 0.002 * ((-1) ** i) for i in range(len(cluster))], dtype=float)
        v = np.full(len(cluster), 0.50, dtype=float)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.5)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.tau2, 0.0)
        self.assertEqual(fit.omega2, 0.0)

    def test_09_che_reml_boundary_tau2_positive_omega2_zero(self) -> None:
        # Pure between-study variation, negligible within-study spread
        cluster = [f"S{j:02d}" for j in range(10) for _ in range(3)]
        study_means = np.linspace(-0.8, 0.8, 10)
        y = np.repeat(study_means, 3)
        v = np.full(len(cluster), 0.08, dtype=float)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.2)
        self.assertTrue(fit.converged)
        self.assertGreater(fit.tau2, 0.15)
        self.assertAlmostEqual(fit.omega2, 0.0, places=13)

    def test_10_che_reml_all_singletons_fixes_omega2_zero(self) -> None:
        rng = np.random.default_rng(303)
        cluster = [f"S{j:02d}" for j in range(12)]
        v = rng.uniform(0.02, 0.10, size=12)
        y = rng.normal(0.3, 0.4, size=12)
        fit = fit_cr2meta(y=y, v=v, cluster=cluster, model="CHE", rho=0.6)
        self.assertEqual(fit.omega2, 0.0)
        self.assertGreater(fit.tau2, 0.0)

    def test_11_ce_mom_recovers_zero_and_positive_tau2(self) -> None:
        cluster = [f"S{j:02d}" for j in range(12) for _ in range(2)]
        v = np.full(24, 0.25, dtype=float)
        y_flat = np.full(24, 0.30, dtype=float)
        fit_zero = fit_cr2meta(y=y_flat, v=v, cluster=cluster, model="CE", rho=0.7)
        self.assertEqual(fit_zero.tau2, 0.0)
        self.assertEqual(fit_zero.omega2, 0.0)

        y_het = np.repeat(np.linspace(-1.0, 1.0, 12), 2)
        fit_pos = fit_cr2meta(y=y_het, v=np.full(24, 0.04), cluster=cluster, model="CE", rho=0.7)
        self.assertGreater(fit_pos.tau2, 0.20)
        self.assertEqual(fit_pos.omega2, 0.0)

    def test_12_he_mom_two_component_estimation(self) -> None:
        rng = np.random.default_rng(404)
        cluster = [f"S{j:02d}" for j in range(20) for _ in range(4)]
        u_b = np.repeat(rng.normal(0.0, 0.4, size=20), 4)
        u_w = rng.normal(0.0, 0.3, size=80)
        v = np.full(80, 0.02, dtype=float)
        y = 0.25 + u_b + u_w + rng.normal(0.0, np.sqrt(0.02), size=80)
        fit_he = fit_cr2meta(y=y, v=v, cluster=cluster, model="HE")
        self.assertGreater(fit_he.tau2, 0.02)
        self.assertGreater(fit_he.omega2, 0.02)
        self.assertEqual(fit_he.rho, 0.0)

    def test_13_he_mom_all_singletons(self) -> None:
        cluster = [f"S{j:02d}" for j in range(10)]
        y = np.linspace(-0.6, 0.6, 10)
        v = np.full(10, 0.03, dtype=float)
        fit_he = fit_cr2meta(y=y, v=v, cluster=cluster, model="HE")
        self.assertEqual(fit_he.omega2, 0.0)
        self.assertGreater(fit_he.tau2, 0.05)

    def test_14_cluster_permutation_invariance_across_models(self) -> None:
        rng = np.random.default_rng(505)
        cluster = np.array(["A", "A", "B", "C", "C", "C", "D", "D", "E", "F", "F", "G", "G", "G"])
        n = cluster.size
        x = rng.normal(0.0, 1.0, size=n)
        v = rng.uniform(0.03, 0.15, size=n)
        y = 0.3 + 0.25 * x + rng.normal(0.0, 0.3, size=n)

        # Permute cluster blocks cleanly (while preserving within-cluster relative ordering)
        order_clusters = ["F", "C", "A", "G", "B", "E", "D"]
        perm_idx = np.concatenate([np.where(cluster == c)[0] for c in order_clusters])

        for mod in ("CHE", "CE", "HE"):
            f1 = fit_cr2meta(y=y, v=v, cluster=cluster, X=x, add_intercept=True, model=mod, rho=0.55)
            f2 = fit_cr2meta(
                y=y[perm_idx],
                v=v[perm_idx],
                cluster=cluster[perm_idx],
                X=x[perm_idx],
                add_intercept=True,
                model=mod,
                rho=0.55,
            )
            self.assertAlmostEqual(f1.tau2, f2.tau2, places=13)
            self.assertAlmostEqual(f1.omega2, f2.omega2, places=13)
            np.testing.assert_allclose(f1.beta, f2.beta, atol=1e-13)
            np.testing.assert_allclose(f1.vcov_cr2, f2.vcov_cr2, atol=1e-13)
            np.testing.assert_allclose(f1.df_satt, f2.df_satt, atol=1e-12)

    def test_15_fixed_variance_components_override(self) -> None:
        rng = np.random.default_rng(606)
        cluster = [f"S{j}" for j in range(8) for _ in range(2)]
        y = rng.normal(0.2, 0.3, size=16)
        v = np.full(16, 0.05)
        fit = fit_cr2meta(
            y=y, v=v, cluster=cluster, model="CHE", rho=0.5, tau2_fixed=0.11, omega2_fixed=0.04
        )
        self.assertAlmostEqual(fit.tau2, 0.11, places=15)
        self.assertAlmostEqual(fit.omega2, 0.04, places=15)
        self.assertIsNotNone(fit.reml_loglik)

    def test_16_custom_sigma_dict_and_list_equivalence(self) -> None:
        cluster = ["C1", "C1", "C2", "C3", "C3", "C3", "C4", "C4"]
        y = np.array([0.2, 0.4, -0.1, 0.5, 0.3, 0.6, 0.1, 0.25], dtype=float)
        S1 = np.array([[0.05, 0.02], [0.02, 0.06]])
        S2 = np.array([[0.08]])
        S3 = np.array([[0.04, 0.01, 0.015], [0.01, 0.05, 0.02], [0.015, 0.02, 0.07]])
        S4 = np.array([[0.06, -0.01], [-0.01, 0.05]])

        f_list = fit_cr2meta(y=y, v=None, cluster=cluster, sigma_list=[S1, S2, S3, S4], model="CHE")
        f_dict = fit_cr2meta(
            y=y,
            v=None,
            cluster=cluster,
            sigma_list={"C4": S4, "C2": S2, "C1": S1, "C3": S3},
            model="CHE",
        )
        np.testing.assert_allclose(f_list.beta, f_dict.beta, atol=1e-14)
        np.testing.assert_allclose(f_list.vcov_cr2, f_dict.vcov_cr2, atol=1e-14)
        np.testing.assert_allclose(f_list.df_satt, f_dict.df_satt, atol=1e-14)

    def test_17_reml_boundary_and_singleton_feasible_one_sided_finite_differences(self) -> None:
        # ISS-51: Verify analytical REML score and observed information at double-boundary (0, 0),
        # single-boundary (tau2 > 0, 0) and (0, omega2 > 0), and singleton regimes via feasible
        # second-order forward stencils (-3 f(0) + 4 f(eps) - f(2 eps)) / (2 eps).
        eps = 1e-6

        # 1. Double-boundary (0, 0) exact zero-outcome benchmark (N = 10 across 5 pairs, p = 1 => score = (-4.0, -4.5))
        cl_b = [f"B{j}" for j in range(5) for _ in range(2)]
        y_b = np.zeros(10, dtype=float)
        v_b = np.ones(10, dtype=float)
        blks_b, _, _ = _partition_clusters(y_b, v_b, cl_b, None, False, None, 0.0, None)
        ll0, sc0, fi0, ob0 = _reml_objective_and_derivs(0.0, 0.0, blks_b, 10, 1, True, need_derivs=True)
        assert sc0 is not None and fi0 is not None and ob0 is not None
        np.testing.assert_allclose(sc0, np.array([-4.0, -4.5]), rtol=0.0, atol=1e-13)
        ll_t1, sc_t1, _, _ = _reml_objective_and_derivs(eps, 0.0, blks_b, 10, 1, True, need_derivs=True)
        ll_t2, sc_t2, _, _ = _reml_objective_and_derivs(2.0 * eps, 0.0, blks_b, 10, 1, True, need_derivs=True)
        ll_w1, sc_w1, _, _ = _reml_objective_and_derivs(0.0, eps, blks_b, 10, 1, True, need_derivs=True)
        ll_w2, sc_w2, _, _ = _reml_objective_and_derivs(0.0, 2.0 * eps, blks_b, 10, 1, True, need_derivs=True)
        assert sc_t1 is not None and sc_t2 is not None and sc_w1 is not None and sc_w2 is not None

        fd_sc0 = np.array(
            [
                (-3.0 * ll0 + 4.0 * ll_t1 - ll_t2) / (2.0 * eps),
                (-3.0 * ll0 + 4.0 * ll_w1 - ll_w2) / (2.0 * eps),
            ]
        )
        np.testing.assert_allclose(sc0, fd_sc0, rtol=1e-6, atol=1e-6)
        fd_ob0 = np.column_stack(
            [
                -(-3.0 * sc0 + 4.0 * sc_t1 - sc_t2) / (2.0 * eps),
                -(-3.0 * sc0 + 4.0 * sc_w1 - sc_w2) / (2.0 * eps),
            ]
        )
        np.testing.assert_allclose(ob0, fd_ob0, rtol=1e-5, atol=1e-6)

        # 2. Single-boundary (tau2 = 0.09, omega2 = 0.0) and (tau2 = 0.0, omega2 = 0.06) on unbalanced data
        rng = np.random.default_rng(717)
        cl_u = ["U1"] * 3 + ["U2"] * 1 + ["U3"] * 4 + ["U4"] * 2 + ["U5"] * 3
        n_u = len(cl_u)
        X_u = np.column_stack([np.ones(n_u), rng.normal(size=n_u)])
        v_u = rng.uniform(0.05, 0.20, size=n_u)
        y_u = 0.3 - 0.15 * X_u[:, 1] + rng.normal(0.0, 0.4, size=n_u)
        blks_u, _, _ = _partition_clusters(y_u, v_u, cl_u, X_u, False, ["b0", "b1"], 0.45, None)

        for t_pt, w_pt in ((0.09, 0.0), (0.0, 0.06)):
            ll_c, sc_c, _, ob_c = _reml_objective_and_derivs(t_pt, w_pt, blks_u, n_u, 2, True, need_derivs=True)
            assert sc_c is not None and ob_c is not None
            if t_pt > 0.0:
                ll_tp, sc_tp, _, _ = _reml_objective_and_derivs(t_pt + eps, w_pt, blks_u, n_u, 2, True, True)
                ll_tm, sc_tm, _, _ = _reml_objective_and_derivs(t_pt - eps, w_pt, blks_u, n_u, 2, True, True)
                assert sc_tp is not None and sc_tm is not None
                fd_st = (ll_tp - ll_tm) / (2.0 * eps)
                fd_ht = -(sc_tp - sc_tm) / (2.0 * eps)
            else:
                ll_t1u, sc_t1u, _, _ = _reml_objective_and_derivs(eps, w_pt, blks_u, n_u, 2, True, True)
                ll_t2u, sc_t2u, _, _ = _reml_objective_and_derivs(2.0 * eps, w_pt, blks_u, n_u, 2, True, True)
                assert sc_t1u is not None and sc_t2u is not None
                fd_st = (-3.0 * ll_c + 4.0 * ll_t1u - ll_t2u) / (2.0 * eps)
                fd_ht = -(-3.0 * sc_c + 4.0 * sc_t1u - sc_t2u) / (2.0 * eps)

            if w_pt > 0.0:
                ll_wp, sc_wp, _, _ = _reml_objective_and_derivs(t_pt, w_pt + eps, blks_u, n_u, 2, True, True)
                ll_wm, sc_wm, _, _ = _reml_objective_and_derivs(t_pt, w_pt - eps, blks_u, n_u, 2, True, True)
                assert sc_wp is not None and sc_wm is not None
                fd_sw = (ll_wp - ll_wm) / (2.0 * eps)
                fd_hw = -(sc_wp - sc_wm) / (2.0 * eps)
            else:
                ll_w1u, sc_w1u, _, _ = _reml_objective_and_derivs(t_pt, eps, blks_u, n_u, 2, True, True)
                ll_w2u, sc_w2u, _, _ = _reml_objective_and_derivs(t_pt, 2.0 * eps, blks_u, n_u, 2, True, True)
                assert sc_w1u is not None and sc_w2u is not None
                fd_sw = (-3.0 * ll_c + 4.0 * ll_w1u - ll_w2u) / (2.0 * eps)
                fd_hw = -(-3.0 * sc_c + 4.0 * sc_w1u - sc_w2u) / (2.0 * eps)

            np.testing.assert_allclose(sc_c, np.array([fd_st, fd_sw]), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(ob_c, np.column_stack([fd_ht, fd_hw]), rtol=1e-5, atol=1e-6)

        # 3. All-singleton design at boundary (0, 0): tau^2 and omega^2 directions share identical score and observed info
        cl_s = [f"S{j}" for j in range(10)]
        blks_s, _, _ = _partition_clusters(np.zeros(10), np.ones(10), cl_s, None, False, None, 0.0, None)
        ll_s0, sc_s0, _, ob_s0 = _reml_objective_and_derivs(0.0, 0.0, blks_s, 10, 1, True, need_derivs=True)
        ll_s1, sc_s1, _, _ = _reml_objective_and_derivs(eps, 0.0, blks_s, 10, 1, True, need_derivs=True)
        ll_s2, sc_s2, _, _ = _reml_objective_and_derivs(2.0 * eps, 0.0, blks_s, 10, 1, True, need_derivs=True)
        ll_sw1, sc_sw1, _, _ = _reml_objective_and_derivs(0.0, eps, blks_s, 10, 1, True, need_derivs=True)
        ll_sw2, sc_sw2, _, _ = _reml_objective_and_derivs(0.0, 2.0 * eps, blks_s, 10, 1, True, need_derivs=True)
        assert (
            sc_s0 is not None
            and ob_s0 is not None
            and sc_s1 is not None
            and sc_s2 is not None
            and sc_sw1 is not None
            and sc_sw2 is not None
        )
        self.assertAlmostEqual(float(sc_s0[0]), -4.5, places=13)
        self.assertAlmostEqual(float(sc_s0[1]), -4.5, places=13)
        self.assertAlmostEqual(float(sc_s0[0]), (-3.0 * ll_s0 + 4.0 * ll_s1 - ll_s2) / (2.0 * eps), places=7)
        self.assertAlmostEqual(float(sc_s0[1]), (-3.0 * ll_s0 + 4.0 * ll_sw1 - ll_sw2) / (2.0 * eps), places=7)
        fd_ob_s0 = np.column_stack(
            [
                -(-3.0 * sc_s0 + 4.0 * sc_s1 - sc_s2) / (2.0 * eps),
                -(-3.0 * sc_s0 + 4.0 * sc_sw1 - sc_sw2) / (2.0 * eps),
            ]
        )
        np.testing.assert_allclose(ob_s0, np.full((2, 2), -4.5), rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(ob_s0, fd_ob_s0, rtol=1e-7, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
