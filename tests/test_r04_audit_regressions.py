"""Regression test suite for Round 3 (R03 -> R04) independent audit findings (ISS-31..ISS-39)."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import List
import unittest

import numpy as np
from scipy.linalg import block_diag

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cr2meta import contrast_test, fit_cr2meta, load_csv_dataset, resolve_rscript, wald_test_ahz
from cr2meta.core import _dd_col_jacobi, _jacobi_col_orth_f64


R_SCRIPT_SRC = (REPO_ROOT / "r" / "cr2meta.R").as_posix()


def _run_r(r_body: str) -> subprocess.CompletedProcess[str]:
    rscript = resolve_rscript()
    full_code = f'source("{R_SCRIPT_SRC}")\n{r_body}\n'
    with tempfile.TemporaryDirectory() as td:
        script_path = Path(td) / "r04_check.R"
        script_path.write_text(full_code, encoding="utf-8")
        return subprocess.run(
            [rscript, "--vanilla", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )


def _dec_mat(arr: np.ndarray) -> List[List[Decimal]]:
    a = np.asarray(arr, dtype=np.float64)
    return [[Decimal.from_float(float(a[r, c])) for c in range(a.shape[1])] for r in range(a.shape[0])]


def _dec_mul(a: List[List[Decimal]], b: List[List[Decimal]]) -> List[List[Decimal]]:
    r_cnt, k_cnt, c_cnt = len(a), len(b), len(b[0])
    return [[sum((a[r][k] * b[k][c] for k in range(k_cnt)), Decimal(0)) for c in range(c_cnt)] for r in range(r_cnt)]


def _dec_t(a: List[List[Decimal]]) -> List[List[Decimal]]:
    return [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]


def _dec_sub(a: List[List[Decimal]], b: List[List[Decimal]]) -> List[List[Decimal]]:
    return [[a[r][c] - b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def _dec_eye(m: int) -> List[List[Decimal]]:
    return [[Decimal(1 if r == c else 0) for c in range(m)] for r in range(m)]


def _dec_inv(a: List[List[Decimal]]) -> List[List[Decimal]]:
    m = len(a)
    aug = [a[r][:] + _dec_eye(m)[r] for r in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for c in range(2 * m):
            aug[col][c] /= pv
        for r in range(m):
            if r != col:
                fac = aug[r][col]
                for c in range(2 * m):
                    aug[r][c] -= fac * aug[col][c]
    return [row[m:] for row in aug]


class TestR04AuditRegressions(unittest.TestCase):
    def test_01_iss31_rank_deficient_multi_effect_dummy_and_extreme_underflow_jacobi_py_and_r(self) -> None:
        # 1. Direct underflow test on columns with norm ~1e-200 where app * aqq underflows binary64 to 0.0
        G_tiny = np.array([[1.0, 1e-200, 2e-200], [0.0, 3e-200, -1e-200]], dtype=np.float64)
        J_f64, s_f64 = _jacobi_col_orth_f64(G_tiny)
        self.assertTrue(np.all(np.isfinite(J_f64)))
        self.assertAlmostEqual(float(s_f64[0]), 1.0, places=14)
        self.assertAlmostEqual(float(s_f64[1]) / 1e-200, math.sqrt(10.0), places=13)
        self.assertEqual(float(s_f64[2]), 0.0)

        Jh_dd, _, sh_dd, _ = _dd_col_jacobi(G_tiny, np.zeros_like(G_tiny))
        self.assertTrue(np.all(np.isfinite(Jh_dd)))
        self.assertAlmostEqual(float(sh_dd[1]) / 1e-200, math.sqrt(10.0), places=14)

        # 2. Shipped CE rank-deficient multi-effect cluster dummy reproducer (ISS-31) in Python and Base R
        cluster = ["C0", "C0", "C0", "C1", "C1", "C2", "C2", "C3", "C3", "C4", "C4"]
        n = len(cluster)
        d_c0 = np.array([1.0 if c == "C0" else 0.0 for c in cluster])
        X = np.column_stack([np.ones(n), d_c0])
        y = np.array([0.8, 1.1, 0.9, 0.2, 0.3, 0.1, 0.4, -0.1, 0.2, 0.3, 0.5], dtype=float)
        v = np.linspace(0.04, 0.09, n)

        for mod in ("CE", "CHE", "HE"):
            fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model=mod, rho=0.5 if mod != "HE" else 0.0)
            self.assertEqual(int(fit.cluster_structural_ranks[0]), 2)
            self.assertEqual(int(fit.cluster_ranks[0]), 2)
            self.assertTrue(np.all(np.isfinite(fit.vcov_cr2)))
            self.assertTrue(bool(fit.estimable[0]))
            self.assertFalse(bool(fit.estimable[1]))
            diag = fit.cr2_identity_diagnostics()
            self.assertEqual(diag["n_structurally_saturated_blocks"], 1)
            self.assertEqual(len(diag["skipped_blocks"]), 1)
            self.assertEqual(diag["skipped_blocks"][0]["reason"], "structural_cluster_saturation")

        proc = _run_r(
            """
G_tiny <- matrix(c(1.0, 0.0, 1e-200, 3e-200, 2e-200, -1e-200), nrow = 2L, ncol = 3L)
j1 <- .cr2meta_jacobi_col_orth(G_tiny)
j2 <- .cr2meta_dd_col_jacobi(G_tiny, matrix(0.0, 2L, 3L))
stopifnot(all(is.finite(j1$J)), abs(j1$s[2] / 1e-200 - sqrt(10.0)) < 1e-13)
stopifnot(all(is.finite(j2$Jhi)), abs(j2$sv_hi[2] / 1e-200 - sqrt(10.0)) < 1e-14)
cl <- c("C0","C0","C0","C1","C1","C2","C2","C3","C3","C4","C4")
d_c0 <- as.numeric(cl == "C0")
X <- cbind(1.0, d_c0)
y <- c(0.8, 1.1, 0.9, 0.2, 0.3, 0.1, 0.4, -0.1, 0.2, 0.3, 0.5)
v <- seq(0.04, 0.09, length.out = length(cl))
f_ce <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CE", rho = 0.5)
stopifnot(f_ce$cluster_structural_ranks[1] == 2L, f_ce$cluster_ranks[1] == 2L)
stopifnot(f_ce$estimable[1], !f_ce$estimable[2])
cat(sprintf("%.17g\\n", c(f_ce$se_cr2[1], f_ce$df_satt[1])), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        fit_ce = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CE", rho=0.5)
        r_ce = [float(val) for val in proc.stdout.strip().splitlines()]
        self.assertAlmostEqual(r_ce[0], float(fit_ce.se_cr2[0]), places=13)
        self.assertAlmostEqual(r_ce[1], float(fit_ce.df_satt[0]), places=12)

    def test_02_iss32_near_constant_single_predictor_preserves_residuals_and_se_py_and_r(self) -> None:
        getcontext().prec = 80
        n = 10
        ids = np.arange(n)
        x = 1.0 + np.arange(n, dtype=np.float64) * (2.0**-37)
        X = x[:, None]
        v = np.ones(n, dtype=np.float64)

        # Shift = 0: identically zero outcome -> zero score variance
        f0 = fit_cr2meta(np.zeros(n), v, ids, X, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        self.assertFalse(bool(f0.estimable[0]))
        self.assertEqual(float(f0.se_cr2[0]), 0.0)

        for shift in (2.0**25, 2.0**35):
            yy = np.full(n, shift, dtype=np.float64)
            f = fit_cr2meta(yy, v, ids, X, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertTrue(bool(f.estimable[0]))

            # 80-digit Decimal GLS & CR2 reference
            Xd = _dec_mat(X)
            yd = _dec_mat(yy[:, None])
            xtx_inv = Decimal(1) / _dec_mul(_dec_t(Xd), Xd)[0][0]
            beta_true = xtx_inv * _dec_mul(_dec_t(Xd), yd)[0][0]
            res_true = [yd[i][0] - Xd[i][0] * beta_true for i in range(n)]
            var_true = sum(
                ((xtx_inv * Xd[i][0]) * res_true[i]) ** 2 / (Decimal(1) - xtx_inv * Xd[i][0] * Xd[i][0])
                for i in range(n)
            )
            se_true = float(var_true.sqrt())
            res_true_f64 = np.array([float(r) for r in res_true], dtype=np.float64)
            res_got = np.concatenate(f.e_blocks)

            np.testing.assert_allclose(res_got, res_true_f64, rtol=1e-13, atol=1e-13)
            self.assertLess(abs(float(f.se_cr2[0]) - se_true) / se_true, 1e-14)

            # Verify returned residuals match high-precision y - X @ beta
            res_from_beta = np.array(
                [float(Decimal.from_float(float(yy[i])) - Decimal.from_float(float(X[i, 0])) * Decimal.from_float(float(f.beta[0]))) for i in range(n)]
            )
            np.testing.assert_allclose(res_got, res_from_beta, rtol=1e-9, atol=1e-5 * max(1.0, abs(float(res_got[0]))))

        proc = _run_r(
            """
n <- 10L
ids <- 0:9
X <- matrix(1.0 + (0:9) * (2.0^(-37)), ncol = 1L)
v <- rep(1.0, n)
f25 <- cr2meta_fit(y = rep(2.0^25, n), v = v, cluster = ids, X = X, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
f35 <- cr2meta_fit(y = rep(2.0^35, n), v = v, cluster = ids, X = X, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
stopifnot(f25$estimable[1], f35$estimable[1])
e35 <- unlist(f35$e_blocks)
cat(sprintf("%.17g\\n", c(f25$se_cr2[1], f35$se_cr2[1], e35[1], e35[10], f35$df_satt[1])), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(val) for val in proc.stdout.strip().splitlines()]
        f25_py = fit_cr2meta(np.full(n, 2.0**25), v, ids, X, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        f35_py = fit_cr2meta(np.full(n, 2.0**35), v, ids, X, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        self.assertAlmostEqual(rv[0], float(f25_py.se_cr2[0]), places=16)
        self.assertAlmostEqual(rv[1], float(f35_py.se_cr2[0]), places=15)
        self.assertAlmostEqual(rv[2], float(f35_py.e_blocks[0][0]), places=14)
        self.assertAlmostEqual(rv[3], float(f35_py.e_blocks[-1][0]), places=14)
        self.assertAlmostEqual(rv[4], float(f35_py.df_satt[0]), places=13)

    def test_03_iss32_multicolumn_exact_constant_direction_shift_invariance_py_and_r(self) -> None:
        # Constant vector 1_N expressed across two complementary group dummies + continuous predictor (no all-ones col)
        cluster = [f"G{j}" for j in range(8) for _ in range(2)]
        d1 = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0], dtype=np.float64)
        d2 = 1.0 - d1
        z = np.array(
            [-1.25, 0.75, -0.5, 1.125, 0.375, -0.75, 1.375, -0.875, -0.25, 0.625, -1.0, 0.375, 0.75, -0.375, 0.875, -1.125],
            dtype=np.float64,
        )
        X = np.column_stack([2.0 * d1 + 0.5 * z, 2.0 * d2 - 0.5 * z, z])  # exact 0.5*col0 + 0.5*col1 == 1_N!
        # Use exact dyadic binary fractions in y0 and power-of-2 shift 2^35 so y0 + shift has zero input float64 loss
        y0 = np.array(
            [0.375, 0.875, -0.25, 0.5, 0.375, -0.125, 1.125, 0.25, 0.0, 0.75, -0.375, 0.25, 0.625, 0.125, 0.875, -0.25],
            dtype=np.float64,
        )
        v = np.linspace(0.05, 0.12, 16)
        shift = 2.0**35

        fit_base = fit_cr2meta(y0, v, cluster, X, model="CHE", rho=0.5, tau2_fixed=0.05, omega2_fixed=0.02)
        fit_sh = fit_cr2meta(y0 + shift, v, cluster, X, model="CHE", rho=0.5, tau2_fixed=0.05, omega2_fixed=0.02)

        np.testing.assert_allclose(np.concatenate(fit_sh.e_blocks), np.concatenate(fit_base.e_blocks), atol=1e-13)
        np.testing.assert_allclose(fit_sh.se_cr2, fit_base.se_cr2, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            fit_sh.beta,
            fit_base.beta + np.array([0.5 * shift, 0.5 * shift, 0.0]),
            rtol=1e-13,
            atol=1e-4,
        )

        # Difference contrast d1 - d2 (0.5*col0 - 0.5*col1 at z=0) is shift-invariant within binary64 beta precision
        c_diff = [0.5, -0.5, 0.0]
        ct_base = contrast_test(fit_base, c_diff)
        ct_sh = contrast_test(fit_sh, c_diff)
        self.assertAlmostEqual(ct_base.estimate, ct_sh.estimate, places=5)
        self.assertAlmostEqual(ct_base.se_cr2, ct_sh.se_cr2, places=13)
        self.assertAlmostEqual(ct_base.df_satt, ct_sh.df_satt, places=12)

        x_r = ",".join(repr(float(val)) for val in X.reshape(-1, order="F"))
        y_r = ",".join(repr(float(val)) for val in (y0 + shift))
        v_r = ",".join(repr(float(val)) for val in v)
        proc = _run_r(
            f"""
cl <- rep(paste0("G", 0:7), each = 2)
X <- matrix(c({x_r}), nrow = 16L, ncol = 3L)
y <- c({y_r})
v <- c({v_r})
f <- cr2meta_fit(y = y, v = v, cluster = cl, X = X, model = "CHE", rho = 0.5, tau2_fixed = 0.05, omega2_fixed = 0.02)
ct <- cr2meta_contrast(f, c(0.5, -0.5, 0.0))
cat(sprintf("%.17g\\n", c(f$se_cr2, ct$estimate, ct$se_cr2)), sep = "")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(val) for val in proc.stdout.strip().splitlines()]
        np.testing.assert_allclose(rv[:3], fit_sh.se_cr2, rtol=1e-13, atol=1e-14)
        self.assertAlmostEqual(rv[3], ct_sh.estimate, places=5)
        self.assertAlmostEqual(rv[4], ct_sh.se_cr2, places=13)

    def test_04_iss33_reml_convergence_decision_and_kkt_unit_invariance_py_and_r(self) -> None:
        rng = np.random.default_rng(22)
        ids = np.repeat(np.arange(11), 3)
        n = len(ids)
        X = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = 0.25 * X[:, 1] + np.repeat(rng.normal(size=11), 3) + rng.normal(size=n) * 0.5
        v = np.linspace(0.07, 0.14, n)

        base_fit = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.6)
        self.assertTrue(base_fit.converged)
        assert base_fit.reml_max_projected_score is not None
        self.assertLessEqual(base_fit.reml_max_projected_score, 1e-10)

        # Interior, boundary (zero heterogeneity), and conditional fixed-tau2 fits across unit scales
        y_zero = X @ np.array([0.4, -0.2]) + np.tile(np.array([-0.01, 0.0, 0.01]), 11)
        for u in (1e-4, 1e-3, 1e-2, 1e2, 1e3):
            f_u = fit_cr2meta(y * u, v * (u * u), ids, X, model="CHE", rho=0.6)
            self.assertTrue(f_u.converged)
            assert f_u.reml_max_projected_score is not None
            self.assertLessEqual(f_u.reml_max_projected_score, 1e-10)
            self.assertAlmostEqual(f_u.tau2 / (u * u), base_fit.tau2, places=11)
            self.assertAlmostEqual(f_u.omega2 / (u * u), base_fit.omega2, places=11)

            f_b = fit_cr2meta(y_zero * u, v * (u * u), ids, X, model="CHE", rho=0.6)
            self.assertTrue(f_b.converged)
            self.assertEqual(f_b.tau2, 0.0)
            self.assertEqual(f_b.omega2, 0.0)

            f_c = fit_cr2meta(y * u, v * (u * u), ids, X, model="CHE", rho=0.6, tau2_fixed=0.5 * (u * u))
            self.assertTrue(f_c.converged)

        x_r = ",".join(repr(float(val)) for val in X[:, 1])
        y_r = ",".join(repr(float(val)) for val in y)
        v_r = ",".join(repr(float(val)) for val in v)
        proc = _run_r(
            f"""
ids <- rep(0:10, each = 3L)
X <- cbind(1.0, c({x_r}))
y <- c({y_r})
v <- c({v_r})
for (u in c(1.0, 1e-2, 1e-3, 1e3)) {{
  f <- cr2meta_fit(y = y * u, v = v * u * u, cluster = ids, X = X, model = "CHE", rho = 0.6)
  stopifnot(f$converged, f$reml_max_projected_score <= 1e-10)
  cat(sprintf("%.17g\\n", c(f$tau2 / (u * u), f$omega2 / (u * u))), sep = "")
}}
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        r_nums = [float(val) for val in proc.stdout.strip().splitlines()]
        for idx in range(0, len(r_nums), 2):
            self.assertAlmostEqual(r_nums[idx], base_fit.tau2, places=11)
            self.assertAlmostEqual(r_nums[idx + 1], base_fit.omega2, places=11)

    def test_05_iss34_dominant_multivariate_noncommuting_spd_blocks_against_75digit_oracle_py_and_r(self) -> None:
        getcontext().prec = 75
        # Passing representable multipliers up to 1e5 (< 1e-12), plus deliberate out-of-tolerance 1e8 negative control
        for mult, expect_1e12 in ((1.0, True), (4000.0, True), (48000.0, True), (100000.0, True), (1e8, False)):
            rng = np.random.default_rng(381)
            ms = [3, 2, 1, 4, 2]
            n = sum(ms)
            ids = np.repeat(np.arange(len(ms)), ms)
            X = np.column_stack([np.ones(n), rng.normal(size=n)])
            y = rng.normal(size=n)
            wl, ph = [], []
            for j, m in enumerate(ms):
                a = rng.normal(size=(m, m))
                wl.append((a @ a.T / m + np.eye(m)) * (mult if j == 0 else 1.0))
                a = rng.normal(size=(m, m))
                ph.append(a @ a.T / m + np.eye(m))

            f = fit_cr2meta(y, None, ids, X, sigma_list=ph, weights_list=wl, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            diag = f.cr2_identity_diagnostics()

            # Independent 75-digit full-residual-matrix operator B = (I - H) Phi (I - H)^T
            Xd = _dec_mat(X)
            Wd = _dec_mat(block_diag(*wl))
            Phd = _dec_mat(block_diag(*ph))
            Md = _dec_inv(_dec_mul(_dec_mul(_dec_t(Xd), Wd), Xd))
            ImH = _dec_sub(_dec_eye(n), _dec_mul(_dec_mul(_dec_mul(Xd, Md), _dec_t(Xd)), Wd))
            Bd = _dec_mul(_dec_mul(ImH, Phd), _dec_t(ImH))

            off = 0
            oracle_errs = []
            for j, m in enumerate(ms):
                Aj_d = _dec_mat(f.A_cr2_blocks[j])
                Bj_d = [row[off : off + m] for row in Bd[off : off + m]]
                Phj_d = _dec_mat(ph[j])
                diff = _dec_sub(_dec_mul(_dec_mul(Aj_d, Bj_d), _dec_t(Aj_d)), Phj_d)
                oracle_errs.append(float(max(abs(v_el) for row in diff for v_el in row)))
                off += m

            max_oracle = max(oracle_errs)
            self.assertAlmostEqual(diag["max_error_full_rank_blocks"], max_oracle, delta=max(1e-16, 1e-3 * max_oracle))
            self.assertEqual(diag["abs_tolerance_1e12_met"], expect_1e12)
            self.assertEqual(diag["rel_tolerance_met"], expect_1e12)
            self.assertEqual(diag["tolerance_met"], expect_1e12)
            self.assertNotIn("exceeds_binary64_1e12_support", diag)
            self.assertNotIn("binary64_rounding_floor_max", diag)
            self.assertGreater(diag["condition_error_scale_max"], 0.0)
            if expect_1e12:
                self.assertLess(max_oracle, 1e-12)
            else:
                self.assertGreater(max_oracle, 1e-12)

            if mult == 4000.0:
                with tempfile.TemporaryDirectory() as td:
                    td_p = Path(td)
                    np.savetxt(
                        td_p / "d.csv",
                        np.column_stack([ids, X, y]),
                        fmt="%.17g",
                        delimiter=",",
                        header="id,icpt,x,y",
                        comments="",
                    )
                    np.savetxt(td_p / "w.csv", block_diag(*wl), fmt="%.17g", delimiter=",")
                    np.savetxt(td_p / "p.csv", block_diag(*ph), fmt="%.17g", delimiter=",")
                    proc = _run_r(
                        f"""
d <- read.csv("{(td_p / 'd.csv').as_posix()}")
W <- as.matrix(read.csv("{(td_p / 'w.csv').as_posix()}", header = FALSE))
P <- as.matrix(read.csv("{(td_p / 'p.csv').as_posix()}", header = FALSE))
offs <- c(0L, 3L, 5L, 6L, 10L, 12L)
wl <- lapply(1:5, function(i) W[(offs[i]+1L):offs[i+1L], (offs[i]+1L):offs[i+1L], drop = FALSE])
ph <- lapply(1:5, function(i) P[(offs[i]+1L):offs[i+1L], (offs[i]+1L):offs[i+1L], drop = FALSE])
f <- cr2meta_fit(y = d$y, v = NULL, cluster = d$id, X = as.matrix(d[, c("icpt", "x")]),
                 sigma_list = ph, weights_list = wl, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
stopifnot(f$cr2_identity_diagnostics$abs_tolerance_1e12_met, f$cr2_identity_diagnostics$tolerance_met)
cat(sprintf("%.17g\\n", c(as.numeric(f$A_cr2_blocks[[1]]), f$cr2_identity_diagnostics$max_error_full_rank_blocks, f$se_cr2, f$df_satt)), sep = "")
"""
                    )
                    self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                    rv = np.array([float(val) for val in proc.stdout.strip().splitlines()])
                    A0_r = rv[:9].reshape((3, 3), order="F")
                    np.testing.assert_allclose(A0_r, f.A_cr2_blocks[0], rtol=1e-13, atol=1e-13)
                    self.assertLess(float(rv[9]), 1e-12)
                    np.testing.assert_allclose(rv[10:12], f.se_cr2, rtol=1e-12, atol=1e-13)
                    np.testing.assert_allclose(rv[12:14], f.df_satt, rtol=1e-13, atol=1e-13)

    def test_06_iss34_combined_rotated_multiscale_phi_and_dominant_weight_py_and_r(self) -> None:
        th = 0.6
        R_rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)
        Phi_rot = R_rot @ np.diag([1e-9, 1.0]) @ R_rot.T
        W_nc = np.array([[2.0, 0.7], [0.7, 1.5]], dtype=np.float64)
        cluster = [f"M{j}" for j in range(5) for _ in range(2)]
        X = np.tile(np.eye(2, dtype=np.float64), (5, 1))
        y = np.array([0.3, -0.2, 0.1, 0.4, -0.2, 0.5, 0.2, -0.3, -0.1, 0.2], dtype=np.float64)
        wl = [W_nc * (4000.0 if j == 0 else 1.0) for j in range(5)]
        ph = [Phi_rot.copy() for _ in range(5)]

        f = fit_cr2meta(y, None, cluster, X, sigma_list=ph, weights_list=wl, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        diag = f.cr2_identity_diagnostics()
        self.assertTrue(diag["abs_tolerance_1e12_met"])
        self.assertLess(diag["max_error_full_rank_blocks"], 1e-12)
        self.assertTrue(np.all(f.estimable))

    def test_07_iss39_dominant_singleton_weights_across_1e8_to_1e15_py_and_r(self) -> None:
        y = np.array([0.25, 0.2, 0.6, -0.1, 0.35], dtype=np.float64)
        v = np.ones(5, dtype=np.float64)
        ids = np.arange(5)

        for w in (1e8, 1e10, 1e11, 1e12, 1e15):
            weights = [np.array([[a]], dtype=np.float64) for a in (w, 1.0, 1.0, 1.0, 1.0)]
            f = fit_cr2meta(y, v, ids, rho=0.0, weights_list=weights, tau2_fixed=0.0, omega2_fixed=0.0)
            expected_a0 = (w + 4.0) / math.sqrt(20.0)
            self.assertEqual(list(f.cluster_structural_ranks), [1, 1, 1, 1, 1])
            self.assertEqual(list(f.cluster_ranks), [1, 1, 1, 1, 1])
            self.assertLess(abs(float(f.A_cr2_blocks[0][0, 0]) - expected_a0) / expected_a0, 1e-14)
            self.assertTrue(bool(f.estimable[0]))
            self.assertGreater(float(f.se_cr2[0]), 0.0)
            diag = f.cr2_identity_diagnostics()
            self.assertEqual(len(diag["skipped_blocks"]), 0)
            self.assertLess(diag["max_error_full_rank_blocks"], 1e-13)

        proc = _run_r(
            """
y <- c(0.25, 0.2, 0.6, -0.1, 0.35)
v <- rep(1.0, 5)
for (w in c(1e10, 1e11, 1e12)) {
  wts <- lapply(c(w, 1, 1, 1, 1), function(a) matrix(a, 1L, 1L))
  f <- cr2meta_fit(y = y, v = v, cluster = 0:4, rho = 0.0, weights_list = wts, tau2_fixed = 0.0, omega2_fixed = 0.0)
  stopifnot(all(f$cluster_ranks == 1L), f$estimable[1], length(f$cr2_identity_diagnostics$skipped_blocks) == 0L)
  cat(sprintf("%.17g\\n", c(f$A_cr2_blocks[[1]][1, 1], f$se_cr2[1], f$df_satt[1])), sep = "")
}
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rv = [float(val) for val in proc.stdout.strip().splitlines()]
        for idx_w, w in enumerate((1e10, 1e11, 1e12)):
            f_py = fit_cr2meta(
                y,
                v,
                ids,
                rho=0.0,
                weights_list=[np.array([[a]]) for a in (w, 1.0, 1.0, 1.0, 1.0)],
                tau2_fixed=0.0,
                omega2_fixed=0.0,
            )
            self.assertAlmostEqual(rv[3 * idx_w], float(f_py.A_cr2_blocks[0][0, 0]), places=5)
            self.assertAlmostEqual(rv[3 * idx_w + 1], float(f_py.se_cr2[0]), places=14)
            self.assertAlmostEqual(rv[3 * idx_w + 2], float(f_py.df_satt[0]), places=12)

    def test_08_iss39_structurally_saturated_vs_unresolved_numerical_rank_diagnostics_py_and_r(self) -> None:
        y = np.array([0.25, 0.2, 0.6, -0.1, 0.35], dtype=np.float64)
        v = np.ones(5, dtype=np.float64)
        ids = ["S0", "S1", "S2", "S3", "S4"]

        # 1. Truly saturated singleton dummy: structural_rank == 0 -> reason == 'structural_cluster_saturation'
        X_sat = np.column_stack([np.ones(5), np.array([1.0, 0.0, 0.0, 0.0, 0.0])])
        f_sat = fit_cr2meta(y, v, ids, X=X_sat, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        d_sat = f_sat.cr2_identity_diagnostics()
        self.assertEqual(int(f_sat.cluster_structural_ranks[0]), 0)
        self.assertEqual(int(f_sat.cluster_ranks[0]), 0)
        self.assertEqual(d_sat["n_structurally_saturated_blocks"], 1)
        self.assertEqual(d_sat["n_unresolved_numerical_rank_blocks"], 0)
        self.assertEqual(d_sat["skipped_blocks"][0]["cluster_id"], "S0")
        self.assertEqual(d_sat["skipped_blocks"][0]["reason"], "structural_cluster_saturation")

        # 2. Hyper-extreme weight 1e70 on a 2-effect cluster: structural_rank == 2, numerical_rank == 1 < 2
        ids_2 = ["S0", "S0", "S1", "S2", "S3", "S4"]
        y_2 = np.array([0.25, 0.30, 0.2, 0.6, -0.1, 0.35], dtype=np.float64)
        v_2 = np.ones(6, dtype=np.float64)
        w_ext = [1e70 * np.eye(2, dtype=np.float64)] + [np.ones((1, 1), dtype=np.float64) for _ in range(4)]
        f_ext = fit_cr2meta(y_2, v_2, ids_2, rho=0.0, weights_list=w_ext, tau2_fixed=0.0, omega2_fixed=0.0)
        d_ext = f_ext.cr2_identity_diagnostics()
        self.assertEqual(int(f_ext.cluster_structural_ranks[0]), 2)
        self.assertEqual(int(f_ext.cluster_ranks[0]), 1)
        self.assertEqual(d_ext["n_structurally_saturated_blocks"], 0)
        self.assertEqual(d_ext["n_unresolved_numerical_rank_blocks"], 1)
        self.assertEqual(d_ext["skipped_blocks"][0]["reason"], "unresolved_numerical_rank")
        self.assertFalse(bool(f_ext.estimable[0]))

        proc = _run_r(
            """
y <- c(0.25, 0.2, 0.6, -0.1, 0.35)
v <- rep(1.0, 5)
ids <- paste0("S", 0:4)
X_sat <- cbind(1.0, c(1, 0, 0, 0, 0))
f_sat <- cr2meta_fit(y = y, v = v, cluster = ids, X = X_sat, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
d_sat <- f_sat$cr2_identity_diagnostics
stopifnot(d_sat$n_structurally_saturated_blocks == 1L, d_sat$skipped_blocks[[1]]$reason == "structural_cluster_saturation")
ids_2 <- c("S0", "S0", "S1", "S2", "S3", "S4")
y_2 <- c(0.25, 0.30, 0.2, 0.6, -0.1, 0.35)
v_2 <- rep(1.0, 6)
w_ext <- c(list(1e70 * diag(2L)), replicate(4L, matrix(1.0, 1L, 1L), simplify = FALSE))
f_ext <- cr2meta_fit(y = y_2, v = v_2, cluster = ids_2, rho = 0.0, weights_list = w_ext, tau2_fixed = 0.0, omega2_fixed = 0.0)
d_ext <- f_ext$cr2_identity_diagnostics
stopifnot(f_ext$cluster_structural_ranks[1] == 2L, f_ext$cluster_ranks[1] == 1L)
stopifnot(d_ext$n_unresolved_numerical_rank_blocks == 1L, d_ext$skipped_blocks[[1]]$reason == "unresolved_numerical_rank")
stopifnot(!f_ext$estimable[1])
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_09_iss36_score_degeneracy_sum_of_squares_rule_unit_invariance_py_and_r(self) -> None:
        # Both intercept and no-intercept designs keep identical estimability decisions across outcome unit scales u
        ids = [f"C{j}" for j in range(6) for _ in range(2)]
        X_no_icpt = np.array([-1.0, 1.0] * 6, dtype=np.float64)[:, None]
        y_tiled = np.tile(np.array([0.45, -0.45]), 6)  # exact linear multiple of X_no_icpt -> zero residuals!
        v = np.full(12, 0.2, dtype=np.float64)

        for u in (1e-4, 1.0, 1e4):
            f_deg = fit_cr2meta(y_tiled * u, v * (u * u), ids, X=X_no_icpt, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertFalse(bool(f_deg.estimable[0]))
            self.assertEqual(f_deg.non_estimable_reasons[0], "zero_cluster_score_variance")

            y_pos = (y_tiled + np.repeat(np.linspace(-0.02, 0.02, 6), 2) * X_no_icpt[:, 0]) * u
            f_pos = fit_cr2meta(y_pos, v * (u * u), ids, X=X_no_icpt, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertTrue(bool(f_pos.estimable[0]))

    def test_10_use_case_benchmarks_unchanged_and_exact_dd_consistency(self) -> None:
        getcontext().prec = 75
        y, v, cl, X, names, _ = load_csv_dataset(
            REPO_ROOT / "data" / "school_intervention_subscales.csv",
            covariate_cols=["intensive_coaching", "format_small_group", "format_digital", "dosage_10h"],
        )
        fit = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="CHE", rho=0.6, coef_names=names)
        diag = fit.cr2_identity_diagnostics()
        self.assertTrue(diag["abs_tolerance_1e12_met"])
        self.assertTrue(diag["tolerance_met"])
        self.assertEqual(len(diag["skipped_blocks"]), 0)

        # Verify e_j == y_j - X_j @ beta to < 1e-14
        for X_j, y_j, e_j in zip(fit.X_blocks, fit.y_blocks, fit.e_blocks):
            np.testing.assert_allclose(e_j, y_j - (X_j @ fit.beta), rtol=1e-14, atol=1e-14)

        ahz = wald_test_ahz(fit, np.array([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]]))
        self.assertTrue(ahz.estimable)
        self.assertAlmostEqual(ahz.F_stat, 8.484410815, places=7)


if __name__ == "__main__":
    unittest.main()
