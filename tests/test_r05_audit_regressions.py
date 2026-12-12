"""Regression and cross-language parity tests for R04 audit findings (ISS-02, ISS-15, ISS-34, ISS-39..ISS-43)."""

from __future__ import annotations

from decimal import Decimal, getcontext
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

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
    resolve_rscript,
    rho_sensitivity,
    wald_test_ahz,
)
from cr2meta.cli import main as cli_main  # noqa: E402
from cr2meta.core import _partition_clusters, _reml_objective_and_derivs  # noqa: E402
import cr2meta.inference as cr2_inf  # noqa: E402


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


def _dec_mat(arr: np.ndarray) -> list[list[Decimal]]:
    a2 = np.asarray(arr, dtype=np.float64)
    return [[Decimal.from_float(float(v)) for v in row] for row in a2]


def _dec_t(m: list[list[Decimal]]) -> list[list[Decimal]]:
    return [list(col) for col in zip(*m)]


def _dec_mul(a: list[list[Decimal]], b: list[list[Decimal]]) -> list[list[Decimal]]:
    bt = _dec_t(b)
    return [[sum(x * y for x, y in zip(ra, cb)) for cb in bt] for ra in a]


def _dec_sub(a: list[list[Decimal]], b: list[list[Decimal]]) -> list[list[Decimal]]:
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def _dec_eye(n: int) -> list[list[Decimal]]:
    return [[Decimal(1) if r == c else Decimal(0) for c in range(n)] for r in range(n)]


def _dec_inv(a: list[list[Decimal]]) -> list[list[Decimal]]:
    n = len(a)
    aug = [row[:] + eye_row[:] for row, eye_row in zip(a, _dec_eye(n))]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [vr - fac * vc for vr, vc in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


class TestR05AuditRegressions(unittest.TestCase):
    """Comprehensive Python + Base R regression suite for all R04 audit findings."""

    def test_01_iss02_disjoint_and_rotated_multiscale_ahz_2df_py_and_r(self) -> None:
        X = np.array(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            dtype=np.float64,
        )
        v = np.ones(6, dtype=np.float64)
        ids = np.arange(1, 7)
        C_id = np.eye(2, dtype=np.float64)
        C_rot = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)

        for exp_d in (0, 19, 20, 22, 35):
            delta = 2.0 ** (-exp_d)
            y = np.array([1.0, 2.0, 0.0, delta, 2.0 * delta, 0.0], dtype=np.float64)
            fit = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertTrue(np.all(fit.estimable))
            for C_test in (C_id, C_rot):
                ahz = wald_test_ahz(fit, C_test)
                self.assertTrue(ahz.estimable, msg=f"Failed estimability at exp_d={exp_d}")
                self.assertAlmostEqual(ahz.Q_wald, 6.0, places=12)
                self.assertAlmostEqual(ahz.wishart_df, 3.0, places=12)
                self.assertAlmostEqual(ahz.eta_ahz, 2.0, places=12)
                self.assertAlmostEqual(ahz.F_stat, 2.0, places=12)
                self.assertAlmostEqual(ahz.p_value, 1.0 / 3.0, places=12)

        # Singular control delta = 0 must still return zero_cluster_score_variance
        fit_zero = fit_cr2meta(
            np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            v,
            ids,
            X,
            model="CHE",
            rho=0.0,
            tau2_fixed=0.0,
            omega2_fixed=0.0,
        )
        ahz_zero = wald_test_ahz(fit_zero, C_id)
        self.assertFalse(ahz_zero.estimable)
        self.assertEqual(ahz_zero.non_estimable_reason, "zero_cluster_score_variance")

        proc = _run_r(
            """
X <- cbind(c(1, 1, 1, 0, 0, 0), c(0, 0, 0, 1, 1, 1))
v <- rep(1.0, 6L)
ids <- 1:6
C_rot <- matrix(c(1.0, 1.0, 1.0, -1.0), nrow = 2L, byrow = TRUE)
for (ed in c(0L, 19L, 20L, 22L, 35L)) {
  dlt <- 2.0^(-ed)
  y <- c(1.0, 2.0, 0.0, dlt, 2.0 * dlt, 0.0)
  f <- cr2meta_fit(y, v, ids, X, model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
  for (Cm in list(diag(2L), C_rot)) {
    z <- cr2meta_wald_ahz(f, Cm)
    stopifnot(z$estimable, abs(z$Q_wald - 6.0) < 1e-12, abs(z$eta_ahz - 2.0) < 1e-12,
              abs(z$F_stat - 2.0) < 1e-12, abs(z$p_value - (1.0 / 3.0)) < 1e-12)
  }
}
fz <- cr2meta_fit(c(1.0, 2.0, 0.0, 0.0, 0.0, 0.0), v, ids, X, model = "CHE", rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
zz <- cr2meta_wald_ahz(fz, diag(2L))
stopifnot(!zz$estimable, identical(zz$non_estimable_reason, "zero_cluster_score_variance"))
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_02_iss34_seed381_mult48000_1ulp_polish_and_neighbor_diagnostic_py_and_r(self) -> None:
        getcontext().prec = 75
        rng = np.random.default_rng(381)
        ms = [3, 2, 1, 4, 2]
        n = sum(ms)
        ids = np.repeat(np.arange(len(ms)), ms)
        X = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = rng.normal(size=n)
        wl, ph = [], []
        for j, m in enumerate(ms):
            a = rng.normal(size=(m, m))
            wl.append((a @ a.T / m + np.eye(m)) * (48000.0 if j == 0 else 1.0))
            a = rng.normal(size=(m, m))
            ph.append(a @ a.T / m + np.eye(m))

        fit = fit_cr2meta(y, None, ids, X, sigma_list=ph, weights_list=wl, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        A0_polished = fit.A_cr2_blocks[0].copy()
        self.assertGreater(float(np.min(np.linalg.eigvalsh(A0_polished))), 0.99)
        diag = fit.cr2_identity_diagnostics()
        self.assertTrue(diag["tolerance_met"])
        self.assertLess(diag["max_error_full_rank_blocks"], 1e-12)
        self.assertNotIn("exceeds_binary64_1e12_support", diag)
        self.assertNotIn("binary64_rounding_floor_max", diag)
        self.assertGreater(diag["condition_error_scale_max"], 0.0)

        # Verify against independent 75-digit Decimal oracle B_0
        Xd = _dec_mat(X)
        Wd = _dec_mat(block_diag(*wl))
        Phd = _dec_mat(block_diag(*ph))
        Md = _dec_inv(_dec_mul(_dec_mul(_dec_t(Xd), Wd), Xd))
        ImH = _dec_sub(_dec_eye(n), _dec_mul(_dec_mul(_dec_mul(Xd, Md), _dec_t(Xd)), Wd))
        Bd = _dec_mul(_dec_mul(ImH, Phd), _dec_t(ImH))
        B0_d = [row[:3] for row in Bd[:3]]
        A0_d = _dec_mat(A0_polished)
        Ph0_d = _dec_mat(ph[0])
        diff0 = _dec_sub(_dec_mul(_dec_mul(A0_d, B0_d), _dec_t(A0_d)), Ph0_d)
        oracle_err0 = float(max(abs(v_el) for row in diff0 for v_el in row))
        self.assertLess(oracle_err0, 1e-12)
        self.assertAlmostEqual(diag["max_error_full_rank_blocks"], oracle_err0, delta=1e-15)

        # Construct the exact 5-entry -1 ULP unpolished symmetric neighbor (ISS-34 witness: 1.584258e-12 > 1e-12)
        A0_perturbed = A0_polished.copy()
        for r_i, c_i in ((0, 0), (0, 2), (1, 1), (1, 2), (2, 2)):
            v_dn = float(np.nextafter(A0_perturbed[r_i, c_i], -np.inf))
            A0_perturbed[r_i, c_i] = v_dn
            A0_perturbed[c_i, r_i] = v_dn
        fit.A_cr2_blocks[0] = A0_perturbed
        diag_pert = fit.cr2_identity_diagnostics()
        self.assertAlmostEqual(diag_pert["max_error_full_rank_blocks"], 1.5842582176475873e-12, delta=1e-17)
        self.assertGreater(diag_pert["max_error_full_rank_blocks"], 1e-12)
        self.assertFalse(diag_pert["tolerance_met"])
        fit.A_cr2_blocks[0] = A0_polished
        self.assertTrue(fit.cr2_identity_diagnostics()["tolerance_met"])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            np.savetxt(td_p / "d.csv", np.column_stack([ids, X, y]), fmt="%.17g", delimiter=",", header="id,icpt,x,y", comments="")
            np.savetxt(td_p / "w.csv", block_diag(*wl), fmt="%.17g", delimiter=",")
            np.savetxt(td_p / "p.csv", block_diag(*ph), fmt="%.17g", delimiter=",")
            np.savetxt(td_p / "a_pert.csv", A0_perturbed, fmt="%.17g", delimiter=",")
            proc = _run_r(
                f"""
d <- read.csv("{(td_p / 'd.csv').as_posix()}")
W <- as.matrix(read.csv("{(td_p / 'w.csv').as_posix()}", header = FALSE))
P <- as.matrix(read.csv("{(td_p / 'p.csv').as_posix()}", header = FALSE))
A_pert <- as.matrix(read.csv("{(td_p / 'a_pert.csv').as_posix()}", header = FALSE))
offs <- c(0L, 3L, 5L, 6L, 10L, 12L)
wl <- lapply(1:5, function(i) W[(offs[i]+1L):offs[i+1L], (offs[i]+1L):offs[i+1L], drop = FALSE])
ph <- lapply(1:5, function(i) P[(offs[i]+1L):offs[i+1L], (offs[i]+1L):offs[i+1L], drop = FALSE])
f <- cr2meta_fit(y = d$y, v = NULL, cluster = d$id, X = as.matrix(d[, c("icpt", "x")]),
                 sigma_list = ph, weights_list = wl, rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
dg1 <- cr2meta_identity_diagnostics(f)
stopifnot(dg1$tolerance_met, dg1$max_error_full_rank_blocks < 1e-12,
          is.null(dg1$exceeds_binary64_1e12_support), is.null(dg1$binary64_rounding_floor_max))
A_good <- f$A_cr2_blocks[[1L]]
f$A_cr2_blocks[[1L]] <- A_pert
dg2 <- cr2meta_identity_diagnostics(f)
stopifnot(!dg2$tolerance_met, dg2$max_error_full_rank_blocks > 1e-12)
f$A_cr2_blocks[[1L]] <- A_good
stopifnot(cr2meta_identity_diagnostics(f)$tolerance_met)
cat(sprintf("%.17g\\n", c(as.numeric(A_good), dg1$max_error_full_rank_blocks)), sep = "")
"""
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            r_vals = [float(x) for x in proc.stdout.strip().splitlines()]
            r_A0 = np.array(r_vals[:9], dtype=np.float64).reshape((3, 3), order="F")
            self.assertLess(float(np.max(np.abs(r_A0 - A0_polished))), 1e-11)
            self.assertAlmostEqual(r_vals[9], diag["max_error_full_rank_blocks"], places=15)

    def test_03_iss39_moderator_origin_shift_structural_rank_and_saturated_controls_py_and_r(self) -> None:
        ids = np.arange(6)
        v = np.ones(6, dtype=np.float64)
        y = np.array([0.5, -2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)

        for exp_k in (25, 32, 35, 40, 43):
            delta = 2.0 ** (-exp_k)
            x_unc = np.r_[2.0, 1.0 + delta * np.arange(-2, 3)]
            x_cen = x_unc - 1.0
            f_u = fit_cr2meta(y, v, ids, np.column_stack([np.ones(6), x_unc]), rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            f_c = fit_cr2meta(y, v, ids, np.column_stack([np.ones(6), x_cen]), rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertEqual(f_u.cluster_structural_ranks.tolist(), [1, 1, 1, 1, 1, 1])
            self.assertEqual(f_c.cluster_structural_ranks.tolist(), [1, 1, 1, 1, 1, 1])
            self.assertTrue(np.all(f_u.estimable))
            self.assertTrue(np.all(f_c.estimable))
            rel_a0 = abs(float(f_u.A_cr2_blocks[0][0, 0] - f_c.A_cr2_blocks[0][0, 0])) / float(f_c.A_cr2_blocks[0][0, 0])
            self.assertLess(rel_a0, 1e-12)
            self.assertAlmostEqual(float(f_u.se_cr2[1]), float(f_c.se_cr2[1]), places=12)
            if exp_k == 35:
                self.assertAlmostEqual(float(f_u.A_cr2_blocks[0][0, 0]), 10865503305.035673, delta=1e-4)
                self.assertAlmostEqual(float(f_u.se_cr2[1]), 3.2403703491567764, places=13)
                self.assertAlmostEqual(float(f_u.vcov_cr2[1, 1]), 10.49999999969441, places=11)

        # Truly saturated controls (including p = 3) must remain structurally saturated (rank 0)
        for x_sat in ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]):
            f_s = fit_cr2meta(y, v, ids, np.column_stack([np.ones(6), x_sat]), rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertEqual(int(f_s.cluster_structural_ranks[0]), 0)
            self.assertFalse(bool(f_s.estimable[1]))
            self.assertEqual(f_s.non_estimable_reasons[1], "rank_deficient_cluster_subspace")

        X_p3_sat = np.column_stack([np.ones(6), [2.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, -1.0, 2.0, -2.0, 0.0]])
        f_p3 = fit_cr2meta(y, v, ids, X_p3_sat, rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
        self.assertEqual(int(f_p3.cluster_structural_ranks[0]), 0)
        self.assertFalse(bool(f_p3.estimable[1]))
        self.assertTrue(bool(f_p3.estimable[2]))

        proc = _run_r(
            """
ids <- 1:6
v <- rep(1.0, 6L)
y <- c(0.5, -2.0, -1.0, 0.0, 1.0, 2.0)
for (ek in c(25L, 35L, 43L)) {
  dlt <- 2.0^(-ek)
  xu <- c(2.0, 1.0 + dlt * (-2:2))
  fu <- cr2meta_fit(y, v, ids, cbind(1.0, xu), rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
  fc <- cr2meta_fit(y, v, ids, cbind(1.0, xu - 1.0), rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
  stopifnot(identical(fu$cluster_structural_ranks, rep(1L, 6L)), all(fu$estimable),
            abs(fu$se_cr2[2L] - fc$se_cr2[2L]) < 1e-12)
  if (ek == 35L) {
    stopifnot(abs(fu$se_cr2[2L] - 3.2403703491567764) < 1e-13)
  }
}
fs <- cr2meta_fit(y, v, ids, cbind(1.0, c(2, 1, 1, 1, 1, 1), c(0, 1, -1, 2, -2, 0)), rho = 0.0, tau2_fixed = 0.0, omega2_fixed = 0.0)
stopifnot(fs$cluster_structural_ranks[1L] == 0L, !fs$estimable[2L], fs$estimable[3L])
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_04_iss40_exact_outcome_origin_translations_che_ce_he_py_and_r(self) -> None:
        rng = np.random.default_rng(443)
        ids = np.repeat(np.arange(9), 3)
        x = rng.integers(-6, 7, len(ids)) / 4.0
        v = np.tile([0.0625, 0.125, 0.1875], 9)
        y = (np.repeat(rng.integers(-20, 21, 9), 3) + rng.integers(-8, 9, len(ids))) / 8.0 + 0.25 * x
        X = np.column_stack([np.ones(len(x)), x])

        for mdl in ("CHE", "CE", "HE"):
            rho_val = 0.0 if mdl == "HE" else 0.6
            f0 = fit_cr2meta(y, v, ids, X, model=mdl, rho=rho_val)
            self.assertTrue(f0.converged)
            for p_off in (20, 30, 38, 46):
                off = float(2**p_off)
                yy = y + off
                self.assertTrue(np.array_equal(yy - off, y))
                fs = fit_cr2meta(yy, v, ids, X, model=mdl, rho=rho_val)
                self.assertTrue(fs.converged)
                self.assertAlmostEqual(fs.tau2, f0.tau2, places=13)
                self.assertAlmostEqual(fs.omega2, f0.omega2, places=13)
                self.assertAlmostEqual(float(fs.beta[1]), float(f0.beta[1]), places=13)
                self.assertAlmostEqual(float(fs.se_cr2[1]), float(f0.se_cr2[1]), places=13)
                self.assertAlmostEqual(float(fs.df_satt[1]), float(f0.df_satt[1]), places=12)
                if mdl == "CHE":
                    assert fs.reml_loglik is not None and f0.reml_loglik is not None
                    self.assertAlmostEqual(fs.reml_loglik, f0.reml_loglik, places=12)

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "loc.csv"
            np.savetxt(csv_p, np.column_stack([ids, x, y, v]), fmt="%.17g", delimiter=",", header="id,x,y,v", comments="")
            proc = _run_r(
                f"""
d <- read.csv("{csv_p.as_posix()}")
X <- cbind(1.0, d$x)
for (mdl in c("CHE", "CE", "HE")) {{
  rh <- if (mdl == "HE") 0.0 else 0.6
  f0 <- cr2meta_fit(d$y, d$v, d$id, X, model = mdl, rho = rh)
  stopifnot(f0$converged)
  for (po in c(20L, 30L, 38L, 46L)) {{
    off <- 2.0^po
    yy <- d$y + off
    stopifnot(identical(yy - off, d$y))
    fs <- cr2meta_fit(yy, d$v, d$id, X, model = mdl, rho = rh)
    stopifnot(fs$converged, abs(fs$tau2 - f0$tau2) < 1e-13, abs(fs$omega2 - f0$omega2) < 1e-13,
              abs(fs$beta[2L] - f0$beta[2L]) < 1e-13, abs(fs$se_cr2[2L] - f0$se_cr2[2L]) < 1e-13)
    if (mdl == "CHE") stopifnot(abs(fs$reml_loglik - f0$reml_loglik) < 1e-12)
  }}
}}
cat("OK\\n")
"""
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_05_iss41_ill_conditioned_moderator_encoding_and_scaled_contrast_py_and_r(self) -> None:
        ids = np.repeat(np.arange(6), 3)
        z = np.tile([-1.0, 0.0, 1.0], 6)
        u_study = np.array([-0.6, 0.3, -0.2, 0.8, -0.4, 0.1], dtype=np.float64)
        e_within = np.array(
            [0.2, -0.1, -0.1, -0.3, 0.1, 0.2, 0.4, -0.2, -0.2, -0.1, 0.3, -0.2, 0.2, 0.0, -0.2, -0.4, 0.1, 0.3],
            dtype=np.float64,
        )
        y = 0.5 + 0.25 * z + np.repeat(u_study, 3) + e_within
        v = np.ones(18, dtype=np.float64)
        Z = np.column_stack([np.ones(18), z])

        for mdl in ("CHE", "CE", "HE"):
            rho_val = 0.0 if mdl == "HE" else 0.4
            free_flags = (False, True) if mdl == "CHE" else (True,)
            for free in free_flags:
                kw = {} if free else {"tau2_fixed": 0.0, "omega2_fixed": 0.0}
                f_ref = fit_cr2meta(y, v, ids, Z, model=mdl, rho=rho_val, **kw)
                c_ref = contrast_test(f_ref, [0.0, 1.0])
                for pw in (12, 20, 23, 26):
                    eps = 2.0 ** (-pw)
                    Xp = np.column_stack([np.ones(18), 1.0 + eps * z])
                    f_rec = fit_cr2meta(y, v, ids, Xp, model=mdl, rho=rho_val, **kw)
                    self.assertTrue(f_rec.converged)
                    self.assertTrue(np.all(f_rec.estimable))
                    self.assertAlmostEqual(f_rec.tau2, f_ref.tau2, places=13)
                    self.assertAlmostEqual(f_rec.omega2, f_ref.omega2, places=13)
                    self.assertAlmostEqual(float(f_rec.se_cr2[1]) * eps, float(f_ref.se_cr2[1]), places=13)
                    self.assertAlmostEqual(float(f_rec.df_satt[1]), float(f_ref.df_satt[1]), places=12)

                    c_scaled = contrast_test(f_rec, [0.0, eps])
                    self.assertTrue(c_scaled.estimable)
                    self.assertAlmostEqual(c_scaled.se_cr2, c_ref.se_cr2, places=13)
                    self.assertAlmostEqual(c_scaled.t_stat, c_ref.t_stat, places=12)
                    self.assertAlmostEqual(c_scaled.df_satt, c_ref.df_satt, places=12)

                    P_dir = cr2_inf.compute_p_matrix_single(
                        np.array([0.0, 1.0]),
                        f_rec.M_bread,
                        f_rec.K_phi,
                        f_rec.X_blocks,
                        f_rec.W_blocks,
                        f_rec.Phi_half_blocks,
                        f_rec.A_cr2_blocks,
                        f_rec.H_comp_blocks,
                        f_rec.G_score_own_blocks,
                    )
                    rel_p = abs(float(np.trace(P_dir)) - float(f_rec.vcov_model[1, 1])) / float(f_rec.vcov_model[1, 1])
                    self.assertLess(rel_p, 1e-13)
                    if mdl == "CHE":
                        assert f_rec.reml_loglik is not None and f_ref.reml_loglik is not None
                        self.assertAlmostEqual(f_rec.reml_loglik - f_ref.reml_loglik, -math.log(eps), places=11)

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "cond.csv"
            np.savetxt(csv_p, np.column_stack([ids, z, y, v]), fmt="%.17g", delimiter=",", header="id,z,y,v", comments="")
            proc = _run_r(
                f"""
d <- read.csv("{csv_p.as_posix()}")
Z <- cbind(1.0, d$z)
for (mdl in c("CHE", "CE", "HE")) {{
  rh <- if (mdl == "HE") 0.0 else 0.4
  fb <- cr2meta_fit(d$y, d$v, d$id, Z, model = mdl, rho = rh)
  cb <- cr2meta_contrast(fb, c(0.0, 1.0))
  for (pw in c(20L, 23L, 26L)) {{
    eps <- 2.0^(-pw)
    Xp <- cbind(1.0, 1.0 + eps * d$z)
    fp <- cr2meta_fit(d$y, d$v, d$id, Xp, model = mdl, rho = rh)
    cp <- cr2meta_contrast(fp, c(0.0, eps))
    P <- cr2meta_p_matrix_single(c(0.0, 1.0), fp$M_bread, fp$K_phi, fp$X_blocks, fp$W_blocks,
                                 fp$Phi_half_blocks, fp$A_cr2_blocks, fp$H_comp_blocks, fp$G_score_own_blocks)
    stopifnot(fp$converged, all(fp$estimable), cp$estimable,
              abs(fp$tau2 - fb$tau2) < 1e-13, abs(fp$omega2 - fb$omega2) < 1e-13,
              abs(fp$se_cr2[2L] * eps - fb$se_cr2[2L]) < 1e-13,
              abs(cp$se_cr2 - cb$se_cr2) < 1e-13,
              abs(sum(diag(P)) - fp$vcov_model[2L, 2L]) / fp$vcov_model[2L, 2L] < 1e-13)
    if (mdl == "CHE") stopifnot(abs((fp$reml_loglik - fb$reml_loglik) + log(eps)) < 1e-11)
  }}
}}
cat("OK\\n")
"""
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_06_iss42_boundary_projected_kkt_criterion_zero_outcomes_py_and_r(self) -> None:
        ids = np.repeat(np.arange(5), 2)
        y = np.zeros(10, dtype=np.float64)
        v = np.ones(10, dtype=np.float64)
        X = np.ones((10, 1), dtype=np.float64)

        blocks, _, _ = _partition_clusters(y, v, ids, X, False, None, 0.0, None)
        _, raw_score, _, _ = _reml_objective_and_derivs(0.0, 0.0, blocks, 10, 1, True, True)
        assert raw_score is not None
        self.assertAlmostEqual(float(raw_score[0]), -4.0, places=13)
        self.assertAlmostEqual(float(raw_score[1]), -4.5, places=13)

        fit = fit_cr2meta(y, v, ids, X, model="CHE", rho=0.0)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.tau2, 0.0)
        self.assertEqual(fit.omega2, 0.0)
        self.assertEqual(fit.reml_max_projected_score, 0.0)

        proc = _run_r(
            """
ids <- rep(1:5, each = 2L)
y <- rep(0.0, 10L)
v <- rep(1.0, 10L)
X <- matrix(1.0, nrow = 10L, ncol = 1L)
f <- cr2meta_fit(y, v, ids, X, model = "CHE", rho = 0.0)
stopifnot(f$converged, f$tau2 == 0.0, f$omega2 == 0.0, f$reml_max_projected_score == 0.0)
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_07_iss43_he_correlation_semantics_and_sensitivity_validation_py_r_and_cli(self) -> None:
        ids = np.repeat(np.arange(6), 2)
        v = np.tile([0.2, 0.5], 6)
        y = np.array([0.1, 0.4, -0.2, 0.3, 0.5, 0.2, -0.1, 0.0, 0.3, 0.6, -0.3, 0.1], dtype=np.float64)
        X = np.ones((12, 1), dtype=np.float64)
        sig_diag = [np.diag([0.2, 0.5]) for _ in range(6)]

        f_vec = fit_cr2meta(y, v, ids, X, model="HE", rho=0.6)
        f_mat = fit_cr2meta(y, None, ids, X, model="HE", rho=0.6, sigma_list=sig_diag)
        self.assertEqual(f_vec.rho, 0.0)
        self.assertEqual(f_mat.rho, 0.0)
        self.assertEqual(f_mat.to_dict()["rho"], 0.0)
        self.assertAlmostEqual(f_vec.tau2, f_mat.tau2, places=14)
        self.assertAlmostEqual(f_vec.omega2, f_mat.omega2, places=14)

        prof_he = rho_sensitivity(y, v, ids, X, model="HE")
        self.assertEqual(len(prof_he), 1)
        self.assertEqual(prof_he[0]["rho"], 0.0)

        with self.assertRaises(ValueError):
            rho_sensitivity(y, v, ids, X, rhos=[0.0, 0.6, 0.99], model="HE")
        with self.assertRaises(ValueError):
            rho_sensitivity(y, v, ids, X, rhos=[0.0, 2.0], model="CHE")
        with self.assertRaises(ValueError):
            fit_cr2meta(y, v, ids, X, model="CHE", rho=2.0)
        with self.assertRaises(ValueError):
            fit_cr2meta(y, v, ids, X, model="CHE", rho=1.0)

        prof_che = rho_sensitivity(y, v, ids, X, rhos=[0.0, 0.5, 0.9], model="CHE")
        self.assertEqual([r["rho"] for r in prof_che], [0.0, 0.5, 0.9])

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "he_cli.csv"
            with csv_p.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write("study_id,yi,vi\n")
                for sid, yv, vv in zip(ids, y, v):
                    fh.write(f"S{sid},{yv:.17g},{vv:.17g}\n")

            json_out_p = Path(td) / "he_sens.json"
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = cli_main(["sensitivity", str(csv_p), "--model", "HE", "--json-out", str(json_out_p)])
            self.assertEqual(rc_ok, 0)
            parsed_he = json.loads(json_out_p.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed_he), 1)
            self.assertEqual(parsed_he[0]["rho"], 0.0)

            for bad_args in (
                ["sensitivity", str(csv_p), "--model", "HE", "--rhos", "0.0,0.6,0.99"],
                ["sensitivity", str(csv_p), "--model", "CHE", "--rhos", "0.0,2.0"],
                ["fit", str(csv_p), "--model", "CHE", "--rho", "2.0"],
            ):
                err_buf = io.StringIO()
                out_buf = io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    with self.assertRaises((ValueError, SystemExit)) as cm:
                        cli_main(bad_args)
                if isinstance(cm.exception, SystemExit):
                    self.assertNotEqual(cm.exception.code, 0)

        proc = _run_r(
            """
ids <- rep(1:6, each = 2L)
v <- rep(c(0.2, 0.5), 6L)
y <- c(0.1, 0.4, -0.2, 0.3, 0.5, 0.2, -0.1, 0.0, 0.3, 0.6, -0.3, 0.1)
X <- matrix(1.0, nrow = 12L, ncol = 1L)
sig_diag <- replicate(6L, diag(c(0.2, 0.5)), simplify = FALSE)
fv <- cr2meta_fit(y, v, ids, X, model = "HE", rho = 0.6)
fm <- cr2meta_fit(y, NULL, ids, X, model = "HE", rho = 0.6, sigma_list = sig_diag)
stopifnot(fv$rho == 0.0, fm$rho == 0.0, abs(fv$tau2 - fm$tau2) < 1e-14)
ph <- cr2meta_sensitivity(y, v, ids, X, model = "HE")
stopifnot(length(ph) == 1L, ph[[1L]]$rho == 0.0)
e1 <- tryCatch({ cr2meta_sensitivity(y, v, ids, X, rhos = c(0.0, 0.6), model = "HE"); FALSE }, error = function(e) TRUE)
e2 <- tryCatch({ cr2meta_fit(y, v, ids, X, model = "CHE", rho = 2.0); FALSE }, error = function(e) TRUE)
stopifnot(e1, e2)
pc <- cr2meta_sensitivity(y, v, ids, X, rhos = c(0.0, 0.5, 0.9), model = "CHE")
stopifnot(length(pc) == 3L, identical(vapply(pc, function(z) z$rho, numeric(1L)), c(0.0, 0.5, 0.9)))
cat("OK\\n")
"""
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
