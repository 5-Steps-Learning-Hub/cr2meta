"""Regression tests for R13 verification findings (numeric cluster IDs, extreme unit scaling, B039, Table 1, CFF sync)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from cr2meta import (
    compute_p_matrix_single,
    compute_satterthwaite_df_single,
    contrast_test,
    fit_cr2meta,
    prediction_interval,
    resolve_rscript,
    wald_test_ahz,
)

REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
R_SCRIPT_FILE = REPO_DIR / "r" / "cr2meta.R"
_HAS_PYTHON_DOCX = importlib.util.find_spec("docx") is not None


def _run_r_json(r_code: str) -> dict[str, object]:
    rscript = resolve_rscript()
    with tempfile.TemporaryDirectory() as td:
        script_path = Path(td) / "r13_snippet.R"
        with open(script_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(r_code)
        proc = subprocess.run(
            [rscript, "--vanilla", str(script_path)],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise AssertionError(f"Base R execution failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise AssertionError("Base R execution produced empty stdout.")
    return json.loads(lines[-1])


class TestR13AuditRegressions(unittest.TestCase):
    """Verify numeric study IDs, regressor/outcome unit equivariance, relative trace criterion, and Table 1/CFF sync."""

    def test_01_iss71_numeric_cluster_ids_adjacent_floats_signed_zero_and_parity(self) -> None:
        """ISS-71: Numeric study IDs group by IEEE-754 numeric equality (+0 == -0; 1.25 != nextafter(1.25, 2))."""
        y = np.array([-4.0, -3.0, 2.0, 3.0, -1.0, 0.0, 2.0, 5.0, 0.0, 3.0], dtype=np.float64)
        v = np.ones(10, dtype=np.float64)

        fit_ctrl = fit_cr2meta(
            y=y,
            v=v,
            cluster=["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"],
            model="CHE",
            rho=0.0,
            tau2_fixed=0.0,
            omega2_fixed=0.0,
        )
        self.assertEqual(fit_ctrl.n_clusters, 5)

        c_adj = [1.25, 1.25, float(np.nextafter(1.25, 2.0)), float(np.nextafter(1.25, 2.0)), 2.5, 2.5, 3.5, 3.5, 4.5, 4.5]
        c_zero = [0.0, -0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
        b60 = float(2**60)
        b60_next = float(np.nextafter(b60, math.inf))
        c_hi = [b60, b60, b60_next, b60_next, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
        c_lead_str = ["01", "01", "1", "1", "02", "02", "2", "2", "3", "3"]

        for label, cl_vec in (("adjacent", c_adj), ("signed_zero", c_zero), ("high_exp", c_hi), ("leading_zero_str", c_lead_str)):
            fit_py = fit_cr2meta(y=y, v=v, cluster=cl_vec, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0)
            self.assertEqual(fit_py.n_clusters, 5, msg=f"Cluster count mismatch on {label}")
            self.assertEqual(float(fit_py.beta[0]), float(fit_ctrl.beta[0]), msg=f"Beta mismatch on {label}")
            self.assertAlmostEqual(float(fit_py.se_cr2[0]), float(fit_ctrl.se_cr2[0]), places=15, msg=f"SE mismatch on {label}")
            self.assertAlmostEqual(float(fit_py.df_satt[0]), float(fit_ctrl.df_satt[0]), places=14, msg=f"df mismatch on {label}")

        # Named sigma_list with distinct adjacent numeric IDs in Python
        sig_map_py = {cid: np.eye(2, dtype=np.float64) for cid in [1.25, float(np.nextafter(1.25, 2.0)), 2.5, 3.5, 4.5]}
        fit_sig_py = fit_cr2meta(
            y=y, v=v, cluster=c_adj, sigma_list=sig_map_py, model="CHE", rho=None, tau2_fixed=0.0, omega2_fixed=0.0
        )
        self.assertEqual(fit_sig_py.n_clusters, 5)
        self.assertAlmostEqual(float(fit_sig_py.se_cr2[0]), float(fit_ctrl.se_cr2[0]), places=15)

        r_src = R_SCRIPT_FILE.as_posix()
        r_payload = _run_r_json(
            f"""
            options(warn = 2)
            source("{r_src}")
            y <- c(-4, -3, 2, 3, -1, 0, 2, 5, 0, 3)
            v <- rep(1, 10)
            b60 <- 2^60
            b60_next <- b60 + 256
            cases <- list(
              ctrl = rep(letters[1:5], each = 2),
              adj = rep(c(1.25, 1.25 + .Machine$double.eps, 2.5, 3.5, 4.5), each = 2),
              zero = c(+0.0, -0.0, 1, 1, 2, 2, 3, 3, 4, 4),
              hi = rep(c(b60, b60_next, 2, 3, 4), each = 2),
              lead = rep(c("01", "1", "02", "2", "3"), each = 2)
            )
            parts <- character(0)
            for (nm in names(cases)) {{
              f <- cr2meta_fit(y = y, v = v, cluster = cases[[nm]], model = "CHE", rho = 0, tau2_fixed = 0, omega2_fixed = 0)
              stopifnot(anyDuplicated(f$cluster_ids) == 0L)
              parts <- c(parts, sprintf('"%s":[%d,%.17g,%.17g,%.17g]', nm, f$n_clusters, f$beta[1], f$se_cr2[1], f$df_satt[1]))
            }}
            sig_adj <- stats::setNames(replicate(5, diag(2), simplify = FALSE), unique(vapply(c(1.25, 1.25 + .Machine$double.eps, 2.5, 3.5, 4.5), function(u) {{
              s <- as.character(u); if (as.numeric(s) == u) s else sprintf("%.17g", u)
            }}, character(1))))
            fs <- cr2meta_fit(y = y, v = v, cluster = cases$adj, sigma_list = sig_adj, model = "CHE", rho = NULL, tau2_fixed = 0, omega2_fixed = 0)
            parts <- c(parts, sprintf('"sig_adj":[%d,%.17g,%.17g,%.17g]', fs$n_clusters, fs$beta[1], fs$se_cr2[1], fs$df_satt[1]))
            cat(paste0("{{", paste(parts, collapse = ","), "}}\\n"))
            """
        )
        for key in ("ctrl", "adj", "zero", "hi", "lead", "sig_adj"):
            vals = r_payload[key]
            assert isinstance(vals, list)
            self.assertEqual(int(vals[0]), 5, msg=f"R cluster count mismatch on {key}")
            self.assertAlmostEqual(float(vals[1]), float(fit_ctrl.beta[0]), delta=1e-13, msg=f"R beta mismatch on {key}")
            self.assertAlmostEqual(float(vals[2]), float(fit_ctrl.se_cr2[0]), delta=1e-13, msg=f"R SE mismatch on {key}")
            self.assertAlmostEqual(float(vals[3]), float(fit_ctrl.df_satt[0]), delta=1e-13, msg=f"R df mismatch on {key}")

    def test_02_iss72_regressor_unit_scaling_extreme_powers_and_rank_controls(self) -> None:
        """ISS-72: Extreme regressor scales (2^-1050..2^900) preserve equivariance without overflow/underflow warnings."""
        y = (2.0**-200) * np.array([1.0, 2.0, 4.0, 2.0, 0.0, 3.0, 5.0, 1.0, 3.0, 7.0], dtype=np.float64)
        v = np.full(10, 2.0**-400, dtype=np.float64)
        g = np.repeat(np.arange(5), 2)

        ref = fit_cr2meta(
            y=y,
            v=v,
            cluster=g,
            X=np.ones((10, 1), dtype=np.float64),
            add_intercept=False,
            model="CHE",
            rho=0.0,
            tau2_fixed=0.0,
            omega2_fixed=0.0,
        )
        powers = (-1050, -1022, -540, -500, 0, 500, 512, 520)
        py_rows: dict[int, tuple[float, float, float, float]] = {}
        for pw in powers:
            scale = math.ldexp(1.0, pw)
            X_pw = np.full((10, 1), scale, dtype=np.float64)
            fit_pw = fit_cr2meta(
                y=y, v=v, cluster=g, X=X_pw, add_intercept=False, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0
            )
            self.assertTrue(bool(fit_pw.estimable[0]), msg=f"Unexpected non-estimability at power={pw}")
            beta_back = math.ldexp(float(fit_pw.beta[0]), pw)
            se_back = math.ldexp(float(fit_pw.se_cr2[0]), pw)
            se_cr0_back = math.ldexp(float(fit_pw.se_cr0[0]), pw)
            self.assertAlmostEqual(beta_back, float(ref.beta[0]), delta=1e-14 * abs(float(ref.beta[0])))
            self.assertAlmostEqual(se_back, float(ref.se_cr2[0]), delta=1e-14 * abs(float(ref.se_cr2[0])))
            self.assertAlmostEqual(se_cr0_back, float(ref.se_cr0[0]), delta=1e-14 * abs(float(ref.se_cr0[0])))
            self.assertAlmostEqual(float(fit_pw.t_cr2[0]), float(ref.t_cr2[0]), delta=1e-13)
            self.assertAlmostEqual(float(fit_pw.df_satt[0]), float(ref.df_satt[0]), delta=1e-13)
            df_direct = compute_satterthwaite_df_single(
                np.array([1.0]),
                fit_pw.M_bread,
                fit_pw.K_phi,
                fit_pw.X_blocks,
                fit_pw.W_blocks,
                fit_pw.Phi_half_blocks,
                fit_pw.A_cr2_blocks,
                fit_pw.H_comp_blocks,
            )
            self.assertAlmostEqual(df_direct, float(ref.df_satt[0]), delta=1e-13)
            py_rows[pw] = (float(fit_pw.beta[0]), float(fit_pw.se_cr2[0]), float(fit_pw.t_cr2[0]), float(fit_pw.df_satt[0]))

        # Mixed multiscale 2-column design [2^520, 2^-540 * mod] with contrast, q=2 AHZ, and prediction interval
        mod_raw = np.array([-2.0, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 2.0, -0.5, 1.5], dtype=np.float64)
        X_base2 = np.column_stack([np.ones(10, dtype=np.float64), mod_raw])
        X_mix2 = np.column_stack([np.full(10, math.ldexp(1.0, 520)), mod_raw * math.ldexp(1.0, -540)])
        fit_b2 = fit_cr2meta(y=y, v=v, cluster=g, X=X_base2, add_intercept=False, model="CHE", rho=0.4)
        fit_m2 = fit_cr2meta(y=y, v=v, cluster=g, X=X_mix2, add_intercept=False, model="CHE", rho=0.4)
        self.assertAlmostEqual(math.ldexp(float(fit_m2.beta[0]), 520), float(fit_b2.beta[0]), delta=1e-13 * abs(float(fit_b2.beta[0])))
        self.assertAlmostEqual(math.ldexp(float(fit_m2.beta[1]), -540), float(fit_b2.beta[1]), delta=1e-13 * abs(float(fit_b2.beta[1])))
        self.assertAlmostEqual(float(fit_m2.df_satt[0]), float(fit_b2.df_satt[0]), delta=1e-12)
        self.assertAlmostEqual(float(fit_m2.df_satt[1]), float(fit_b2.df_satt[1]), delta=1e-12)
        ahz_b2 = wald_test_ahz(fit_b2, C=np.eye(2))
        ahz_m2 = wald_test_ahz(fit_m2, C=np.eye(2))
        self.assertAlmostEqual(float(ahz_m2.F_stat), float(ahz_b2.F_stat), delta=1e-11 * max(1.0, float(ahz_b2.F_stat)))
        self.assertAlmostEqual(float(ahz_m2.eta_ahz), float(ahz_b2.eta_ahz), delta=1e-12)
        pi_b2 = prediction_interval(fit_b2, x_new=[1.0, 0.5])
        pi_m2 = prediction_interval(fit_m2, x_new=[math.ldexp(1.0, 520), 0.5 * math.ldexp(1.0, -540)])
        self.assertAlmostEqual(float(pi_m2.pi_lower), float(pi_b2.pi_lower), delta=1e-13 * abs(float(pi_b2.pi_lower)))
        self.assertAlmostEqual(float(pi_m2.pi_upper), float(pi_b2.pi_upper), delta=1e-13 * abs(float(pi_b2.pi_upper)))

        # Negative controls: genuinely zero and collinear extreme-scale columns still raise ValueError
        with self.assertRaisesRegex(ValueError, "identically zero column"):
            fit_cr2meta(y=y, v=v, cluster=g, X=np.zeros((10, 1)), add_intercept=False)
        X_collinear = np.column_stack([np.full(10, math.ldexp(1.0, -540)), np.full(10, 3.0 * math.ldexp(1.0, -540))])
        with self.assertRaisesRegex(ValueError, "rank-deficient"):
            fit_cr2meta(y=y, v=v, cluster=g, X=X_collinear, add_intercept=False)

        r_src = R_SCRIPT_FILE.as_posix()
        r_payload = _run_r_json(
            f"""
            options(warn = 2)
            source("{r_src}")
            y <- (2^(-200)) * c(1, 2, 4, 2, 0, 3, 5, 1, 3, 7)
            v <- rep(2^(-400), 10)
            g <- rep(0:4, each = 2)
            pws <- c(-1050L, -1022L, -540L, -500L, 0L, 500L, 512L, 520L)
            parts <- character(0)
            for (pw in pws) {{
              sc <- if (pw < -1000L) (2^(-1000L)) * (2^(pw + 1000L)) else 2^pw
              f <- cr2meta_fit(y = y, v = v, cluster = g, X = matrix(sc, 10, 1), add_intercept = FALSE, model = "CHE", rho = 0, tau2_fixed = 0, omega2_fixed = 0)
              parts <- c(parts, sprintf('"%d":["%s","%s",%.17g,%.17g]', pw, sprintf("%a", f$beta[1]), sprintf("%a", f$se_cr2[1]), f$t_cr2[1], f$df_satt[1]))
            }}
            mod_raw <- c(-2, -1, -1, 0, 0, 1, 1, 2, -0.5, 1.5)
            Xm <- cbind(rep(2^520, 10), mod_raw * (2^(-540)))
            fm <- cr2meta_fit(y = y, v = v, cluster = g, X = Xm, add_intercept = FALSE, model = "CHE", rho = 0.4)
            am <- cr2meta_wald_ahz(fm, diag(2))
            pm <- cr2meta_predict(fm, x_new = c(2^520, 0.5 * (2^(-540))))
            z_err <- tryCatch({{ cr2meta_fit(y = y, v = v, cluster = g, X = matrix(0, 10, 1), add_intercept = FALSE); FALSE }}, error = function(e) TRUE)
            c_err <- tryCatch({{ cr2meta_fit(y = y, v = v, cluster = g, X = cbind(rep(2^(-540), 10), rep(3 * 2^(-540), 10)), add_intercept = FALSE); FALSE }}, error = function(e) TRUE)
            stopifnot(z_err && c_err)
            parts <- c(parts, sprintf('"mix_ahz":[%.17g,%.17g,"%.17e","%.17e"]', am$F_stat, am$eta_ahz, pm$pi_lower, pm$pi_upper))
            cat(paste0("{{", paste(parts, collapse = ","), "}}\\n"))
            """
        )
        for pw in powers:
            r_vals = r_payload[str(pw)]
            assert isinstance(r_vals, list)
            r_beta = float.fromhex(str(r_vals[0]))
            r_se = float.fromhex(str(r_vals[1]))
            py_beta, py_se, py_t, py_df = py_rows[pw]
            self.assertAlmostEqual(r_beta, py_beta, delta=1e-13 * max(abs(py_beta), 1e-320), msg=f"R beta parity at pw={pw}")
            self.assertAlmostEqual(r_se, py_se, delta=1e-13 * max(abs(py_se), 1e-320), msg=f"R SE parity at pw={pw}")
            self.assertAlmostEqual(float(r_vals[2]), py_t, delta=1e-12)
            self.assertAlmostEqual(float(r_vals[3]), py_df, delta=1e-12)
        mix_r = r_payload["mix_ahz"]
        assert isinstance(mix_r, list)
        self.assertAlmostEqual(float(mix_r[0]), float(ahz_m2.F_stat), delta=1e-11 * max(1.0, float(ahz_m2.F_stat)))
        self.assertAlmostEqual(float(mix_r[1]), float(ahz_m2.eta_ahz), delta=1e-12)
        self.assertAlmostEqual(float(mix_r[2]), float(pi_m2.pi_lower), delta=1e-12 * abs(float(pi_m2.pi_lower)))
        self.assertAlmostEqual(float(mix_r[3]), float(pi_m2.pi_upper), delta=1e-12 * abs(float(pi_m2.pi_upper)))

    def test_03_iss73_outcome_and_variance_unit_scaling_parity(self) -> None:
        """ISS-73: Outcome/variance unit rescaling (y -> 2^k y, v -> 2^{2k} v) is invariant across k in [-280, 280]."""
        base_y = np.array([1.0, 2.0, 4.0, 2.0, 0.0, 3.0, 5.0, 1.0, 3.0, 7.0], dtype=np.float64)
        base_v = np.array([0.8, 1.2, 1.0, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4, 1.0], dtype=np.float64)
        cl = np.repeat(np.arange(5), 2)
        mod = np.array([-1.0, 1.0, -0.5, 0.5, -1.5, 1.5, 0.0, 1.0, -0.5, 0.5], dtype=np.float64)
        X = np.column_stack([np.ones(10, dtype=np.float64), mod])

        exponents = (-280, -200, 0, 200, 260, 280)
        for model_name in ("CHE", "CE", "HE"):
            rho_arg = 0.0 if model_name == "HE" else 0.5
            ref_fit = fit_cr2meta(y=base_y, v=base_v, cluster=cl, X=X, model=model_name, rho=rho_arg)
            ref_ct = contrast_test(ref_fit, [1.0, -0.5])
            ref_ahz = wald_test_ahz(ref_fit, C=np.eye(2))
            ref_pi = prediction_interval(ref_fit, x_new=[1.0, 0.5])

            for k in exponents:
                s = math.ldexp(1.0, k)
                s2 = math.ldexp(1.0, 2 * k)
                fit_k = fit_cr2meta(y=s * base_y, v=s2 * base_v, cluster=cl, X=X, model=model_name, rho=rho_arg)
                self.assertTrue(np.all(fit_k.estimable), msg=f"{model_name} non-estimable at k={k}")
                np.testing.assert_allclose(fit_k.beta / s, ref_fit.beta, rtol=1e-12, atol=0.0)
                np.testing.assert_allclose(fit_k.se_cr2 / s, ref_fit.se_cr2, rtol=1e-12, atol=0.0)
                np.testing.assert_allclose(fit_k.df_satt, ref_fit.df_satt, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(fit_k.t_cr2, ref_fit.t_cr2, rtol=1e-12, atol=1e-12)

                ct_k = contrast_test(fit_k, [1.0, -0.5])
                self.assertTrue(ct_k.estimable)
                self.assertAlmostEqual(ct_k.estimate / s, ref_ct.estimate, delta=1e-12 * abs(ref_ct.estimate))
                self.assertAlmostEqual(ct_k.se_cr2 / s, ref_ct.se_cr2, delta=1e-12 * abs(ref_ct.se_cr2))
                self.assertAlmostEqual(ct_k.df_satt, ref_ct.df_satt, delta=1e-12)

                ahz_k = wald_test_ahz(fit_k, C=np.eye(2))
                self.assertTrue(ahz_k.estimable)
                self.assertAlmostEqual(ahz_k.F_stat, ref_ahz.F_stat, delta=1e-11 * max(1.0, ref_ahz.F_stat))
                self.assertAlmostEqual(ahz_k.eta_ahz, ref_ahz.eta_ahz, delta=1e-12)

                pi_k = prediction_interval(fit_k, x_new=[1.0, 0.5])
                self.assertTrue(pi_k.estimable)
                self.assertAlmostEqual(pi_k.pi_lower / s, ref_pi.pi_lower, delta=1e-12 * max(1.0, abs(ref_pi.pi_lower)))
                self.assertAlmostEqual(pi_k.pi_upper / s, ref_pi.pi_upper, delta=1e-12 * max(1.0, abs(ref_pi.pi_upper)))

                P_k = compute_p_matrix_single(
                    np.array([1.0, -0.5]),
                    fit_k.M_bread,
                    fit_k.K_phi,
                    fit_k.X_blocks,
                    fit_k.W_blocks,
                    fit_k.Phi_half_blocks,
                    fit_k.A_cr2_blocks,
                    fit_k.H_comp_blocks,
                    fit_k.G_score_own_blocks,
                )
                self.assertTrue(np.all(np.isfinite(P_k)))
                df_k = compute_satterthwaite_df_single(
                    np.array([1.0, -0.5]),
                    fit_k.M_bread,
                    fit_k.K_phi,
                    fit_k.X_blocks,
                    fit_k.W_blocks,
                    fit_k.Phi_half_blocks,
                    fit_k.A_cr2_blocks,
                    fit_k.H_comp_blocks,
                )
                self.assertAlmostEqual(df_k, ref_ct.df_satt, delta=1e-12)

        r_src = R_SCRIPT_FILE.as_posix()
        r_payload = _run_r_json(
            f"""
            options(warn = 2)
            source("{r_src}")
            base_y <- c(1, 2, 4, 2, 0, 3, 5, 1, 3, 7)
            base_v <- c(0.8, 1.2, 1.0, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4, 1.0)
            cl <- rep(0:4, each = 2)
            X <- cbind(1, c(-1, 1, -0.5, 0.5, -1.5, 1.5, 0, 1, -0.5, 0.5))
            ks <- c(-280L, -200L, 0L, 200L, 260L, 280L)
            parts <- character(0)
            for (k in ks) {{
              s <- 2^k
              s2 <- 2^(2L * k)
              fk <- cr2meta_fit(y = s * base_y, v = s2 * base_v, cluster = cl, X = X, model = "CHE", rho = 0.5)
              ak <- cr2meta_wald_ahz(fk, diag(2))
              pk <- cr2meta_predict(fk, x_new = c(1, 0.5))
              dk <- cr2meta_satterthwaite_df_single(c(1, -0.5), fk$M_bread, fk$K_phi, fk$X_blocks, fk$W_blocks, fk$Phi_half_blocks, fk$A_cr2_blocks, fk$H_comp_blocks)
              stopifnot(all(fk$estimable) && isTRUE(ak$estimable) && isTRUE(pk$estimable))
              parts <- c(parts, sprintf('"%d":[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g]', k, fk$beta[1] / s, fk$se_cr2[1] / s, fk$df_satt[1], ak$F_stat, ak$eta_ahz, pk$pi_upper / s, dk))
            }}
            cat(paste0("{{", paste(parts, collapse = ","), "}}\\n"))
            """
        )
        ref_che = fit_cr2meta(y=base_y, v=base_v, cluster=cl, X=X, model="CHE", rho=0.5)
        ref_che_ahz = wald_test_ahz(ref_che, C=np.eye(2))
        ref_che_pi = prediction_interval(ref_che, x_new=[1.0, 0.5])
        ref_che_ct = contrast_test(ref_che, [1.0, -0.5])
        for k in exponents:
            rv = r_payload[str(k)]
            assert isinstance(rv, list)
            self.assertAlmostEqual(float(rv[0]), float(ref_che.beta[0]), delta=1e-12)
            self.assertAlmostEqual(float(rv[1]), float(ref_che.se_cr2[0]), delta=1e-12)
            self.assertAlmostEqual(float(rv[2]), float(ref_che.df_satt[0]), delta=1e-12)
            self.assertAlmostEqual(float(rv[3]), float(ref_che_ahz.F_stat), delta=1e-11 * max(1.0, float(ref_che_ahz.F_stat)))
            self.assertAlmostEqual(float(rv[4]), float(ref_che_ahz.eta_ahz), delta=1e-12)
            self.assertAlmostEqual(float(rv[5]), float(ref_che_pi.pi_upper), delta=1e-12)
            self.assertAlmostEqual(float(rv[6]), float(ref_che_ct.df_satt), delta=1e-12)

    def test_04_iss74_relative_trace_estimability_witness_and_manuscript_b039(self) -> None:
        """ISS-74: Saturated v = 2^-80 group indicator fails positivity/relative trace check and matches manuscript B039."""
        groups = np.arange(6)
        X = np.column_stack([(groups == 0).astype(np.float64), (groups != 0).astype(np.float64)])
        y = np.array([5.0, 1.0, 2.0, 1.5, 2.5, 0.5], dtype=np.float64)
        v = np.full(6, 2.0**-80, dtype=np.float64)

        fit_py = fit_cr2meta(
            y=y, v=v, cluster=groups, X=X, add_intercept=False, model="CHE", rho=0.0, tau2_fixed=0.0, omega2_fixed=0.0
        )
        self.assertFalse(bool(fit_py.estimable[0]))
        self.assertTrue(bool(fit_py.estimable[1]))
        self.assertEqual(fit_py.non_estimable_reasons[0], "rank_deficient_cluster_subspace")
        self.assertLess(float(fit_py.vcov_model[0, 0]), 1e-8)

        r_src = R_SCRIPT_FILE.as_posix()
        r_res = _run_r_json(
            f"""
            options(warn = 2)
            source("{r_src}")
            groups <- 0:5
            X <- cbind(as.numeric(groups == 0), as.numeric(groups != 0))
            y <- c(5.0, 1.0, 2.0, 1.5, 2.5, 0.5)
            v <- rep(2^(-80), 6)
            f <- cr2meta_fit(y = y, v = v, cluster = groups, X = X, add_intercept = FALSE, model = "CHE", rho = 0, tau2_fixed = 0, omega2_fixed = 0)
            cat(sprintf('{{"est":[%s,%s],"reason0":"%s"}}', tolower(f$estimable[1]), tolower(f$estimable[2]), f$non_estimable_reasons[1]), "\\n")
            """
        )
        self.assertEqual(r_res["est"], [False, True])
        self.assertEqual(r_res["reason0"], "rank_deficient_cluster_subspace")

        docx_p = PROJECT_DIR / "manuscript" / "Kuznetsov_2026_cr2meta_F1000Research_Manuscript.docx"
        if _HAS_PYTHON_DOCX and docx_p.is_file():
            import docx

            doc = docx.Document(str(docx_p))
            full_txt = "\n".join(p.text for p in doc.paragraphs)
            self.assertNotIn("within 1e-8", full_txt)
            self.assertIn("vc > 0, tr(Pc) > 0, tr(Pc2) > 0, and |tr(Pc) - vc| / vc ≤ 10−8", full_txt)
            self.assertIn("rank_deficient_cluster_subspace", full_txt)

    def test_05_iss75_and_iss19_table1_low_df_comparators_and_citation_cff_sync(self) -> None:
        """ISS-75 & ISS-19: CITATION.cff / DATA_LICENSE.txt activation wording and Table 1 low-df cells match comparators."""
        cff_txt = (REPO_DIR / "CITATION.cff").read_text(encoding="utf-8")
        data_lic_txt = (REPO_DIR / "DATA_LICENSE.txt").read_text(encoding="utf-8")
        self.assertIn("activated immediately prior to journal submission", cff_txt)
        self.assertNotIn("upon article publication", cff_txt)
        self.assertIn("activated immediately prior to journal submission", data_lic_txt)
        self.assertNotIn("upon article publication", data_lic_txt)

        docx_p = PROJECT_DIR / "manuscript" / "Kuznetsov_2026_cr2meta_F1000Research_Manuscript.docx"
        if _HAS_PYTHON_DOCX and docx_p.is_file():
            import docx

            doc = docx.Document(str(docx_p))
            intro_txt = "\n".join(p.text for p in doc.paragraphs)
            self.assertIn("without a built-in df < 4 flag", intro_txt)
            self.assertIn("general df < 4 printout note", intro_txt)
            t1_rows = [[cell.text.strip() for cell in row.cells] for row in doc.tables[0].rows]
            t1_map = {row[0]: row for row in t1_rows[1:]}
            low_df_row = t1_map["Satterthwaite df + df<4 flag"]
            self.assertEqual(low_df_row[1], "Score-map df + per-coef flag")
            self.assertEqual(low_df_row[2], "clubSandwich df; no df<4 flag")
            self.assertEqual(low_df_row[3], "Satterthwaite df; general note")
            self.assertEqual(low_df_row[4], "Univariate df + df<4 warning")
            self.assertEqual(low_df_row[5], "Not implemented")


if __name__ == "__main__":
    unittest.main()
