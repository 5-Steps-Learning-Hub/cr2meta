"""Cross-language parity test suite asserting < 1e-11 agreement between Python and Base R."""

from __future__ import annotations

from pathlib import Path
import math
import subprocess
import sys
import tempfile
from typing import List, Optional
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (
    contrast_test,
    fit_cr2meta,
    load_csv_dataset,
    prediction_interval,
    resolve_rscript,
    rho_sensitivity,
    wald_test_ahz,
    write_csv_rows,
)

R_SOURCE_PATH = (REPO_ROOT / "r" / "cr2meta.R").as_posix()
STRICT_TOL = 1e-11


def _compare_python_and_r(
    y: np.ndarray,
    v: Optional[np.ndarray],
    cluster: List[str],
    X: np.ndarray,
    model: str = "CHE",
    rho: float = 0.6,
    c_contrast: Optional[np.ndarray] = None,
    rhs: float = 0.0,
    C_wald: Optional[np.ndarray] = None,
    d_wald: Optional[np.ndarray] = None,
    x_pred: Optional[np.ndarray] = None,
    sigma_list: Optional[List[np.ndarray]] = None,
    weights_list: Optional[List[np.ndarray]] = None,
) -> float:
    p = X.shape[1]
    coef_names = [f"b{k}" for k in range(p)]
    py_fit = fit_cr2meta(
        y=y,
        v=v,
        cluster=cluster,
        X=X,
        model=model,
        rho=rho,
        add_intercept=False,
        coef_names=coef_names,
        sigma_list=sigma_list,
        weights_list=weights_list,
    )

    if c_contrast is None:
        c_contrast = np.zeros(p, dtype=float)
        c_contrast[-1] = 1.0
    py_ct = contrast_test(py_fit, c=c_contrast, rhs=rhs)

    if C_wald is None:
        C_wald = np.eye(min(p, 2), p, dtype=float)
    if d_wald is None:
        d_wald = np.zeros(C_wald.shape[0], dtype=float)
    py_ahz = wald_test_ahz(py_fit, C=C_wald, d=d_wald)

    if x_pred is None:
        x_pred = np.zeros(p, dtype=float)
        x_pred[0] = 1.0
    py_pi = prediction_interval(py_fit, x_new=x_pred, level=0.95)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        rows = []
        for i in range(len(y)):
            row = {
                "study_id": str(cluster[i]),
                "yi": repr(float(y[i])),
                "vi": "0.0" if v is None else repr(float(v[i])),
            }
            for k in range(p):
                row[f"b{k}"] = repr(float(X[i, k]))
            rows.append(row)
        csv_p = td_path / "data.csv"
        write_csv_rows(rows, csv_p)

        x_cols_r = ",".join(f'"b{k}"' for k in range(p))
        c_r = ",".join(repr(float(val)) for val in c_contrast)
        C_r = ",".join(repr(float(val)) for val in C_wald.reshape(-1))
        d_r = ",".join(repr(float(val)) for val in d_wald)
        xp_r = ",".join(repr(float(val)) for val in x_pred)

        sigma_r_block = "sigma_list <- NULL"
        if sigma_list is not None:
            parts = []
            for S_j in sigma_list:
                s_flat = ",".join(repr(float(val)) for val in S_j.reshape(-1))
                parts.append(f"matrix(c({s_flat}), nrow={S_j.shape[0]}, byrow=TRUE)")
            sigma_r_block = "sigma_list <- list(" + ", ".join(parts) + ")"

        weights_r_block = "weights_list <- NULL"
        if weights_list is not None:
            parts = []
            for W_j in weights_list:
                w_flat = ",".join(repr(float(val)) for val in W_j.reshape(-1))
                parts.append(f"matrix(c({w_flat}), nrow={W_j.shape[0]}, byrow=TRUE)")
            weights_r_block = "weights_list <- list(" + ", ".join(parts) + ")"

        v_expr = "NULL" if v is None else "as.numeric(df$vi)"

        r_code = f"""
source("{R_SOURCE_PATH}")
df <- read.csv("{csv_p.as_posix()}", stringsAsFactors = FALSE)
X_mat <- as.matrix(df[, c({x_cols_r}), drop = FALSE])
storage.mode(X_mat) <- "double"
{sigma_r_block}
{weights_r_block}
fit <- cr2meta_fit(
  y = as.numeric(df$yi),
  v = {v_expr},
  cluster = df$study_id,
  X = X_mat,
  model = "{model}",
  rho = {repr(float(rho))},
  add_intercept = FALSE,
  coef_names = c({x_cols_r}),
  sigma_list = sigma_list,
  weights_list = weights_list
)
ct <- cr2meta_contrast(fit, c({c_r}), rhs = {repr(float(rhs))})
ahz <- cr2meta_wald_ahz(fit, matrix(c({C_r}), nrow = {C_wald.shape[0]}, byrow = TRUE), d_vec = c({d_r}))
pi <- cr2meta_predict(fit, x_new = c({xp_r}), level = 0.95)
reml_ll <- if (is.null(fit$reml_loglik)) 0.0 else fit$reml_loglik
vals <- c(
  fit$tau2, fit$omega2, reml_ll,
  fit$beta,
  as.numeric(fit$vcov_cr2),
  as.numeric(fit$vcov_cr1),
  as.numeric(fit$vcov_cr0),
  as.numeric(fit$vcov_model),
  fit$se_cr2, fit$t_cr2, fit$df_satt, fit$p_cr2, fit$ci_lower_cr2, fit$ci_upper_cr2,
  ct$estimate, ct$se_cr2, ct$t_stat, ct$df_satt, ct$p_value, ct$ci_lower, ct$ci_upper,
  ahz$Q_wald, ahz$F_stat, ahz$wishart_df, ahz$eta_ahz, ahz$p_value,
  pi$predicted_mean, pi$se_mean_cr2, pi$se_pred, pi$df_satt, pi$pi_lower, pi$pi_upper
)
cat(sprintf("%.17g\\n", vals), sep = "")
"""
        r_script = td_path / "parity.R"
        r_script.write_text(r_code, encoding="utf-8")
        out = subprocess.check_output([resolve_rscript(), "--vanilla", str(r_script)], text=True)

    r_vals = np.array([float(line) for line in out.strip().splitlines()], dtype=float)
    py_ll = 0.0 if py_fit.reml_loglik is None else float(py_fit.reml_loglik)
    # Note: R flattens matrices in column-major ('F') order!
    py_vals = np.concatenate(
        [
            np.array([py_fit.tau2, py_fit.omega2, py_ll]),
            py_fit.beta,
            py_fit.vcov_cr2.reshape(-1, order="F"),
            py_fit.vcov_cr1.reshape(-1, order="F"),
            py_fit.vcov_cr0.reshape(-1, order="F"),
            py_fit.vcov_model.reshape(-1, order="F"),
            py_fit.se_cr2,
            py_fit.t_cr2,
            py_fit.df_satt,
            py_fit.p_cr2,
            py_fit.ci_lower_cr2,
            py_fit.ci_upper_cr2,
            np.array([py_ct.estimate, py_ct.se_cr2, py_ct.t_stat, py_ct.df_satt, py_ct.p_value, py_ct.ci_lower, py_ct.ci_upper]),
            np.array([py_ahz.Q_wald, py_ahz.F_stat, py_ahz.wishart_df, py_ahz.eta_ahz, py_ahz.p_value]),
            np.array([py_pi.predicted_mean, py_pi.se_mean_cr2, py_pi.se_pred, py_pi.df_satt, py_pi.pi_lower, py_pi.pi_upper]),
        ]
    )
    if r_vals.shape != py_vals.shape:
        raise AssertionError(f"Shape mismatch between Python ({py_vals.shape}) and Base R ({r_vals.shape}).")
    if not (np.all(np.isfinite(py_vals)) and np.all(np.isfinite(r_vals))):
        raise AssertionError("Unexpected non-finite output encountered in estimable parity comparison.")
    max_diff = float(np.max(np.abs(py_vals - r_vals)))
    if not math.isfinite(max_diff):
        raise AssertionError("Non-finite max_diff in parity check.")
    return max_diff


class TestPythonBaseRParity(unittest.TestCase):
    def test_01_balanced_clusters_che_ce_he(self) -> None:
        rng = np.random.default_rng(3101)
        cluster = [f"S{j:02d}" for j in range(12) for _ in range(3)]
        X = np.column_stack([np.ones(36), rng.normal(0.0, 1.0, size=36)])
        v = rng.uniform(0.03, 0.14, size=36)
        y = 0.4 + 0.25 * X[:, 1] + rng.normal(0.0, 0.35, size=36)
        for mod in ("CHE", "CE", "HE"):
            diff = _compare_python_and_r(y, v, cluster, X, model=mod, rho=0.6)
            self.assertLess(diff, STRICT_TOL, msg=f"Balanced {mod} parity diff={diff}")

    def test_02_unbalanced_clusters_and_singletons(self) -> None:
        rng = np.random.default_rng(3102)
        sizes = [1, 5, 2, 1, 4, 3, 1, 6, 2, 1, 3, 2]
        cluster = [f"U{j:02d}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0, 1, n), rng.uniform(-1, 1, n)])
        v = rng.uniform(0.02, 0.22, size=n)
        y = 0.2 - 0.15 * X[:, 1] + 0.3 * X[:, 2] + rng.normal(0, 0.4, n)
        for mod in ("CHE", "CE", "HE"):
            diff = _compare_python_and_r(y, v, cluster, X, model=mod, rho=0.7)
            self.assertLess(diff, STRICT_TOL, msg=f"Unbalanced {mod} parity diff={diff}")

    def test_03_all_singleton_clusters(self) -> None:
        rng = np.random.default_rng(3103)
        cluster = [f"G{j:02d}" for j in range(15)]
        X = np.column_stack([np.ones(15), rng.normal(0, 1, 15)])
        v = rng.uniform(0.03, 0.15, size=15)
        y = 0.35 + 0.2 * X[:, 1] + rng.normal(0, 0.3, size=15)
        for mod in ("CHE", "CE", "HE"):
            diff = _compare_python_and_r(y, v, cluster, X, model=mod, rho=0.5)
            self.assertLess(diff, STRICT_TOL)

    def test_04_non_inverse_variance_ce_and_custom_weights(self) -> None:
        rng = np.random.default_rng(3104)
        sizes = [3, 2, 4, 1, 3, 2, 4, 3, 2, 1]
        cluster = [f"W{j:02d}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0, 1, n)])
        v = rng.uniform(0.03, 0.20, size=n)
        y = 0.3 + 0.2 * X[:, 1] + rng.normal(0, 0.3, n)
        custom_W = []
        for m in sizes:
            G = rng.normal(0.0, 0.7, size=(m, m))
            custom_W.append(G @ G.T + 0.8 * np.eye(m))

        diff_ce = _compare_python_and_r(y, v, cluster, X, model="CE", rho=0.8)
        diff_cw = _compare_python_and_r(y, v, cluster, X, model="CHE", rho=0.6, weights_list=custom_W)
        self.assertLess(diff_ce, STRICT_TOL)
        self.assertLess(diff_cw, STRICT_TOL)

    def test_05_high_leverage_dummy_moderator_small_df(self) -> None:
        rng = np.random.default_rng(3105)
        sizes = [2, 3, 1, 4, 2, 3, 2, 1, 3, 4, 2, 3, 2, 1, 3, 2]
        cluster = [f"H{j:02d}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        # Only first 2 clusters have high_lev = 1
        high_lev = np.repeat(np.array([1.0, 1.0] + [0.0] * 14), sizes)
        x_cont = rng.normal(0, 1, n)
        X = np.column_stack([np.ones(n), high_lev, x_cont])
        v = rng.uniform(0.04, 0.16, size=n)
        y = 0.25 + 0.45 * high_lev + 0.10 * x_cont + rng.normal(0, 0.28, n)
        diff = _compare_python_and_r(
            y,
            v,
            cluster,
            X,
            model="CHE",
            rho=0.6,
            c_contrast=np.array([0.0, 1.0, 0.0]),
            rhs=0.05,
        )
        self.assertLess(diff, STRICT_TOL)

    def test_06_boundary_tau2_zero_and_omega2_zero(self) -> None:
        # Case A: tau2 = 0, omega2 = 0
        cluster_a = [f"B{j:02d}" for j in range(10) for _ in range(3)]
        y_a = np.array([0.02 + 0.02 * ((-1) ** i) for i in range(30)], dtype=float)
        v_a = np.full(30, 0.35, dtype=float)
        X_a = np.ones((30, 1), dtype=float)
        fit_a = fit_cr2meta(y=y_a, v=v_a, cluster=cluster_a, X=X_a, model="CHE", rho=0.5)
        self.assertEqual(fit_a.tau2, 0.0)
        self.assertEqual(fit_a.omega2, 0.0)
        diff_a = _compare_python_and_r(y_a, v_a, cluster_a, X_a, model="CHE", rho=0.5)
        self.assertLess(diff_a, STRICT_TOL)

        # Case B: tau2 > 0, omega2 = 0
        y_b = np.repeat(np.linspace(-0.7, 0.7, 10), 3)
        v_b = np.full(30, 0.06, dtype=float)
        diff_b = _compare_python_and_r(y_b, v_b, cluster_a, X_a, model="CHE", rho=0.3)
        self.assertLess(diff_b, STRICT_TOL)

        # Case C: tau2 = 0, omega2 > 0 (small non-zero between-cluster spread << within-cluster spread)
        cluster_shift = np.repeat(np.array([0.04 * ((-1) ** j) for j in range(10)], dtype=float), 3)
        within_pat = np.tile(np.array([-0.85, 0.0, 0.85], dtype=float), 10) + cluster_shift
        v_c = np.full(30, 0.03, dtype=float)
        fit_c = fit_cr2meta(y=within_pat, v=v_c, cluster=cluster_a, X=X_a, model="CHE", rho=0.4)
        self.assertEqual(fit_c.tau2, 0.0)
        self.assertGreater(fit_c.omega2, 0.30)
        diff_c = _compare_python_and_r(within_pat, v_c, cluster_a, X_a, model="CHE", rho=0.4)
        self.assertLess(diff_c, STRICT_TOL)

    def test_07_custom_sigma_blocks_parity(self) -> None:
        rng = np.random.default_rng(3107)
        sizes = [2, 4, 1, 3, 2, 3, 1, 4, 2]
        cluster = [f"M{j:02d}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0, 1, n)])
        sigmas = []
        for m in sizes:
            A = rng.normal(0.0, 0.15, size=(m, m))
            sigmas.append(A @ A.T + 0.05 * np.eye(m))
        y = 0.3 - 0.2 * X[:, 1] + rng.normal(0, 0.3, n)
        for mod in ("CHE", "CE"):
            diff = _compare_python_and_r(y, None, cluster, X, model=mod, sigma_list=sigmas)
            self.assertLess(diff, STRICT_TOL)

    def test_08_q3_joint_ahz_f_test_and_linear_contrasts(self) -> None:
        rng = np.random.default_rng(3108)
        sizes = [3, 2, 4, 1, 3, 5, 2, 3, 4, 1, 3, 2, 4, 2, 3, 2]
        cluster = [f"Q{j:02d}" for j, m in enumerate(sizes) for _ in range(m)]
        n = len(cluster)
        X = np.column_stack([np.ones(n), rng.normal(0, 1, (n, 4))])
        v = rng.uniform(0.03, 0.17, size=n)
        y = X @ np.array([0.3, 0.2, -0.15, 0.1, 0.25]) + rng.normal(0, 0.3, n)

        C_q3 = np.array(
            [
                [0.0, 1.0, -0.5, 0.0, 0.0],
                [0.0, 0.0, 1.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 0.5, 1.0],
            ],
            dtype=float,
        )
        d_q3 = np.array([0.05, -0.02, 0.10], dtype=float)
        c_single = np.array([1.0, 0.5, -0.5, 0.2, -0.3], dtype=float)
        x_pred = np.array([1.0, 0.4, -0.2, 0.8, 0.0], dtype=float)

        for mod in ("CHE", "CE", "HE"):
            diff = _compare_python_and_r(
                y=y,
                v=v,
                cluster=cluster,
                X=X,
                model=mod,
                rho=0.65,
                c_contrast=c_single,
                rhs=0.15,
                C_wald=C_q3,
                d_wald=d_q3,
                x_pred=x_pred,
            )
            self.assertLess(diff, STRICT_TOL, msg=f"q=3 AHZ {mod} parity diff={diff}")

    def test_09_rho_sensitivity_grid_parity(self) -> None:
        rng = np.random.default_rng(3109)
        cluster = [f"R{j:02d}" for j in range(10) for _ in range((j % 3) + 1)]
        n = len(cluster)
        x = rng.normal(0, 1, n)
        v = rng.uniform(0.04, 0.15, size=n)
        y = 0.25 + 0.2 * x + rng.normal(0, 0.3, n)
        rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]

        py_prof = rho_sensitivity(
            y=y, v=v, cluster=cluster, X=x, add_intercept=True, rhos=rhos, model="CHE"
        )
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "sens_in.csv"
            rows = [
                {"study_id": cluster[i], "yi": repr(float(y[i])), "vi": repr(float(v[i])), "x1": repr(float(x[i]))}
                for i in range(n)
            ]
            write_csv_rows(rows, csv_p)
            r_script = Path(td) / "sens.R"
            r_script.write_text(
                f"""
source("{R_SOURCE_PATH}")
df <- read.csv("{csv_p.as_posix()}", stringsAsFactors = FALSE)
prof <- cr2meta_sensitivity(df$yi, df$vi, df$study_id, X = df$x1, add_intercept = TRUE, model = "CHE")
vals <- unlist(lapply(prof, function(item) c(item$fit$tau2, item$fit$omega2, item$fit$beta, item$fit$se_cr2, item$fit$df_satt, item$prediction_interval$pi_lower, item$prediction_interval$pi_upper)))
cat(sprintf("%.17g\\n", vals), sep = "")
""",
                encoding="utf-8",
            )
            out = subprocess.check_output([resolve_rscript(), "--vanilla", str(r_script)], text=True)

        r_vals = np.array([float(line) for line in out.strip().splitlines()], dtype=float)
        py_list = []
        for item in py_prof:
            b0 = item["coefficients"]["intercept"]
            b1 = item["coefficients"]["x1"]
            py_list.extend(
                [
                    item["tau2"],
                    item["omega2"],
                    b0["estimate"],
                    b1["estimate"],
                    b0["se_cr2"],
                    b1["se_cr2"],
                    b0["df_satt"],
                    b1["df_satt"],
                    item["pi_lower"],
                    item["pi_upper"],
                ]
            )
        max_diff = float(np.max(np.abs(np.array(py_list) - r_vals)))
        self.assertLess(max_diff, STRICT_TOL)

    def test_10_use_case_1_and_use_case_2_full_parity(self) -> None:
        uc1_csv = REPO_ROOT / "data" / "clinical_rct_multiendpoint.csv"
        y1, v1, cl1, X1, _, _ = load_csv_dataset(
            uc1_csv, covariate_cols=["is_biomarker", "followup_months_c", "active_control"]
        )
        C1 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        self.assertLess(_compare_python_and_r(y1, v1, cl1, X1, model="CHE", rho=0.6, C_wald=C1), STRICT_TOL)

        uc2_csv = REPO_ROOT / "data" / "school_intervention_subscales.csv"
        y2, v2, cl2, X2, _, _ = load_csv_dataset(
            uc2_csv,
            covariate_cols=["intensive_coaching", "format_small_group", "format_digital", "dosage_10h"],
        )
        C2 = np.array([[0, 0, 1, 0, 0], [0, 0, 0, 1, 0]], dtype=float)
        self.assertLess(_compare_python_and_r(y2, v2, cl2, X2, model="CHE", rho=0.6, C_wald=C2), STRICT_TOL)


if __name__ == "__main__":
    unittest.main()
