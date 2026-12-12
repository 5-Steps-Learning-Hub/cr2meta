"""Execute simulated Use Case 1 and Use Case 2 in Python and Base R, verify parity, and export outputs."""

from __future__ import annotations

import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (
    contrast_test,
    fit_cr2meta,
    flatten_sensitivity_rows,
    load_csv_dataset,
    prediction_interval,
    resolve_rscript,
    rho_sensitivity,
    wald_test_ahz,
    write_csv_rows,
    write_json,
)


def _get_r_version(rscript_exe: str) -> str:
    proc = subprocess.run([rscript_exe, "--version"], capture_output=True, text=True, check=False)
    combined = ((proc.stdout or "") + " " + (proc.stderr or "")).strip()
    return combined.splitlines()[0] if combined else "unknown"


def _get_runtime_environment(r_ver: str) -> Dict[str, str]:
    """Capture complete host OS, CPU architecture, Python/NumPy/SciPy, and Base R versions (ISS-15)."""
    sys_name = platform.system() or "UnknownOS"
    machine = platform.machine() or "unknown_arch"
    return {
        "platform_system": sys_name,
        "platform_machine": machine,
        "platform_label": f"{sys_name} {machine}",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "python_stack_label": (
            f"Python {platform.python_version()} / NumPy {np.__version__} / SciPy {scipy.__version__}"
        ),
        "r_runtime_version": r_ver,
    }


def verify_parity_arrays(
    py_vals: np.ndarray,
    r_vals: np.ndarray,
    py_est_mask: np.ndarray,
    r_est_mask: np.ndarray,
    tol: float = 1e-11,
    context: str = "",
    field_est_indices: Optional[np.ndarray] = None,
    py_reasons: Optional[Sequence[Optional[str]]] = None,
    r_reasons: Optional[Sequence[Optional[str]]] = None,
) -> float:
    """Field-mapped, NaN-safe, estimability-aware Python-vs-R parity comparator (ISS-24).

    - Always requires exact agreement on `estimable` boolean masks and `non_estimable_reasons`.
    - When `field_est_indices` is provided (`-1` = always finite structural parameter; `>= 0` = index into
      `py_est_mask`), fields governed by an `estimable == True` flag MUST be finite and agree within `tol`,
      whereas fields governed by an `estimable == False` flag MUST have identical finiteness/missingness
      (`NaN` vs finite) in Python and Base R and agree within `tol` on any defined finite entries (such as
      point estimates or `se_cr2 = 0.0`).
    - When `field_est_indices` is omitted, all compared fields must be finite and agree within `tol`.
    """
    py_arr = np.asarray(py_vals, dtype=np.float64).reshape(-1)
    r_arr = np.asarray(r_vals, dtype=np.float64).reshape(-1)
    py_mask = np.asarray(py_est_mask, dtype=bool).reshape(-1)
    r_mask = np.asarray(r_est_mask, dtype=bool).reshape(-1)

    if py_mask.shape != r_mask.shape or not np.array_equal(py_mask, r_mask):
        raise AssertionError(f"Estimability mask mismatch on {context}: py={py_mask} vs r={r_mask}")
    if py_reasons is not None and r_reasons is not None:
        norm_py_r = [None if (x is None or x == "" or x == "NA") else str(x) for x in py_reasons]
        norm_r_r = [None if (x is None or x == "" or x == "NA") else str(x) for x in r_reasons]
        if norm_py_r != norm_r_r:
            raise AssertionError(f"Non-estimable reason mismatch on {context}: py={norm_py_r} vs r={norm_r_r}")

    if py_arr.shape != r_arr.shape or py_arr.size == 0:
        raise AssertionError(f"Parity vector shape mismatch on {context}: py={py_arr.shape} vs r={r_arr.shape}")

    if field_est_indices is None:
        if not (np.all(np.isfinite(py_arr)) and np.all(np.isfinite(r_arr))):
            raise AssertionError(f"Non-finite values in parity vector on {context}.")
        max_diff = float(np.max(np.abs(py_arr - r_arr)))
        if not math.isfinite(max_diff) or not (max_diff < tol):
            raise AssertionError(f"Python-R parity failed on {context}: max_diff={max_diff} (tol={tol})")
        return max_diff

    f_idx = np.asarray(field_est_indices, dtype=np.int64).reshape(-1)
    if f_idx.shape != py_arr.shape:
        raise AssertionError(f"field_est_indices shape {f_idx.shape} != py_vals shape {py_arr.shape} on {context}.")

    max_diff = 0.0
    for i in range(py_arr.size):
        pv = float(py_arr[i])
        rv = float(r_arr[i])
        p_fin = math.isfinite(pv)
        r_fin = math.isfinite(rv)
        g_idx = int(f_idx[i])
        must_be_finite = True if g_idx < 0 else bool(py_mask[g_idx])

        if must_be_finite:
            if not (p_fin and r_fin):
                raise AssertionError(
                    f"Non-finite value at estimable field index {i} on {context}: py={pv}, r={rv}"
                )
            diff = abs(pv - rv)
            if diff >= tol:
                raise AssertionError(
                    f"Python-R parity failed at field {i} on {context}: |{pv} - {rv}| = {diff} >= {tol}"
                )
            if diff > max_diff:
                max_diff = diff
        else:
            if p_fin != r_fin:
                raise AssertionError(
                    f"Missingness mismatch at non-estimable field {i} on {context}: py={pv}, r={rv}"
                )
            if p_fin and r_fin:
                diff = abs(pv - rv)
                if diff >= tol:
                    raise AssertionError(
                        f"Python-R parity failed on defined non-estimable field {i} ({context}): {diff} >= {tol}"
                    )
                if diff > max_diff:
                    max_diff = diff

    return max_diff


def _verify_r_parity_on_csv(
    rscript_exe: str,
    csv_path: Path,
    covs: List[str],
    model: str,
    rho: float,
    C_mat: np.ndarray,
    x_pred: List[float],
) -> float:
    y, v, cluster, X, names, _ = load_csv_dataset(csv_path, covariate_cols=covs)
    py_fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model=model, rho=rho, coef_names=names)
    py_ahz = wald_test_ahz(py_fit, C=C_mat)
    py_pi = prediction_interval(py_fit, x_new=x_pred)

    cov_r = "character(0)" if not covs else "c(" + ",".join(f'"{c}"' for c in covs) + ")"
    c_flat = ",".join(repr(float(val)) for val in C_mat.reshape(-1))
    x_flat = ",".join(repr(float(val)) for val in x_pred)
    r_src = (REPO_ROOT / "r" / "cr2meta.R").as_posix()

    r_code = f"""
source("{r_src}")
fit <- cr2meta_from_csv("{csv_path.as_posix()}", covariate_cols = {cov_r}, model = "{model}", rho = {rho})
C_mat <- matrix(c({c_flat}), nrow = {C_mat.shape[0]}, byrow = TRUE)
ahz <- cr2meta_wald_ahz(fit, C_mat)
pred_int <- cr2meta_predict(fit, x_new = c({x_flat}))
reml_ll <- if (is.null(fit$reml_loglik)) 0.0 else fit$reml_loglik
est_flags <- as.integer(c(fit$estimable, ahz$estimable, pred_int$estimable))
reasons <- c(fit$non_estimable_reasons, ahz$non_estimable_reason, pred_int$non_estimable_reason)
reasons_str <- ifelse(is.na(reasons), "NA", reasons)
cat("EST:", paste(est_flags, collapse = ","), "\\n", sep = "")
cat("RSN:", paste(reasons_str, collapse = ","), "\\n", sep = "")
vals <- c(
  fit$tau2, fit$omega2, reml_ll,
  fit$beta, fit$se_model, fit$se_cr0, fit$se_cr1, fit$se_cr2,
  fit$t_cr2, fit$df_satt, fit$p_cr2, fit$ci_lower_cr2, fit$ci_upper_cr2,
  ahz$Q_wald, ahz$F_stat, ahz$wishart_df, ahz$eta_ahz, ahz$p_value,
  pred_int$predicted_mean, pred_int$se_pred, pred_int$df_satt, pred_int$pi_lower, pred_int$pi_upper
)
cat(sprintf("%.17g\\n", vals), sep = "")
"""
    with tempfile.TemporaryDirectory() as td:
        r_file = Path(td) / "verify_uc.R"
        r_file.write_text(r_code, encoding="utf-8")
        out = subprocess.check_output([rscript_exe, "--vanilla", str(r_file)], text=True)

    lines = out.strip().splitlines()
    if len(lines) < 3 or not lines[0].startswith("EST:") or not lines[1].startswith("RSN:"):
        raise AssertionError(f"Malformed R parity output on {csv_path.name}")
    r_est_mask = np.array([int(tok) == 1 for tok in lines[0][4:].split(",")], dtype=bool)
    r_reasons = [None if tok == "NA" else tok for tok in lines[1][4:].split(",")]
    r_vals = np.array([float(line) for line in lines[2:]], dtype=np.float64)

    p = py_fit.n_params
    py_est_mask = np.concatenate([py_fit.estimable, np.array([py_ahz.estimable, py_pi.estimable], dtype=bool)])
    py_reasons: List[Optional[str]] = list(py_fit.non_estimable_reasons) + [
        py_ahz.non_estimable_reason,
        py_pi.non_estimable_reason,
    ]
    py_ll = 0.0 if py_fit.reml_loglik is None else float(py_fit.reml_loglik)
    py_vals = np.concatenate(
        [
            np.array([py_fit.tau2, py_fit.omega2, py_ll]),
            py_fit.beta,
            py_fit.se_model,
            py_fit.se_cr0,
            py_fit.se_cr1,
            py_fit.se_cr2,
            py_fit.t_cr2,
            py_fit.df_satt,
            py_fit.p_cr2,
            py_fit.ci_lower_cr2,
            py_fit.ci_upper_cr2,
            np.array([py_ahz.Q_wald, py_ahz.F_stat, py_ahz.wishart_df, py_ahz.eta_ahz, py_ahz.p_value]),
            np.array([py_pi.predicted_mean, py_pi.se_pred, py_pi.df_satt, py_pi.pi_lower, py_pi.pi_upper]),
        ]
    )

    # Map each scalar in py_vals to its governing estimability flag (-1 = always finite structural field)
    coef_idx = np.arange(p, dtype=np.int64)
    ahz_idx = p
    pi_idx = p + 1
    field_map = np.concatenate(
        [
            np.full(3, -1, dtype=np.int64),       # tau2, omega2, reml_ll
            np.full(4 * p, -1, dtype=np.int64),   # beta, se_model, se_cr0, se_cr1
            np.tile(coef_idx, 6),                 # se_cr2, t_cr2, df_satt, p_cr2, ci_lower, ci_upper
            np.full(5, ahz_idx, dtype=np.int64),  # Q_wald, F_stat, wishart_df, eta_ahz, p_value
            np.array([-1, pi_idx, pi_idx, pi_idx, pi_idx], dtype=np.int64),
        ]
    )

    return verify_parity_arrays(
        py_vals=py_vals,
        r_vals=r_vals,
        py_est_mask=py_est_mask,
        r_est_mask=r_est_mask,
        tol=1e-11,
        context=f"{csv_path.name}:{model}",
        field_est_indices=field_map,
        py_reasons=py_reasons,
        r_reasons=r_reasons,
    )


def compute_use_case_1_python(csv_path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Pure-Python computation of Use Case 1 summaries (reusable for live stale-JSON verification)."""
    covs = ["is_biomarker", "followup_months_c", "active_control"]
    y0, v0, cl0, X0, names0, _ = load_csv_dataset(csv_path, covariate_cols=[])
    pooled_che = fit_cr2meta(y=y0, v=v0, cluster=cl0, X=X0, model="CHE", rho=0.6, coef_names=names0)
    pooled_ce = fit_cr2meta(y=y0, v=v0, cluster=cl0, X=X0, model="CE", rho=0.6, coef_names=names0)
    pooled_he = fit_cr2meta(y=y0, v=v0, cluster=cl0, X=X0, model="HE", rho=0.0, coef_names=names0)
    pooled_pi = prediction_interval(pooled_che, x_new=[1.0], level=0.95)

    y, v, cl, X, names, _ = load_csv_dataset(csv_path, covariate_cols=covs)
    reg_che = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="CHE", rho=0.6, coef_names=names)
    reg_ce = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="CE", rho=0.6, coef_names=names)
    reg_he = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="HE", rho=0.0, coef_names=names)

    C_all_mods = np.array(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ahz_all = wald_test_ahz(reg_che, C=C_all_mods)
    pi_ref = prediction_interval(reg_che, x_new=[1.0, 0.0, 0.0, 0.0], level=0.95)
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
    sens = rho_sensitivity(y=y, v=v, cluster=cl, X=X, rhos=rhos, model="CHE", coef_names=names)

    payload = {
        "n_clusters": int(reg_che.n_clusters),
        "n_obs": int(reg_che.n_obs),
        "pooled_che": pooled_che.to_dict(),
        "pooled_ce": pooled_ce.to_dict(),
        "pooled_he": pooled_he.to_dict(),
        "pooled_prediction_interval": pooled_pi.to_dict(),
        "regression_che": reg_che.to_dict(),
        "regression_ce": reg_ce.to_dict(),
        "regression_he": reg_he.to_dict(),
        "omnibus_ahz_3df": ahz_all.to_dict(),
        "reference_prediction_interval": pi_ref.to_dict(),
        "rho_sensitivity_che": sens,
    }
    return payload, sens


def compute_use_case_2_python(csv_path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Pure-Python computation of Use Case 2 summaries (reusable for live stale-JSON verification)."""
    covs = ["intensive_coaching", "format_small_group", "format_digital", "dosage_10h"]
    y, v, cl, X, names, _ = load_csv_dataset(csv_path, covariate_cols=covs)
    reg_che = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="CHE", rho=0.6, coef_names=names)
    reg_ce = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="CE", rho=0.6, coef_names=names)
    reg_he = fit_cr2meta(y=y, v=v, cluster=cl, X=X, model="HE", rho=0.0, coef_names=names)

    C_format = np.array(
        [[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    ahz_format = wald_test_ahz(reg_che, C=C_format)

    C_omnibus = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ahz_omnibus = wald_test_ahz(reg_che, C=C_omnibus)
    contrast_sg_vs_dig = contrast_test(reg_che, c=[0.0, 0.0, 1.0, -1.0, 0.0])
    pi_ref = prediction_interval(reg_che, x_new=[1.0, 0.0, 0.0, 0.0, 0.0], level=0.95)
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
    sens = rho_sensitivity(y=y, v=v, cluster=cl, X=X, rhos=rhos, model="CHE", coef_names=names)

    payload = {
        "n_clusters": int(reg_che.n_clusters),
        "n_obs": int(reg_che.n_obs),
        "naive_df_j_minus_p": int(reg_che.n_clusters - reg_che.n_params),
        "regression_che": reg_che.to_dict(),
        "regression_ce": reg_ce.to_dict(),
        "regression_he": reg_he.to_dict(),
        "format_ahz_2df": ahz_format.to_dict(),
        "omnibus_ahz_4df": ahz_omnibus.to_dict(),
        "contrast_small_group_vs_digital": contrast_sg_vs_dig.to_dict(),
        "reference_prediction_interval": pi_ref.to_dict(),
        "rho_sensitivity_che": sens,
    }
    return payload, sens


def run_use_case_1(data_dir: Path, rscript_exe: str, r_ver: str) -> Dict[str, Any]:
    csv_path = data_dir / "clinical_rct_multiendpoint.csv"
    covs = ["is_biomarker", "followup_months_c", "active_control"]
    payload, sens = compute_use_case_1_python(csv_path)
    write_csv_rows(flatten_sensitivity_rows(sens), data_dir / "use_case_1_rho_profile.csv")

    C_all_mods = np.array(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    max_diff_che = _verify_r_parity_on_csv(rscript_exe, csv_path, covs, "CHE", 0.6, C_all_mods, [1.0, 0.0, 0.0, 0.0])
    max_diff_ce = _verify_r_parity_on_csv(rscript_exe, csv_path, covs, "CE", 0.6, C_all_mods, [1.0, 0.0, 0.0, 0.0])
    max_diff_he = _verify_r_parity_on_csv(rscript_exe, csv_path, covs, "HE", 0.0, C_all_mods, [1.0, 0.0, 0.0, 0.0])

    rt_env = _get_runtime_environment(r_ver)
    out = {
        "dataset": "clinical_rct_multiendpoint.csv",
        "provenance": {
            "simulated": True,
            "generator_script": "repo/benchmarks/generate_datasets.py",
            "seed": 20260101,
        },
        "runtime_environment": rt_env,
        "r_runtime_version": r_ver,
        **payload,
        "python_r_max_discrepancy": {
            "CHE": max_diff_che,
            "CE": max_diff_ce,
            "HE": max_diff_he,
        },
    }
    write_json(out, data_dir / "use_case_1_results.json")
    return out


def run_use_case_2(data_dir: Path, rscript_exe: str, r_ver: str) -> Dict[str, Any]:
    csv_path = data_dir / "school_intervention_subscales.csv"
    covs = ["intensive_coaching", "format_small_group", "format_digital", "dosage_10h"]
    payload, sens = compute_use_case_2_python(csv_path)
    write_csv_rows(flatten_sensitivity_rows(sens), data_dir / "use_case_2_rho_profile.csv")

    C_format = np.array(
        [[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    max_diff_che = _verify_r_parity_on_csv(rscript_exe, csv_path, covs, "CHE", 0.6, C_format, [1.0, 0.0, 0.0, 0.0, 0.0])
    max_diff_ce = _verify_r_parity_on_csv(rscript_exe, csv_path, covs, "CE", 0.6, C_format, [1.0, 0.0, 0.0, 0.0, 0.0])
    max_diff_he = _verify_r_parity_on_csv(rscript_exe, csv_path, covs, "HE", 0.0, C_format, [1.0, 0.0, 0.0, 0.0, 0.0])

    rt_env = _get_runtime_environment(r_ver)
    out = {
        "dataset": "school_intervention_subscales.csv",
        "provenance": {
            "simulated": True,
            "generator_script": "repo/benchmarks/generate_datasets.py",
            "seed": 20260202,
        },
        "runtime_environment": rt_env,
        "r_runtime_version": r_ver,
        **payload,
        "python_r_max_discrepancy": {
            "CHE": max_diff_che,
            "CE": max_diff_ce,
            "HE": max_diff_he,
        },
    }
    write_json(out, data_dir / "use_case_2_results.json")
    return out


def main() -> int:
    rscript_exe = resolve_rscript()
    r_ver = _get_r_version(rscript_exe)
    print(f"Resolved Rscript: {rscript_exe} ({r_ver})")
    data_dir = REPO_ROOT / "data"
    uc1 = run_use_case_1(data_dir, rscript_exe, r_ver)
    uc2 = run_use_case_2(data_dir, rscript_exe, r_ver)
    print("Use Case 1 Python-R max diff:", uc1["python_r_max_discrepancy"])
    print("Use Case 2 Python-R max diff:", uc2["python_r_max_discrepancy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
