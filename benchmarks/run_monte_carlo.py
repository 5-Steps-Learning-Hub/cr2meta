"""Seeded 2,000-replication Monte Carlo benchmark for cr2meta across J in {10, 15, 25, 40}."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import (
    DF_WARNING_THRESHOLD,
    build_sampling_cov_block,
    fit_cr2meta,
    wald_test_ahz,
    write_csv_rows,
    write_json,
)
from cr2meta.inference import _student_t_ppf


def _run_chunk(args: Tuple[int, List[int], float, float, float, float]) -> Dict[str, np.ndarray]:
    """Execute a deterministic chunk of Monte Carlo replications given explicit per-rep seeds."""
    n_clusters, rep_seeds, rho_true, rho_working, tau2_true, omega2_true = args
    n_chunk = len(rep_seeds)
    m_pattern = [1, 2, 3, 4, 6]
    m_sizes = [m_pattern[j % len(m_pattern)] for j in range(n_clusters)]
    n_obs = sum(m_sizes)
    p = 3
    df_naive = n_clusters - p

    cluster_arr = np.repeat(np.arange(n_clusters, dtype=np.int64), m_sizes)
    beta_true = np.array([0.30, 0.0, 0.0], dtype=np.float64)
    tau_sd = math.sqrt(tau2_true)
    omega_sd = math.sqrt(omega2_true)

    z_crit = float(stats.norm.ppf(0.975))
    t_crit_jp = float(_student_t_ppf(0.975, float(df_naive)))
    chi2_crit_2 = float(stats.chi2.ppf(0.95, df=2))
    f_crit_jp_2 = float(stats.f.ppf(0.95, dfn=2, dfd=df_naive))
    C_joint = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    b1_est = np.zeros(n_chunk, dtype=np.float64)
    se_mod_arr = np.zeros(n_chunk, dtype=np.float64)
    se_cr0_arr = np.zeros(n_chunk, dtype=np.float64)
    se_cr1_arr = np.zeros(n_chunk, dtype=np.float64)
    se_cr2_arr = np.zeros(n_chunk, dtype=np.float64)
    df_satt_arr = np.zeros(n_chunk, dtype=np.float64)
    valid_b1 = np.zeros(n_chunk, dtype=bool)
    converged_reml = np.zeros(n_chunk, dtype=bool)

    rej_naive = np.zeros(n_chunk, dtype=bool)
    rej_cr0 = np.zeros(n_chunk, dtype=bool)
    rej_cr1 = np.zeros(n_chunk, dtype=bool)
    rej_cr2 = np.zeros(n_chunk, dtype=bool)

    width_naive = np.zeros(n_chunk, dtype=np.float64)
    width_cr0 = np.zeros(n_chunk, dtype=np.float64)
    width_cr1 = np.zeros(n_chunk, dtype=np.float64)
    width_cr2 = np.zeros(n_chunk, dtype=np.float64)

    valid_b2 = np.zeros(n_chunk, dtype=bool)
    rej_b2_cr0 = np.zeros(n_chunk, dtype=bool)
    rej_b2_cr2 = np.zeros(n_chunk, dtype=bool)

    valid_ahz = np.zeros(n_chunk, dtype=bool)
    rej_joint_cr0_chi2 = np.zeros(n_chunk, dtype=bool)
    rej_joint_cr1_f = np.zeros(n_chunk, dtype=bool)
    rej_joint_cr2_ahz = np.zeros(n_chunk, dtype=bool)
    eta_ahz_arr = np.full(n_chunk, np.nan, dtype=np.float64)

    tau2_hats = np.zeros(n_chunk, dtype=np.float64)
    omega2_hats = np.zeros(n_chunk, dtype=np.float64)
    x2_between_frac = np.zeros(n_chunk, dtype=np.float64)
    m_arr = np.asarray(m_sizes, dtype=np.float64)

    for idx, r_seed in enumerate(rep_seeds):
        rng = np.random.default_rng(int(r_seed))
        raw_x1 = np.exp(1.15 * rng.normal(0.0, 1.0, size=n_clusters))
        x1_cluster = (raw_x1 - np.mean(raw_x1)) / max(1e-8, float(np.std(raw_x1, ddof=1)))

        x1_obs = np.repeat(x1_cluster, m_sizes)
        # Observation-level Gaussian covariate combining within- and between-study variation (ISS-35)
        x2_obs = rng.normal(0.0, 1.0, size=n_obs)
        x2_means = np.bincount(cluster_arr, weights=x2_obs) / m_arr
        ss_tot_x2 = float(np.sum((x2_obs - float(np.mean(x2_obs))) ** 2))
        ss_bet_x2 = float(np.sum(m_arr * ((x2_means - float(np.mean(x2_obs))) ** 2)))
        x2_between_frac[idx] = ss_bet_x2 / ss_tot_x2 if ss_tot_x2 > 0.0 else 0.0
        X = np.column_stack([np.ones(n_obs, dtype=np.float64), x1_obs, x2_obs])

        y_parts: List[np.ndarray] = []
        v_parts: List[np.ndarray] = []
        offset = 0
        for m_j in m_sizes:
            n_study = int(rng.integers(24, 130))
            v_j = np.array(
                [(4.0 / float(n_study)) + 0.012 * float(i % 3) for i in range(m_j)],
                dtype=np.float64,
            )
            Sigma_true_j = build_sampling_cov_block(v_j, rho=rho_true)
            L_sig = np.linalg.cholesky(Sigma_true_j)
            eps_j = L_sig @ rng.normal(0.0, 1.0, size=m_j)
            u_study = float(rng.normal(0.0, tau_sd))
            u_within = rng.normal(0.0, omega_sd, size=m_j)
            X_j = X[offset : offset + m_j, :]
            y_j = (X_j @ beta_true) + u_study + u_within + eps_j
            y_parts.append(y_j)
            v_parts.append(v_j)
            offset += m_j

        y_vec = np.concatenate(y_parts)
        v_vec = np.concatenate(v_parts)

        fit = fit_cr2meta(
            y=y_vec,
            v=v_vec,
            cluster=cluster_arr,
            X=X,
            model="CHE",
            rho=rho_working,
            add_intercept=False,
            coef_names=["intercept", "skewed_mod", "within_cov"],
        )
        converged_reml[idx] = bool(fit.converged)
        tau2_hats[idx] = fit.tau2
        omega2_hats[idx] = fit.omega2

        b1 = float(fit.beta[1])
        s_mod = float(fit.se_model[1])
        s_cr0 = float(fit.se_cr0[1])
        s_cr1 = float(fit.se_cr1[1])
        b1_est[idx] = b1
        se_mod_arr[idx] = s_mod
        se_cr0_arr[idx] = s_cr0
        se_cr1_arr[idx] = s_cr1

        rej_naive[idx] = abs(b1) > z_crit * s_mod
        rej_cr0[idx] = abs(b1) > z_crit * s_cr0
        rej_cr1[idx] = abs(b1) > t_crit_jp * s_cr1
        width_naive[idx] = 2.0 * z_crit * s_mod
        width_cr0[idx] = 2.0 * z_crit * s_cr0
        width_cr1[idx] = 2.0 * t_crit_jp * s_cr1

        if bool(fit.estimable[1]) and math.isfinite(float(fit.p_cr2[1])):
            valid_b1[idx] = True
            s_cr2 = float(fit.se_cr2[1])
            df_s = float(fit.df_satt[1])
            se_cr2_arr[idx] = s_cr2
            df_satt_arr[idx] = df_s
            t_crit_satt = float(_student_t_ppf(0.975, df_s))
            rej_cr2[idx] = abs(b1) > t_crit_satt * s_cr2
            width_cr2[idx] = 2.0 * t_crit_satt * s_cr2
        else:
            se_cr2_arr[idx] = float("nan")
            df_satt_arr[idx] = float("nan")
            width_cr2[idx] = float("nan")

        b2 = float(fit.beta[2])
        rej_b2_cr0[idx] = abs(b2) > z_crit * float(fit.se_cr0[2])
        if bool(fit.estimable[2]) and math.isfinite(float(fit.p_cr2[2])):
            valid_b2[idx] = True
            rej_b2_cr2[idx] = float(fit.p_cr2[2]) < 0.05

        b_sub = fit.beta[1:3]
        V0_sub = fit.vcov_cr0[1:3, 1:3]
        V1_sub = fit.vcov_cr1[1:3, 1:3]
        q_cr0 = float(b_sub @ np.linalg.solve(V0_sub, b_sub))
        f_cr1 = float(b_sub @ np.linalg.solve(V1_sub, b_sub)) / 2.0
        rej_joint_cr0_chi2[idx] = q_cr0 > chi2_crit_2
        rej_joint_cr1_f[idx] = f_cr1 > f_crit_jp_2

        ahz = wald_test_ahz(fit, C=C_joint)
        eta_ahz_arr[idx] = ahz.eta_ahz
        if ahz.estimable and math.isfinite(ahz.p_value):
            valid_ahz[idx] = True
            rej_joint_cr2_ahz[idx] = bool(ahz.p_value < 0.05)

    return {
        "b1_est": b1_est,
        "se_mod": se_mod_arr,
        "se_cr0": se_cr0_arr,
        "se_cr1": se_cr1_arr,
        "se_cr2": se_cr2_arr,
        "df_satt": df_satt_arr,
        "valid_b1": valid_b1,
        "converged_reml": converged_reml,
        "rej_naive": rej_naive,
        "rej_cr0": rej_cr0,
        "rej_cr1": rej_cr1,
        "rej_cr2": rej_cr2,
        "width_naive": width_naive,
        "width_cr0": width_cr0,
        "width_cr1": width_cr1,
        "width_cr2": width_cr2,
        "valid_b2": valid_b2,
        "rej_b2_cr0": rej_b2_cr0,
        "rej_b2_cr2": rej_b2_cr2,
        "valid_ahz": valid_ahz,
        "rej_joint_cr0_chi2": rej_joint_cr0_chi2,
        "rej_joint_cr1_f": rej_joint_cr1_f,
        "rej_joint_cr2_ahz": rej_joint_cr2_ahz,
        "eta_ahz": eta_ahz_arr,
        "tau2_hats": tau2_hats,
        "omega2_hats": omega2_hats,
        "x2_between_frac": x2_between_frac,
    }


def simulate_cell(
    n_clusters: int,
    n_reps: int = 2000,
    seed: int = 20261211,
    rho_true: float = 0.70,
    rho_working: float = 0.50,
    tau2_true: float = 0.08,
    omega2_true: float = 0.04,
    n_workers: int = 0,
) -> Dict[str, Any]:
    """Run n_reps deterministic replications for cluster count J across parallel workers."""
    master_rng = np.random.default_rng(seed + 1009 * n_clusters)
    all_rep_seeds = [int(s) for s in master_rng.integers(1, 2**62 - 1, size=n_reps)]

    m_pattern = [1, 2, 3, 4, 6]
    m_sizes = [m_pattern[j % len(m_pattern)] for j in range(n_clusters)]
    n_obs = sum(m_sizes)
    df_naive = n_clusters - 3

    workers = n_workers if n_workers > 0 else min(16, max(1, (os.cpu_count() or 4)))
    if workers == 1 or n_reps <= 32:
        parts = [_run_chunk((n_clusters, all_rep_seeds, rho_true, rho_working, tau2_true, omega2_true))]
    else:
        chunk_size = math.ceil(n_reps / workers)
        tasks = []
        for start in range(0, n_reps, chunk_size):
            sub_seeds = all_rep_seeds[start : start + chunk_size]
            tasks.append((n_clusters, sub_seeds, rho_true, rho_working, tau2_true, omega2_true))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_run_chunk, tasks))

    def _cat(key: str) -> np.ndarray:
        return np.concatenate([p_dict[key] for p_dict in parts])

    b1_est = _cat("b1_est")
    se_mod_arr = _cat("se_mod")
    se_cr0_arr = _cat("se_cr0")
    se_cr1_arr = _cat("se_cr1")
    se_cr2_arr = _cat("se_cr2")
    df_satt_arr = _cat("df_satt")
    valid_b1 = _cat("valid_b1")
    converged_reml = _cat("converged_reml")

    rej_naive = _cat("rej_naive")
    rej_cr0 = _cat("rej_cr0")
    rej_cr1 = _cat("rej_cr1")
    rej_cr2 = _cat("rej_cr2")

    width_naive = _cat("width_naive")
    width_cr0 = _cat("width_cr0")
    width_cr1 = _cat("width_cr1")
    width_cr2 = _cat("width_cr2")

    valid_b2 = _cat("valid_b2")
    rej_b2_cr0 = _cat("rej_b2_cr0")
    rej_b2_cr2 = _cat("rej_b2_cr2")

    valid_ahz = _cat("valid_ahz")
    rej_joint_cr0_chi2 = _cat("rej_joint_cr0_chi2")
    rej_joint_cr1_f = _cat("rej_joint_cr1_f")
    rej_joint_cr2_ahz = _cat("rej_joint_cr2_ahz")
    eta_ahz_arr = _cat("eta_ahz")
    tau2_hats = _cat("tau2_hats")
    omega2_hats = _cat("omega2_hats")
    x2_between_frac = _cat("x2_between_frac")

    emp_sd = float(np.std(b1_est, ddof=1))
    n_valid_b1 = int(np.sum(valid_b1))
    n_undefined_b1 = int(n_reps - n_valid_b1)
    n_valid_b2 = int(np.sum(valid_b2))
    n_valid_ahz = int(np.sum(valid_ahz))
    n_undefined_ahz = int(n_reps - n_valid_ahz)

    def _rate_and_cov(
        rej: np.ndarray, widths: np.ndarray, ses: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        if mask is None:
            r_sub = rej
            w_sub = widths
            s_sub = ses
        else:
            r_sub = rej[mask]
            w_sub = widths[mask]
            s_sub = ses[mask]
        denom = int(r_sub.size)
        if denom == 0:
            raise RuntimeError("Zero valid Monte Carlo replications in cell.")
        t1 = float(np.mean(r_sub))
        cov = 1.0 - t1
        mcse = math.sqrt(max(0.0, t1 * (1.0 - t1)) / float(denom))
        rms_se = float(np.sqrt(np.mean(s_sub * s_sub)))
        return {
            "n_valid": denom,
            "n_rejected": int(np.sum(r_sub)),
            "type1_error": round(t1, 6),
            "coverage_95": round(cov, 6),
            "mcse_type1": round(mcse, 6),
            "mean_ci_width": round(float(np.mean(w_sub)), 6),
            "rms_se": round(rms_se, 6),
            "se_to_emp_sd_ratio": round(rms_se / emp_sd, 6),
        }

    df_valid = df_satt_arr[valid_b1]
    low_df_mask = valid_b1 & (df_satt_arr < DF_WARNING_THRESHOLD)
    ok_df_mask = valid_b1 & (df_satt_arr >= DF_WARNING_THRESHOLD)
    n_low_df = int(np.sum(low_df_mask))
    n_ok_df = int(np.sum(ok_df_mask))

    eta_valid = eta_ahz_arr[np.isfinite(eta_ahz_arr)]

    return {
        "J": int(n_clusters),
        "N": int(n_obs),
        "n_reps": int(n_reps),
        "n_reml_converged": int(np.sum(converged_reml)),
        "n_valid_single": n_valid_b1,
        "n_undefined_single": n_undefined_b1,
        "n_valid_ahz": n_valid_ahz,
        "n_undefined_ahz": n_undefined_ahz,
        "rho_true": float(rho_true),
        "rho_working": float(rho_working),
        "tau2_true": float(tau2_true),
        "omega2_true": float(omega2_true),
        "mean_tau2_hat": round(float(np.mean(tau2_hats)), 6),
        "mean_omega2_hat": round(float(np.mean(omega2_hats)), 6),
        "emp_sd_beta1": round(emp_sd, 6),
        "naive_df_j_minus_p": int(df_naive),
        "df_satt_median": round(float(np.median(df_valid)), 4),
        "df_satt_iqr_25": round(float(np.percentile(df_valid, 25)), 4),
        "df_satt_iqr_75": round(float(np.percentile(df_valid, 75)), 4),
        "prop_df_satt_lt_4": round(float(n_low_df) / float(n_valid_b1), 6),
        "cr2_conditional_by_df_flag": {
            "n_df_lt_4": n_low_df,
            "type1_when_df_lt_4": round(float(np.mean(rej_cr2[low_df_mask])), 6) if n_low_df > 0 else None,
            "n_df_ge_4": n_ok_df,
            "type1_when_df_ge_4": round(float(np.mean(rej_cr2[ok_df_mask])), 6) if n_ok_df > 0 else None,
        },
        "methods": {
            "Naive_REML_z": _rate_and_cov(rej_naive, width_naive, se_mod_arr),
            "CR0_z": _rate_and_cov(rej_cr0, width_cr0, se_cr0_arr),
            "CR1_t_Jp": _rate_and_cov(rej_cr1, width_cr1, se_cr1_arr),
            "CR2_t_Satt": _rate_and_cov(rej_cr2, width_cr2, se_cr2_arr, mask=valid_b1),
        },
        "obs_level_cov_type1": {
            "n_valid": n_valid_b2,
            "between_study_ss_fraction_median": round(float(np.median(x2_between_frac)), 6),
            "CR0_z": round(float(np.mean(rej_b2_cr0)), 6),
            "CR2_t_Satt": round(float(np.mean(rej_b2_cr2[valid_b2])), 6),
        },
        "joint_2df_omnibus": {
            "n_valid_ahz": n_valid_ahz,
            "n_undefined_ahz": n_undefined_ahz,
            "CR0_chi2_type1": round(float(np.mean(rej_joint_cr0_chi2)), 6),
            "CR1_F_Jp_type1": round(float(np.mean(rej_joint_cr1_f)), 6),
            "CR2_AHZ_type1": round(float(np.mean(rej_joint_cr2_ahz[valid_ahz])), 6) if n_valid_ahz > 0 else None,
            "eta_ahz_median": round(float(np.median(eta_valid)), 4) if eta_valid.size > 0 else None,
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    j_values = [10, 15, 25, 40]
    n_reps = 2000
    cells: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    # Exact equal-tailed 95% Binomial(2000, 0.05) and Binomial(2000, 0.95) quantile bands (ISS-16)
    binom_t1_low = float(stats.binom.ppf(0.025, n_reps, 0.05)) / float(n_reps)
    binom_t1_high = float(stats.binom.ppf(0.975, n_reps, 0.05)) / float(n_reps)
    binom_cov_low = float(stats.binom.ppf(0.025, n_reps, 0.95)) / float(n_reps)
    binom_cov_high = float(stats.binom.ppf(0.975, n_reps, 0.95)) / float(n_reps)

    for j_val in j_values:
        t_cell = time.perf_counter()
        cell = simulate_cell(n_clusters=j_val, n_reps=n_reps, seed=20261211)
        elapsed_cell = time.perf_counter() - t_cell
        cells.append(cell)
        print(
            f"J={j_val:2d} (N={cell['N']:3d}, {elapsed_cell:.1f}s, valid={cell['n_valid_single']}/{n_reps}, "
            f"ahz_valid={cell['n_valid_ahz']}/{n_reps}): "
            f"Type-I [Naive={cell['methods']['Naive_REML_z']['type1_error']:.4f}, "
            f"CR0={cell['methods']['CR0_z']['type1_error']:.4f}, "
            f"CR1={cell['methods']['CR1_t_Jp']['type1_error']:.4f}, "
            f"CR2={cell['methods']['CR2_t_Satt']['type1_error']:.4f}]",
            flush=True,
        )

        for m_name, m_stats in cell["methods"].items():
            csv_rows.append(
                {
                    "J": cell["J"],
                    "N": cell["N"],
                    "n_reps": cell["n_reps"],
                    "n_valid": m_stats["n_valid"],
                    "n_undefined_single": cell["n_undefined_single"],
                    "n_valid_ahz": cell["n_valid_ahz"],
                    "n_undefined_ahz": cell["n_undefined_ahz"],
                    "rho_true": cell["rho_true"],
                    "rho_working": cell["rho_working"],
                    "method": m_name,
                    "type1_error": m_stats["type1_error"],
                    "coverage_95": m_stats["coverage_95"],
                    "mcse_type1": m_stats["mcse_type1"],
                    "mean_ci_width": m_stats["mean_ci_width"],
                    "rms_se": m_stats["rms_se"],
                    "emp_sd_beta1": cell["emp_sd_beta1"],
                    "se_to_emp_sd_ratio": m_stats["se_to_emp_sd_ratio"],
                    "naive_df_j_minus_p": cell["naive_df_j_minus_p"],
                    "df_satt_median": cell["df_satt_median"],
                    "df_satt_iqr_25": cell["df_satt_iqr_25"],
                    "df_satt_iqr_75": cell["df_satt_iqr_75"],
                    "prop_df_satt_lt_4": cell["prop_df_satt_lt_4"],
                    "joint_2df_cr0_chi2_type1": cell["joint_2df_omnibus"]["CR0_chi2_type1"],
                    "joint_2df_cr1_f_type1": cell["joint_2df_omnibus"]["CR1_F_Jp_type1"],
                    "joint_2df_cr2_ahz_type1": cell["joint_2df_omnibus"]["CR2_AHZ_type1"],
                    "eta_ahz_median": cell["joint_2df_omnibus"]["eta_ahz_median"],
                }
            )

    total_elapsed = round(time.perf_counter() - t0, 3)
    data_dir = REPO_ROOT / "data"
    write_csv_rows(csv_rows, data_dir / "monte_carlo_summary.csv")
    write_json(
        {
            "seed": 20261211,
            "n_reps_per_cell": n_reps,
            "j_grid": j_values,
            "rho_true": 0.70,
            "rho_working": 0.50,
            "tau2_true": 0.08,
            "omega2_true": 0.04,
            "alpha": 0.05,
            "exact_binomial_95_band_type1": [round(binom_t1_low, 4), round(binom_t1_high, 4)],
            "exact_binomial_95_band_coverage": [round(binom_cov_low, 4), round(binom_cov_high, 4)],
            "elapsed_seconds": total_elapsed,
            "cells": cells,
        },
        data_dir / "monte_carlo_results.json",
    )
    print(f"Monte Carlo simulation complete in {total_elapsed:.2f}s -> {data_dir / 'monte_carlo_summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
