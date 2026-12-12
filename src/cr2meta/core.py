"""Core covariance, REML/method-of-moments estimation, and cancellation-free CR0/CR1/CR2 matrices."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


DF_WARNING_THRESHOLD = 4.0 - 1e-11
WHITENED_RANK_TOL = 1e-10
ESTIMABILITY_REL_TOL = 1e-8
SCORE_NOISE_EPS_MULT = 64.0 * float(np.finfo(np.float64).eps)
ZERO_SCORE_VAR_REL_TOL = SCORE_NOISE_EPS_MULT * SCORE_NOISE_EPS_MULT
MISSING_ID_SENTINELS = {"na", "nan", "null", "none"}


def _json_safe_float(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _json_safe_matrix(mat: np.ndarray) -> List[List[Optional[float]]]:
    return [[_json_safe_float(float(v)) for v in row] for row in mat]


def _ldexp_safe_scalar(x: float, sh: int) -> float:
    """Exact IEEE-754 binary-exponent shift x * 2^sh without intermediate reciprocal overflow (ISS-05, ISS-72)."""
    xf = float(x)
    if xf == 0.0 or not math.isfinite(xf):
        return xf
    m, e = math.frexp(xf)
    te = int(e) + int(sh)
    if te > 1024:
        return math.copysign(float("inf"), xf)
    if te < -1074:
        return math.copysign(0.0, xf)
    return math.ldexp(m, te)


def _ldexp_safe_array(arr: np.ndarray, sh: Any) -> np.ndarray:
    """Elementwise exact binary-exponent shift arr * 2^sh without forming 2^sh or 0 * inf = NaN (ISS-05, ISS-72)."""
    a = np.asarray(arr, dtype=np.float64)
    m, e = np.frexp(a)
    te = e.astype(np.int64) + np.asarray(sh, dtype=np.int64)
    out = np.zeros_like(a, dtype=np.float64)
    nz = m != 0.0
    if not np.any(nz):
        return out
    m_nz = m[nz]
    te_nz = te[nz]
    over = te_nz > 1024
    under = te_nz < -1074
    ok = ~(over | under)
    res_nz = np.zeros_like(m_nz, dtype=np.float64)
    if np.any(ok):
        res_nz[ok] = np.ldexp(m_nz[ok], te_nz[ok].astype(np.int32))
    if np.any(over):
        res_nz[over] = np.copysign(np.inf, m_nz[over])
    if np.any(under):
        res_nz[under] = np.copysign(0.0, m_nz[under])
    out[nz] = res_nz
    return out


def _ldexp_safe_mat_outer(mat: np.ndarray, row_shifts: np.ndarray, col_shifts: np.ndarray) -> np.ndarray:
    """Shift entry (i, j) of mat by row_shifts[i] + col_shifts[j] without intermediate overflow warnings (ISS-72)."""
    r_sh = np.asarray(row_shifts, dtype=np.int64)[:, None]
    c_sh = np.asarray(col_shifts, dtype=np.int64)[None, :]
    return _ldexp_safe_array(mat, r_sh + c_sh)


def _common_scaled_sq_norms(mats: Sequence[np.ndarray]) -> List[float]:
    """Compute common-power-of-two-scaled squared Frobenius norms for order-invariant block sorting without overflow."""
    if not mats:
        return []
    mx_all = 0.0
    for mat in mats:
        if mat.size > 0:
            v_mx = float(np.max(np.abs(mat)))
            if v_mx > mx_all:
                mx_all = v_mx
    if mx_all == 0.0 or not math.isfinite(mx_all):
        return [0.0] * len(mats)
    _, exp_all = math.frexp(mx_all)
    if -400 <= exp_all <= 400:
        return [float(np.sum(mat * mat)) for mat in mats]
    sh = -int(exp_all)
    out: List[float] = []
    for mat in mats:
        ms = _ldexp_safe_array(mat, sh)
        out.append(float(np.sum(ms * ms)))
    return out


@dataclass
class ClusterBlock:
    """Internal container for a single independent study cluster."""

    cluster_id: Any
    indices: np.ndarray
    m_j: int
    y_j: np.ndarray
    v_j: np.ndarray
    X_j: np.ndarray
    Sigma_j: np.ndarray
    X_dd_j: Optional[Tuple[np.ndarray, np.ndarray]] = None
    y_dd_j: Optional[Tuple[np.ndarray, np.ndarray]] = None
    mu_X_j: Optional[np.ndarray] = None
    Delta_X_j: Optional[np.ndarray] = None
    mu_y_j: Optional[float] = None
    delta_y_j: Optional[np.ndarray] = None
    rho_sampling: Optional[float] = None


@dataclass
class CR2MetaResult:
    """Complete fitted meta-regression result object with CR0, CR1, and CR2 inference."""

    model: str
    beta: np.ndarray
    coef_names: List[str]
    vcov_cr2: np.ndarray
    vcov_cr1: np.ndarray
    vcov_cr1p: np.ndarray
    vcov_cr1s: np.ndarray
    vcov_cr0: np.ndarray
    vcov_model: np.ndarray
    se_cr2: np.ndarray
    se_cr1: np.ndarray
    se_cr0: np.ndarray
    se_model: np.ndarray
    t_cr2: np.ndarray
    df_satt: np.ndarray
    p_cr2: np.ndarray
    ci_lower_cr2: np.ndarray
    ci_upper_cr2: np.ndarray
    small_df_flags: List[Optional[bool]]
    estimable: np.ndarray
    non_estimable_reasons: List[Optional[str]]
    cr1p_available: bool
    tau2: float
    omega2: float
    rho: Optional[float]
    reml_loglik: Optional[float]
    converged: bool
    reml_iterations: int
    reml_max_projected_score: Optional[float]
    reml_grad_tol: Optional[float]
    n_obs: int
    n_clusters: int
    n_params: int
    cluster_ids: List[Any]
    cluster_sizes: np.ndarray
    cluster_ranks: np.ndarray
    ci_level: float
    M_bread: np.ndarray
    K_phi: np.ndarray
    X_blocks: List[np.ndarray]
    y_blocks: List[np.ndarray]
    e_blocks: List[np.ndarray]
    Phi_blocks: List[np.ndarray]
    Phi_half_blocks: List[np.ndarray]
    Phi_inv_half_blocks: List[np.ndarray]
    W_blocks: List[np.ndarray]
    B_blocks: List[np.ndarray]
    A_cr2_blocks: List[np.ndarray]
    H_comp_blocks: List[np.ndarray] = field(default_factory=list)
    y_ref_blocks: List[np.ndarray] = field(default_factory=list)
    G_score_own_blocks: List[np.ndarray] = field(default_factory=list)
    cluster_structural_ranks: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    reml_raw_projected_score: Optional[float] = None
    custom_sigma: bool = False
    requested_rho: Optional[float] = None
    tau2_identifiable: bool = True
    omega2_identifiable: bool = True
    total_heterogeneity_identifiable: bool = True
    _reparam_cache: Optional[Dict[str, Any]] = field(default=None, repr=False)

    @property
    def n_full_rank_clusters(self) -> int:
        return int(np.sum(self.cluster_ranks == self.cluster_sizes))

    @property
    def n_rank_deficient_clusters(self) -> int:
        return int(np.sum(self.cluster_ranks < self.cluster_sizes))

    def cr2_identity_diagnostics(self, tol: float = 1e-12) -> Dict[str, Any]:
        """Independently verify |A_j B_j A_j^T - Phi_j|_max in 106-bit double-double precision (ISS-34, ISS-39, ISS-49)."""
        q_dd = self._reparam_cache["Q_blocks_dd"] if self._reparam_cache is not None else None
        w_dd = self._reparam_cache.get("W_dd_blocks") if self._reparam_cache is not None else None
        w_roots_dd = self._reparam_cache.get("W_roots_dd") if self._reparam_cache is not None else None
        phi_dd = self._reparam_cache.get("Phi_dd_blocks") if self._reparam_cache is not None else None
        phi_sp = self._reparam_cache.get("Phi_spectrum_dd_blocks") if self._reparam_cache is not None else None
        aux = _compute_dd_projectors_and_b_blocks(
            self.X_blocks,
            self.W_blocks,
            self.Phi_blocks,
            Q_blocks_dd=q_dd,
            W_dd_blocks=w_dd,
            W_roots_dd=w_roots_dd,
            Phi_dd_blocks=phi_dd,
            Phi_spectrum_dd_blocks=phi_sp,
        )
        B_dd_list = aux["B_dd_list"]
        Pih_dd = aux["Pih_dd"]
        struct_ranks = (
            self.cluster_structural_ranks
            if self.cluster_structural_ranks.size == self.n_clusters
            else aux["structural_ranks"]
        )

        max_full: Optional[float] = None
        max_rel_full: Optional[float] = None
        max_all = 0.0
        max_cond_scale = 0.0
        n_full = 0
        n_struct_sat = 0
        n_unresolved_num = 0
        block_errors: List[float] = []
        block_rel_errors: List[float] = []
        block_phi_scales: List[float] = []
        block_cond_scales: List[float] = []
        skipped_blocks: List[Dict[str, Any]] = []
        eps_b64 = float(np.finfo(np.float64).eps)

        for j in range(self.n_clusters):
            A_j = self.A_cr2_blocks[j]
            Phi_j = self.Phi_blocks[j]
            Phi_hi_j, Phi_lo_j = phi_dd[j] if phi_dd is not None else (Phi_j, np.zeros_like(Phi_j))
            B_hi_j, B_lo_j = B_dd_list[j]
            r_num = int(self.cluster_ranks[j])
            r_struct = int(struct_ranks[j])
            m_j = int(self.cluster_sizes[j])

            z_a = np.zeros_like(A_j)
            ab_hi, ab_lo = _dd_matmul(A_j, z_a, B_hi_j, B_lo_j)
            aba_hi, aba_lo = _dd_matmul(ab_hi, ab_lo, A_j.T, z_a)
            diff_hi, diff_lo = _dd_sub(aba_hi, aba_lo, Phi_hi_j, Phi_lo_j)
            err = float(np.max(np.abs(diff_hi + diff_lo)))

            phi_scale = max(1e-300, float(np.max(np.abs(Phi_hi_j + Phi_lo_j))))
            rel_err = err / phi_scale

            Bt_dd = _dd_sym(*_dd_matmul(*_dd_matmul(Pih_dd[j][0], Pih_dd[j][1], B_hi_j, B_lo_j), Pih_dd[j][0], Pih_dd[j][1]))
            bt_ev_h, bt_ev_l, _, _ = _dd_eigh_sym(Bt_dd[0], Bt_dd[1])
            lam_max = max(1e-300, float(bt_ev_h[0] + bt_ev_l[0]))
            lam_min = float(bt_ev_h[-1] + bt_ev_l[-1])
            cond_bt = (lam_max / lam_min) if lam_min > 0.0 else float("inf")
            cond_err_scale_j = eps_b64 * phi_scale * math.sqrt(cond_bt) if math.isfinite(cond_bt) else float("inf")

            block_errors.append(err)
            block_rel_errors.append(rel_err)
            block_phi_scales.append(phi_scale)
            block_cond_scales.append(cond_err_scale_j)

            if err > max_all:
                max_all = err
            if r_num == m_j and r_struct == m_j:
                n_full += 1
                if max_full is None or err > max_full:
                    max_full = err
                if max_rel_full is None or rel_err > max_rel_full:
                    max_rel_full = rel_err
                if cond_err_scale_j > max_cond_scale:
                    max_cond_scale = cond_err_scale_j
            else:
                if r_struct < m_j:
                    n_struct_sat += 1
                    reason = "structural_cluster_saturation"
                else:
                    n_unresolved_num += 1
                    reason = "unresolved_numerical_rank"
                skipped_blocks.append(
                    {
                        "cluster_index": int(j),
                        "cluster_id": str(self.cluster_ids[j]),
                        "cluster_size": m_j,
                        "structural_rank": r_struct,
                        "numerical_rank": r_num,
                        "reason": reason,
                    }
                )

        tol_val = float(tol)
        abs_tol_1e12 = 1e-12
        rel_tol_1e10 = 1e-10
        abs_ok = True if max_full is None else bool(max_full <= abs_tol_1e12)
        rel_ok = True if max_rel_full is None else bool(max_rel_full <= rel_tol_1e10)
        tol_met = True if max_full is None else bool(max_full <= tol_val)
        return {
            "norm": "elementwise_max",
            "max_error": max_full,
            "max_error_full_rank_blocks": max_full,
            "max_rel_error_full_rank_blocks": max_rel_full,
            "max_error_all_blocks": max_all,
            "block_errors": block_errors,
            "block_rel_errors": block_rel_errors,
            "block_phi_scales": block_phi_scales,
            "block_condition_error_scales": block_cond_scales,
            "condition_error_scale_max": max_cond_scale,
            "n_full_rank_blocks": n_full,
            "n_structurally_saturated_blocks": n_struct_sat,
            "n_unresolved_numerical_rank_blocks": n_unresolved_num,
            "n_rank_deficient_blocks": int(self.n_clusters - n_full),
            "skipped_blocks": skipped_blocks,
            "tolerance": tol_val,
            "abs_tol_1e12": abs_tol_1e12,
            "rel_tol_1e10": rel_tol_1e10,
            "abs_tolerance_1e12_met": abs_ok,
            "rel_tolerance_met": rel_ok,
            "tolerance_met": tol_met,
        }

    def cr2_identity_max_error(self) -> float:
        """Return elementwise max |A_j B_j A_j^T - Phi_j| across full-rank blocks (NaN if none)."""
        diag = self.cr2_identity_diagnostics()
        val = diag["max_error_full_rank_blocks"]
        return float("nan") if val is None else float(val)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize fitted result summary to a strictly valid RFC 8259 JSON dictionary."""
        coefs = []
        for idx, name in enumerate(self.coef_names):
            est_ok = bool(self.estimable[idx])
            coefs.append(
                {
                    "parameter": name,
                    "estimable": est_ok,
                    "non_estimable_reason": self.non_estimable_reasons[idx],
                    "estimate": _json_safe_float(float(self.beta[idx])),
                    "se_model": _json_safe_float(float(self.se_model[idx])),
                    "se_cr0": _json_safe_float(float(self.se_cr0[idx])),
                    "se_cr1": _json_safe_float(float(self.se_cr1[idx])),
                    "se_cr2": _json_safe_float(float(self.se_cr2[idx])),
                    "t_cr2": _json_safe_float(float(self.t_cr2[idx])),
                    "df_satt": _json_safe_float(float(self.df_satt[idx])),
                    "p_cr2": _json_safe_float(float(self.p_cr2[idx])),
                    "ci_lower_cr2": _json_safe_float(float(self.ci_lower_cr2[idx])),
                    "ci_upper_cr2": _json_safe_float(float(self.ci_upper_cr2[idx])),
                    "small_df_warning": self.small_df_flags[idx],
                }
            )
        id_diag = self.cr2_identity_diagnostics()
        return {
            "model": self.model,
            "n_obs": int(self.n_obs),
            "n_clusters": int(self.n_clusters),
            "n_params": int(self.n_params),
            "tau2": _json_safe_float(self.tau2),
            "omega2": _json_safe_float(self.omega2),
            "total_heterogeneity": _json_safe_float(self.tau2 + self.omega2),
            "tau2_identifiable": bool(self.tau2_identifiable),
            "omega2_identifiable": bool(self.omega2_identifiable),
            "total_heterogeneity_identifiable": bool(self.total_heterogeneity_identifiable),
            "rho": _json_safe_float(self.rho),
            "custom_sigma": bool(self.custom_sigma),
            "requested_rho": _json_safe_float(self.requested_rho),
            "reml_loglik": _json_safe_float(self.reml_loglik),
            "converged": bool(self.converged),
            "reml_iterations": int(self.reml_iterations),
            "reml_max_projected_score": _json_safe_float(self.reml_max_projected_score),
            "reml_raw_projected_score": _json_safe_float(self.reml_raw_projected_score),
            "reml_grad_tol": _json_safe_float(self.reml_grad_tol),
            "ci_level": _json_safe_float(self.ci_level),
            "cr1p_available": bool(self.cr1p_available),
            "all_coefficients_estimable": bool(np.all(self.estimable)),
            "any_small_df_warning": any(flag is True for flag in self.small_df_flags),
            "cluster_structural_ranks": [
                int(r)
                for r in (
                    self.cluster_structural_ranks
                    if self.cluster_structural_ranks.size == self.n_clusters
                    else self.cluster_ranks
                )
            ],
            "cluster_ranks": [int(r) for r in self.cluster_ranks],
            "cr2_identity_diagnostics": id_diag,
            "cr2_unbiasedness_max_error": _json_safe_float(id_diag["max_error_full_rank_blocks"]),
            "coefficients": coefs,
            "vcov_cr2": _json_safe_matrix(self.vcov_cr2),
            "vcov_cr1": _json_safe_matrix(self.vcov_cr1),
            "vcov_cr1p": None if not self.cr1p_available else _json_safe_matrix(self.vcov_cr1p),
            "vcov_cr0": _json_safe_matrix(self.vcov_cr0),
            "vcov_model": _json_safe_matrix(self.vcov_model),
        }

    def summary_table(self, digits: int = 4) -> str:
        """Return a formatted plain-text summary table of the fitted meta-regression."""
        rho_disp = "custom (sigma_list)" if self.rho is None else f"{self.rho:.{digits}f}"
        lines = [
            f"cr2meta ({self.model}) Cluster-Robust Meta-Regression",
            f"Clusters (J): {self.n_clusters} | Effect sizes (N): {self.n_obs} | Parameters (p): {self.n_params}",
            f"Working rho: {rho_disp} | tau^2: {self.tau2:.{digits}f} | omega^2: {self.omega2:.{digits}f}",
        ]
        if self.reml_loglik is not None:
            lines.append(
                f"REML log-likelihood: {self.reml_loglik:.{digits}f} "
                f"(iterations: {self.reml_iterations}, converged: {self.converged})"
            )
        pct = int(round(100 * self.ci_level))
        hdr = (
            f"{'Parameter':<22} {'Est.':>10} {'SE(CR2)':>10} {'t(CR2)':>10} "
            f"{'df_Satt':>9} {'p-value':>10} {f'{pct}% CI Lower':>13} {f'{pct}% CI Upper':>13} {'Flag':>8}"
        )
        sep = "-" * len(hdr)
        lines.extend([sep, hdr, sep])
        for i, name in enumerate(self.coef_names):
            if not self.estimable[i]:
                lines.append(
                    f"{name:<22} {self.beta[i]:>10.{digits}f} {'NA':>10} {'NA':>10} "
                    f"{'NA':>9} {'NA':>10} {'NA':>13} {'NA':>13} {'non-est':>8}"
                )
            else:
                flag = "df<4" if self.small_df_flags[i] else ""
                lines.append(
                    f"{name:<22} {self.beta[i]:>10.{digits}f} {self.se_cr2[i]:>10.{digits}f} "
                    f"{self.t_cr2[i]:>10.{digits}f} {self.df_satt[i]:>9.2f} {self.p_cr2[i]:>10.4g} "
                    f"{self.ci_lower_cr2[i]:>13.{digits}f} {self.ci_upper_cr2[i]:>13.{digits}f} {flag:>8}"
                )
        lines.append(sep)
        if any(flag is True for flag in self.small_df_flags):
            lines.append("Diagnostic note: One or more contrasts have df_Satt < 4.0; interpret t-approximations cautiously.")
        if not np.all(self.estimable):
            lines.append("Diagnostic note: One or more parameters are non-estimable under cluster-robust inference.")
        return "\n".join(lines)


_DD_SPLIT = 134217729.0  # 2^27 + 1 for exact IEEE-754 Dekker binary64 splitting


def _dd_quick_two_sum(a: Any, b: Any) -> Tuple[Any, Any]:
    s = a + b
    return s, b - (s - a)


def _dd_two_sum(a: Any, b: Any) -> Tuple[Any, Any]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _dd_two_prod(a: Any, b: Any) -> Tuple[Any, Any]:
    p = a * b
    ca = _DD_SPLIT * a
    ahi = ca - (ca - a)
    alo = a - ahi
    cb = _DD_SPLIT * b
    bhi = cb - (cb - b)
    blo = b - bhi
    err = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo
    return p, err


def _dd_add(ahi: Any, alo: Any, bhi: Any, blo: Any) -> Tuple[Any, Any]:
    shi, slo = _dd_two_sum(ahi, bhi)
    thi, tlo = _dd_two_sum(alo, blo)
    shi, slo = _dd_quick_two_sum(shi, slo + thi)
    return _dd_quick_two_sum(shi, slo + tlo)


def _dd_sub(ahi: Any, alo: Any, bhi: Any, blo: Any) -> Tuple[Any, Any]:
    return _dd_add(ahi, alo, -bhi, -blo)


def _dd_mul(ahi: Any, alo: Any, bhi: Any, blo: Any) -> Tuple[Any, Any]:
    phi, plo = _dd_two_prod(ahi, bhi)
    return _dd_quick_two_sum(phi, plo + (ahi * blo + alo * bhi))


def _dd_div(ahi: Any, alo: Any, bhi: Any, blo: Any) -> Tuple[Any, Any]:
    q1 = ahi / bhi
    z = np.zeros_like(q1) if isinstance(q1, np.ndarray) else 0.0
    p1h, p1l = _dd_mul(q1, z, bhi, blo)
    rhi, rlo = _dd_sub(ahi, alo, p1h, p1l)
    q2 = (rhi + rlo) / bhi
    p2h, p2l = _dd_mul(q2, z, bhi, blo)
    r2hi, r2lo = _dd_sub(rhi, rlo, p2h, p2l)
    q3 = (r2hi + r2lo) / bhi
    shi, slo = _dd_quick_two_sum(q1, q2)
    return _dd_add(shi, slo, q3, z)


def _dd_sqrt_scalar(ahi: float, alo: float) -> Tuple[float, float]:
    if ahi < 0.0 or (ahi == 0.0 and alo <= 0.0):
        return 0.0, 0.0
    scale_exp = 120 if ahi < 1e-200 else (-120 if ahi > 1e200 else 0)
    if scale_exp != 0:
        ahi = math.ldexp(ahi, 2 * scale_exp)
        alo = math.ldexp(alo, 2 * scale_exp)
    x = math.sqrt(max(0.0, ahi + alo))
    if x == 0.0:
        return 0.0, 0.0
    x2h, x2l = _dd_two_prod(x, x)
    rhi, rlo = _dd_sub(ahi, alo, x2h, x2l)
    yhi, ylo = _dd_quick_two_sum(x, (rhi + rlo) / (2.0 * x))
    y2h, y2l = _dd_mul(yhi, ylo, yhi, ylo)
    r2hi, r2lo = _dd_sub(ahi, alo, y2h, y2l)
    yhi, ylo = _dd_add(yhi, ylo, (r2hi + r2lo) / (2.0 * yhi), 0.0)
    if scale_exp != 0:
        return math.ldexp(yhi, -scale_exp), math.ldexp(ylo, -scale_exp)
    return float(yhi), float(ylo)


def _dd_matmul(Ahi: np.ndarray, Alo: np.ndarray, Bhi: np.ndarray, Blo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R, K = Ahi.shape
    _, C = Bhi.shape
    Shi = np.zeros((R, C), dtype=np.float64)
    Slo = np.zeros((R, C), dtype=np.float64)
    for k in range(K):
        phi, plo = _dd_mul(Ahi[:, k : k + 1], Alo[:, k : k + 1], Bhi[k : k + 1, :], Blo[k : k + 1, :])
        Shi, Slo = _dd_add(Shi, Slo, phi, plo)
    return Shi, Slo


def _dd_sym(Ahi: np.ndarray, Alo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    shi, slo = _dd_add(Ahi, Alo, Ahi.T, Alo.T)
    return 0.5 * shi, 0.5 * slo


def _dd_eigh_sym(
    Ahi: np.ndarray,
    Alo: np.ndarray,
    max_sweeps: int = 28,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """106-bit two-sided cyclic Jacobi symmetric eigendecomposition with underflow-safe scaling."""
    m = Ahi.shape[0]
    Dhi, Dlo = _dd_sym(Ahi.copy(), Alo.copy())
    Vhi = np.eye(m, dtype=np.float64)
    Vlo = np.zeros((m, m), dtype=np.float64)
    if m <= 1:
        return Dhi.diagonal().copy(), Dlo.diagonal().copy(), Vhi, Vlo

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(m - 1):
            for q in range(p + 1, m):
                apq_hi, apq_lo = float(Dhi[p, q]), float(Dlo[p, q])
                app_hi, app_lo = float(Dhi[p, p]), float(Dlo[p, p])
                aqq_hi, aqq_lo = float(Dhi[q, q]), float(Dlo[q, q])
                abs_apq = abs(apq_hi) + abs(apq_lo)
                if abs_apq == 0.0:
                    continue
                scale_pq = math.sqrt(max(0.0, abs(app_hi))) * math.sqrt(max(0.0, abs(aqq_hi)))
                rel_off = abs_apq / scale_pq if scale_pq > 0.0 else 1.0
                if rel_off > max_off:
                    max_off = rel_off
                if scale_pq > 0.0 and rel_off <= 1e-31:
                    continue

                diff_hi, diff_lo = _dd_sub(aqq_hi, aqq_lo, app_hi, app_lo)
                emax = max(abs(diff_hi), abs(apq_hi))
                if emax == 0.0:
                    continue
                _, exp_s = math.frexp(emax)
                dh_s, dl_s = math.ldexp(diff_hi, -exp_s), math.ldexp(diff_lo, -exp_s)
                ah_s, al_s = math.ldexp(apq_hi, -exp_s), math.ldexp(apq_lo, -exp_s)
                if abs(ah_s) <= 1e-20 * abs(dh_s):
                    thi, tlo = _dd_div(ah_s, al_s, dh_s, dl_s)
                else:
                    tau_hi, tau_lo = _dd_div(dh_s, dl_s, 2.0 * ah_s, 2.0 * al_s)
                    sgn = -1.0 if (tau_hi < 0.0 or (tau_hi == 0.0 and tau_lo < 0.0)) else 1.0
                    ath, atl = abs(tau_hi), (tau_lo if sgn > 0 else -tau_lo)
                    if ath > 1e16:
                        thi, tlo = _dd_div(0.5 * sgn, 0.0, ath, atl)
                    else:
                        t2h, t2l = _dd_mul(ath, atl, ath, atl)
                        sq_h, sq_l = _dd_sqrt_scalar(*_dd_add(1.0, 0.0, t2h, t2l))
                        thi, tlo = _dd_div(sgn, 0.0, *_dd_add(ath, atl, sq_h, sq_l))

                tsq_h, tsq_l = _dd_mul(thi, tlo, thi, tlo)
                cden_h, cden_l = _dd_sqrt_scalar(*_dd_add(1.0, 0.0, tsq_h, tsq_l))
                chi, clo = _dd_div(1.0, 0.0, cden_h, cden_l)
                shi, slo = _dd_mul(thi, tlo, chi, clo)

                dp_hi, dp_lo = Dhi[:, p].copy(), Dlo[:, p].copy()
                dq_hi, dq_lo = Dhi[:, q].copy(), Dlo[:, q].copy()
                np_hi, np_lo = _dd_sub(*_dd_mul(chi, clo, dp_hi, dp_lo), *_dd_mul(shi, slo, dq_hi, dq_lo))
                nq_hi, nq_lo = _dd_add(*_dd_mul(shi, slo, dp_hi, dp_lo), *_dd_mul(chi, clo, dq_hi, dq_lo))
                Dhi[:, p], Dlo[:, p] = np_hi, np_lo
                Dhi[p, :], Dlo[p, :] = np_hi, np_lo
                Dhi[:, q], Dlo[:, q] = nq_hi, nq_lo
                Dhi[q, :], Dlo[q, :] = nq_hi, nq_lo

                c_app = _dd_mul(chi, clo, *_dd_mul(chi, clo, app_hi, app_lo))
                s_aqq = _dd_mul(shi, slo, *_dd_mul(shi, slo, aqq_hi, aqq_lo))
                cs_apq = _dd_mul(2.0 * chi, 2.0 * clo, *_dd_mul(shi, slo, apq_hi, apq_lo))
                Dhi[p, p], Dlo[p, p] = _dd_sub(*_dd_add(*c_app, *s_aqq), *cs_apq)

                s_app = _dd_mul(shi, slo, *_dd_mul(shi, slo, app_hi, app_lo))
                c_aqq = _dd_mul(chi, clo, *_dd_mul(chi, clo, aqq_hi, aqq_lo))
                Dhi[q, q], Dlo[q, q] = _dd_add(*_dd_add(*s_app, *c_aqq), *cs_apq)
                Dhi[p, q] = Dlo[p, q] = Dhi[q, p] = Dlo[q, p] = 0.0

                vp_hi, vp_lo = Vhi[:, p].copy(), Vlo[:, p].copy()
                vq_hi, vq_lo = Vhi[:, q].copy(), Vlo[:, q].copy()
                Vhi[:, p], Vlo[:, p] = _dd_sub(*_dd_mul(chi, clo, vp_hi, vp_lo), *_dd_mul(shi, slo, vq_hi, vq_lo))
                Vhi[:, q], Vlo[:, q] = _dd_add(*_dd_mul(shi, slo, vp_hi, vp_lo), *_dd_mul(chi, clo, vq_hi, vq_lo))
        if max_off <= 1e-31:
            break

    eval_hi = Dhi.diagonal().copy()
    eval_lo = Dlo.diagonal().copy()
    order = sorted(range(m), key=lambda i: (eval_hi[i], eval_lo[i]), reverse=True)
    return eval_hi[order], eval_lo[order], Vhi[:, order], Vlo[:, order]


def _dd_col_jacobi(
    Ghi_in: np.ndarray,
    Glo_in: np.ndarray,
    max_sweeps: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """106-bit scaled-norm one-sided column-Jacobi SVD (ISS-31, ISS-34: zero app*aqq underflow)."""
    Ghi = Ghi_in.copy()
    Glo = Glo_in.copy()
    L, k = Ghi.shape
    Jhi = np.eye(k, dtype=np.float64)
    Jlo = np.zeros((k, k), dtype=np.float64)
    if k == 0:
        return Jhi, Jlo, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    def _col_norm_dd(col_hi: np.ndarray, col_lo: np.ndarray) -> Tuple[float, float, int]:
        mx = float(np.max(np.abs(col_hi)))
        if mx == 0.0:
            mx_lo = float(np.max(np.abs(col_lo)))
            if mx_lo == 0.0:
                return 0.0, 0.0, 0
            mx = mx_lo
        _, exp2 = math.frexp(mx)
        sh = -exp2
        ch = np.ldexp(col_hi, sh)
        cl = np.ldexp(col_lo, sh)
        nh, nl = 0.0, 0.0
        for r in range(L):
            sqh, sql = _dd_mul(float(ch[r]), float(cl[r]), float(ch[r]), float(cl[r]))
            nh, nl = _dd_add(nh, nl, sqh, sql)
        rh, rl = _dd_sqrt_scalar(nh, nl)
        return math.ldexp(rh, -sh), math.ldexp(rl, -sh), exp2

    norms_init = [_col_norm_dd(Ghi[:, c], Glo[:, c])[0] for c in range(k)]
    perm = sorted(range(k), key=lambda c: (norms_init[c], -c), reverse=True)
    Ghi, Glo = Ghi[:, perm], Glo[:, perm]
    Jhi, Jlo = Jhi[:, perm], Jlo[:, perm]

    for _ in range(max_sweeps):
        max_cos = 0.0
        for p in range(k - 1):
            for q in range(p + 1, k):
                nph, npl, exp_p = _col_norm_dd(Ghi[:, p], Glo[:, p])
                nqh, nql, exp_q = _col_norm_dd(Ghi[:, q], Glo[:, q])
                if nph <= 0.0 or nqh <= 0.0:
                    continue
                gp_h = np.ldexp(Ghi[:, p], -exp_p)
                gp_l = np.ldexp(Glo[:, p], -exp_p)
                gq_h = np.ldexp(Ghi[:, q], -exp_q)
                gq_l = np.ldexp(Glo[:, q], -exp_q)
                rph, rpl = math.ldexp(nph, -exp_p), math.ldexp(npl, -exp_p)
                rqh, rql = math.ldexp(nqh, -exp_q), math.ldexp(nql, -exp_q)

                doth, dotl = 0.0, 0.0
                for r in range(L):
                    ph_r, pl_r = _dd_mul(float(gp_h[r]), float(gp_l[r]), float(gq_h[r]), float(gq_l[r]))
                    doth, dotl = _dd_add(doth, dotl, ph_r, pl_r)
                cosh, cosl = _dd_div(doth, dotl, *_dd_mul(rph, rpl, rqh, rql))
                abs_cos = abs(cosh)
                if abs_cos > max_cos:
                    max_cos = abs_cos
                if abs_cos <= 1e-31:
                    continue

                exp_diff = exp_q - exp_p
                if exp_diff < -60:
                    rat_h, rat_l = _dd_div(math.ldexp(rqh, exp_diff), math.ldexp(rql, exp_diff), rph, rpl)
                    thi, tlo = _dd_mul(-rat_h, -rat_l, cosh, cosl)
                elif exp_diff > 60:
                    rat_h, rat_l = _dd_div(math.ldexp(rph, -exp_diff), math.ldexp(rpl, -exp_diff), rqh, rql)
                    thi, tlo = _dd_mul(rat_h, rat_l, cosh, cosl)
                else:
                    emax = max(exp_p, exp_q)
                    sp_h, sp_l = math.ldexp(nph, -emax), math.ldexp(npl, -emax)
                    sq_h, sq_l = math.ldexp(nqh, -emax), math.ldexp(nql, -emax)
                    app_h, app_l = _dd_mul(sp_h, sp_l, sp_h, sp_l)
                    aqq_h, aqq_l = _dd_mul(sq_h, sq_l, sq_h, sq_l)
                    apq_h, apq_l = _dd_mul(*_dd_mul(sp_h, sp_l, sq_h, sq_l), cosh, cosl)
                    diff_h, diff_l = _dd_sub(aqq_h, aqq_l, app_h, app_l)
                    tau_h, tau_l = _dd_div(diff_h, diff_l, 2.0 * apq_h, 2.0 * apq_l)
                    sgn = -1.0 if (tau_h < 0.0 or (tau_h == 0.0 and tau_l < 0.0)) else 1.0
                    ath, atl = abs(tau_h), (tau_l if sgn > 0 else -tau_l)
                    if ath > 1e16:
                        thi, tlo = _dd_div(0.5 * sgn, 0.0, ath, atl)
                    else:
                        t2h, t2l = _dd_mul(ath, atl, ath, atl)
                        sq_t = _dd_sqrt_scalar(*_dd_add(1.0, 0.0, t2h, t2l))
                        thi, tlo = _dd_div(sgn, 0.0, *_dd_add(ath, atl, *sq_t))

                tsq_h, tsq_l = _dd_mul(thi, tlo, thi, tlo)
                ch_den = _dd_sqrt_scalar(*_dd_add(1.0, 0.0, tsq_h, tsq_l))
                chi, clo = _dd_div(1.0, 0.0, *ch_den)
                shi, slo = _dd_mul(thi, tlo, chi, clo)

                col_ph, col_pl = Ghi[:, p].copy(), Glo[:, p].copy()
                col_qh, col_ql = Ghi[:, q].copy(), Glo[:, q].copy()
                Ghi[:, p], Glo[:, p] = _dd_sub(*_dd_mul(chi, clo, col_ph, col_pl), *_dd_mul(shi, slo, col_qh, col_ql))
                Ghi[:, q], Glo[:, q] = _dd_add(*_dd_mul(shi, slo, col_ph, col_pl), *_dd_mul(chi, clo, col_qh, col_ql))

                j_ph, j_pl = Jhi[:, p].copy(), Jlo[:, p].copy()
                j_qh, j_ql = Jhi[:, q].copy(), Jlo[:, q].copy()
                Jhi[:, p], Jlo[:, p] = _dd_sub(*_dd_mul(chi, clo, j_ph, j_pl), *_dd_mul(shi, slo, j_qh, j_ql))
                Jhi[:, q], Jlo[:, q] = _dd_add(*_dd_mul(shi, slo, j_ph, j_pl), *_dd_mul(chi, clo, j_qh, j_ql))
        if max_cos <= 1e-30:
            break

    sv_hi = np.zeros(k, dtype=np.float64)
    sv_lo = np.zeros(k, dtype=np.float64)
    for c in range(k):
        sv_hi[c], sv_lo[c], _ = _col_norm_dd(Ghi[:, c], Glo[:, c])
    ord_s = sorted(range(k), key=lambda i: (sv_hi[i], sv_lo[i], -i), reverse=True)
    return Jhi[:, ord_s], Jlo[:, ord_s], sv_hi[ord_s], sv_lo[ord_s]


def _dd_factor_to_spd_roots(
    L_hi: np.ndarray,
    L_lo: np.ndarray,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """Convert separated-column-scale 106-bit factor L (L L^T = M) into (M^{1/2}, M^{-1/2}, U_M, lambda_M) (ISS-49)."""
    m = L_hi.shape[0]
    J_hi, J_lo, s_hi, s_lo = _dd_col_jacobi(L_hi, L_lo)
    if float(s_hi[-1] + s_lo[-1]) <= 0.0:
        raise ValueError("Matrix passed to _dd_spd_roots_and_spectrum is numerically singular.")
    G_orth_hi, G_orth_lo = _dd_matmul(L_hi, L_lo, J_hi, J_lo)
    s_inv_hi = np.zeros(m, dtype=np.float64)
    s_inv_lo = np.zeros(m, dtype=np.float64)
    lam_hi = np.zeros(m, dtype=np.float64)
    lam_lo = np.zeros(m, dtype=np.float64)
    for i in range(m):
        s_inv_hi[i], s_inv_lo[i] = _dd_div(1.0, 0.0, float(s_hi[i]), float(s_lo[i]))
        if not math.isfinite(float(s_inv_hi[i])) or abs(float(s_inv_hi[i])) > 1e153:
            raise ValueError(
                "Covariance block exceeds IEEE-754 binary64 precision range (inverse square root overflows float64)."
            )
        lam_hi[i], lam_lo[i] = _dd_mul(float(s_hi[i]), float(s_lo[i]), float(s_hi[i]), float(s_lo[i]))
    U_hi, U_lo = _dd_mul(G_orth_hi, G_orth_lo, s_inv_hi[None, :], s_inv_lo[None, :])
    Mhalf = _dd_sym(*_dd_matmul(*_dd_mul(U_hi, U_lo, s_hi[None, :], s_lo[None, :]), U_hi.T, U_lo.T))
    Minvhalf = _dd_sym(*_dd_matmul(*_dd_mul(U_hi, U_lo, s_inv_hi[None, :], s_inv_lo[None, :]), U_hi.T, U_lo.T))
    return Mhalf, Minvhalf, (U_hi, U_lo), (lam_hi, lam_lo)


def _dd_spd_roots_and_spectrum(
    M_f64: np.ndarray,
    M_lo: Optional[np.ndarray] = None,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """Compute 106-bit (M^{1/2}, M^{-1/2}, U_M, lambda_M) preserving multiscale correlated modes."""
    m = M_f64.shape[0]
    sym_hi, sym_lo = _dd_sym(M_f64, np.zeros_like(M_f64) if M_lo is None else M_lo)
    diag_vals = np.diag(sym_hi) + np.diag(sym_lo)
    if diag_vals.size == 0 or np.any(diag_vals <= 0.0):
        raise ValueError("Matrix passed to _dd_spd_roots_and_spectrum is not strictly positive definite.")
    exps = np.floor(0.5 * np.log2(diag_vals)).astype(np.int32)
    d_p2 = np.ldexp(np.ones(m, dtype=np.float64), exps)
    di_p2 = 1.0 / d_p2
    R_eq_hi = (sym_hi * di_p2[:, None]) * di_p2[None, :]
    R_eq_lo = (sym_lo * di_p2[:, None]) * di_p2[None, :]
    ev_r_hi, ev_r_lo, Vr_hi, Vr_lo = _dd_eigh_sym(R_eq_hi, R_eq_lo)
    if float(ev_r_hi[-1] + ev_r_lo[-1]) <= 0.0:
        raise ValueError("Matrix passed to _dd_spd_roots_and_spectrum is not strictly positive definite.")
    sr_hi = np.zeros(m, dtype=np.float64)
    sr_lo = np.zeros(m, dtype=np.float64)
    for i in range(m):
        sr_hi[i], sr_lo[i] = _dd_sqrt_scalar(float(ev_r_hi[i]), float(ev_r_lo[i]))
    L_hi, L_lo = _dd_mul(Vr_hi * d_p2[:, None], Vr_lo * d_p2[:, None], sr_hi[None, :], sr_lo[None, :])
    return _dd_factor_to_spd_roots(L_hi, L_lo)


def _dd_rank1_factor_update(
    L_hi: np.ndarray,
    L_lo: np.ndarray,
    Linv_hi: np.ndarray,
    Linv_lo: np.ndarray,
    u_hi: np.ndarray,
    u_lo: np.ndarray,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Update 106-bit factor L (L L^T = M_0) and L^{-1} for M_new = M_0 + gamma * u u^T preserving separated scales (ISS-49, ISS-59)."""
    m = int(L_hi.shape[0])
    if gamma <= 0.0:
        return L_hi, L_lo, Linv_hi, Linv_lo
    a_dd = _dd_matmul(Linv_hi, Linv_lo, u_hi[:, None], u_lo[:, None])
    ah, al = a_dd[0][:, 0], a_dd[1][:, 0]
    na_h, na_l = _dd_vec_norm_scaled(ah, al)
    if float(na_h + na_l) <= 0.0:
        return L_hi, L_lo, Linv_hi, Linv_lo
    qa_h, qa_l = _dd_div(ah, al, na_h, na_l)

    Qa_hi = np.zeros((m, m), dtype=np.float64)
    Qa_lo = np.zeros((m, m), dtype=np.float64)
    Qa_hi[:, 0] = qa_h
    Qa_lo[:, 0] = qa_l
    drop_idx = int(np.argmax(np.abs(qa_h + qa_l)))
    col_ptr = 1
    for e_idx in range(m):
        if e_idx == drop_idx:
            continue
        vh = np.zeros(m, dtype=np.float64)
        vl = np.zeros(m, dtype=np.float64)
        vh[e_idx] = 1.0
        for _ in range(2):
            for prev_c in range(col_ptr):
                pr_h, pr_l = _dd_mul(Qa_hi[:, prev_c], Qa_lo[:, prev_c], vh, vl)
                dh, dl = 0.0, 0.0
                for r_i in range(m):
                    dh, dl = _dd_add(dh, dl, float(pr_h[r_i]), float(pr_l[r_i]))
                sub_h, sub_l = _dd_mul(Qa_hi[:, prev_c], Qa_lo[:, prev_c], dh, dl)
                vh, vl = _dd_sub(vh, vl, sub_h, sub_l)
        n_vh, n_vl = _dd_vec_norm_scaled(vh, vl)
        Qa_hi[:, col_ptr], Qa_lo[:, col_ptr] = _dd_div(vh, vl, n_vh, n_vl)
        col_ptr += 1

    rg_h, rg_l = _dd_sqrt_scalar(gamma, 0.0)
    ta_h, ta_l = _dd_mul(rg_h, rg_l, na_h, na_l)
    if ta_h > 1e50:
        inv_ta = _dd_div(1.0, 0.0, ta_h, ta_l)
        inv_ta2 = _dd_mul(inv_ta[0], inv_ta[1], inv_ta[0], inv_ta[1])
        gam_rt = _dd_mul(ta_h, ta_l, *_dd_sqrt_scalar(*_dd_add(1.0, 0.0, inv_ta2[0], inv_ta2[1])))
    else:
        ta2 = _dd_mul(ta_h, ta_l, ta_h, ta_l)
        gam_rt = _dd_sqrt_scalar(*_dd_add(1.0, 0.0, ta2[0], ta2[1]))
    igam_rt = _dd_div(1.0, 0.0, gam_rt[0], gam_rt[1])

    Qa_sc_hi = Qa_hi.copy()
    Qa_sc_lo = Qa_lo.copy()
    Qa_sc_hi[:, 0], Qa_sc_lo[:, 0] = _dd_mul(Qa_hi[:, 0], Qa_lo[:, 0], gam_rt[0], gam_rt[1])
    L_new_hi, L_new_lo = _dd_matmul(L_hi, L_lo, Qa_sc_hi, Qa_sc_lo)

    Qat_inv_hi = Qa_hi.T.copy()
    Qat_inv_lo = Qa_lo.T.copy()
    Qat_inv_hi[0, :], Qat_inv_lo[0, :] = _dd_mul(Qat_inv_hi[0, :], Qat_inv_lo[0, :], igam_rt[0], igam_rt[1])
    Linv_new_hi, Linv_new_lo = _dd_matmul(Qat_inv_hi, Qat_inv_lo, Linv_hi, Linv_lo)
    return L_new_hi, L_new_lo, Linv_new_hi, Linv_new_lo


def _dd_cov_block_roots(
    Sigma_base: np.ndarray,
    omega2: float,
    tau2: float,
    v_j: Optional[np.ndarray] = None,
    rho_val: Optional[float] = None,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]:
    """Compute exact 106-bit (Phi_dd, Phi^{1/2}, Phi^{-1/2}, U_Phi, lam_Phi) via Woodbury separated-scale factor (ISS-49, ISS-59)."""
    m = int(Sigma_base.shape[0])
    w2 = max(0.0, float(omega2))
    t2 = max(0.0, float(tau2))
    base_sym = 0.5 * (Sigma_base + Sigma_base.T)
    z_m = np.zeros((m, m), dtype=np.float64)
    Sig0_hi, Sig0_lo = _dd_sym(*_dd_add(base_sym, z_m, w2 * np.eye(m, dtype=np.float64), z_m))
    Phi_dd = _dd_sym(*_dd_add(Sig0_hi, Sig0_lo, t2 * np.ones((m, m), dtype=np.float64), z_m))

    if m == 1:
        p_h, p_l = float(Phi_dd[0][0, 0]), float(Phi_dd[1][0, 0])
        if p_h + p_l <= 0.0:
            raise ValueError("Working covariance block Phi_j is not strictly positive definite.")
        s_h, s_l = _dd_sqrt_scalar(p_h, p_l)
        si_h, si_l = _dd_div(1.0, 0.0, s_h, s_l)
        if not math.isfinite(si_h) or abs(si_h) > 1e153:
            raise ValueError("Working covariance block Phi_j exceeds IEEE-754 binary64 precision range.")
        return (
            Phi_dd,
            (np.array([[s_h]], dtype=np.float64), np.array([[s_l]], dtype=np.float64)),
            (np.array([[si_h]], dtype=np.float64), np.array([[si_l]], dtype=np.float64)),
            (np.ones((1, 1), dtype=np.float64), np.zeros((1, 1), dtype=np.float64)),
            (np.array([p_h], dtype=np.float64), np.array([p_l], dtype=np.float64)),
        )

    if v_j is not None and rho_val is not None and float(rho_val) > 0.0:
        rho_f = float(rho_val)
        omr = 1.0 - rho_f
        LD_hi = np.zeros((m, m), dtype=np.float64)
        LD_lo = np.zeros((m, m), dtype=np.float64)
        LDi_hi = np.zeros((m, m), dtype=np.float64)
        LDi_lo = np.zeros((m, m), dtype=np.float64)
        s_hi = np.zeros(m, dtype=np.float64)
        s_lo = np.zeros(m, dtype=np.float64)
        for i in range(m):
            vj_i = float(v_j[i])
            s_hi[i], s_lo[i] = _dd_sqrt_scalar(vj_i, 0.0)
            dv_h, dv_l = _dd_two_prod(omr, vj_i)
            di_h, di_l = _dd_add(dv_h, dv_l, w2, 0.0)
            rt_d = _dd_sqrt_scalar(di_h, di_l)
            irt_d = _dd_div(1.0, 0.0, rt_d[0], rt_d[1])
            LD_hi[i, i], LD_lo[i, i] = rt_d
            LDi_hi[i, i], LDi_lo[i, i] = irt_d
        L0_hi, L0_lo, L0i_hi, L0i_lo = _dd_rank1_factor_update(LD_hi, LD_lo, LDi_hi, LDi_lo, s_hi, s_lo, rho_f)
    else:
        diag_0 = np.diag(Sig0_hi) + np.diag(Sig0_lo)
        if np.any(diag_0 <= 0.0):
            raise ValueError("Within-study covariance block Sigma0_j must have strictly positive diagonal.")
        exps_0 = np.floor(0.5 * np.log2(diag_0)).astype(np.int32)
        d0_p2 = np.ldexp(np.ones(m, dtype=np.float64), exps_0)
        di0_p2 = 1.0 / d0_p2
        R0_hi = (Sig0_hi * di0_p2[:, None]) * di0_p2[None, :]
        R0_lo = (Sig0_lo * di0_p2[:, None]) * di0_p2[None, :]
        ev0_hi, ev0_lo, V0_hi, V0_lo = _dd_eigh_sym(R0_hi, R0_lo)
        if float(ev0_hi[-1] + ev0_lo[-1]) <= 0.0:
            raise ValueError("Within-study covariance block Sigma0_j is not strictly positive definite.")

        sr0_hi = np.zeros(m, dtype=np.float64)
        sr0_lo = np.zeros(m, dtype=np.float64)
        isr0_hi = np.zeros(m, dtype=np.float64)
        isr0_lo = np.zeros(m, dtype=np.float64)
        for i in range(m):
            sr0_hi[i], sr0_lo[i] = _dd_sqrt_scalar(float(ev0_hi[i]), float(ev0_lo[i]))
            isr0_hi[i], isr0_lo[i] = _dd_div(1.0, 0.0, float(sr0_hi[i]), float(sr0_lo[i]))
        L0_hi, L0_lo = _dd_mul(V0_hi * d0_p2[:, None], V0_lo * d0_p2[:, None], sr0_hi[None, :], sr0_lo[None, :])
        L0i_hi, L0i_lo = _dd_mul(
            V0_hi.T * di0_p2[None, :], V0_lo.T * di0_p2[None, :], isr0_hi[:, None], isr0_lo[:, None]
        )

    if t2 <= 0.0:
        Ph_dd, Pih_dd, Uphi_dd, lam_dd = _dd_factor_to_spd_roots(L0_hi, L0_lo)
        return Phi_dd, Ph_dd, Pih_dd, Uphi_dd, lam_dd

    ones_v = np.ones(m, dtype=np.float64)
    L_phi_hi, L_phi_lo, _, _ = _dd_rank1_factor_update(
        L0_hi, L0_lo, L0i_hi, L0i_lo, ones_v, np.zeros(m, dtype=np.float64), t2
    )
    Ph_dd, Pih_dd, Uphi_dd, lam_dd = _dd_factor_to_spd_roots(L_phi_hi, L_phi_lo)
    return Phi_dd, Ph_dd, Pih_dd, Uphi_dd, lam_dd


def _jacobi_col_orth_f64(G_in: np.ndarray, max_sweeps: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """Underflow-safe binary64 one-sided column-Jacobi orthogonalization (ISS-31, ISS-72)."""
    G = G_in.copy()
    L, k = G.shape
    J_rot = np.eye(k, dtype=np.float64)
    if k == 0:
        return J_rot, np.zeros(0, dtype=np.float64)

    def _scaled_norm(col: np.ndarray) -> Tuple[float, int]:
        mx = float(np.max(np.abs(col)))
        if mx == 0.0:
            return 0.0, 0
        _, exp2 = math.frexp(mx)
        cs = np.ldexp(col, -exp2)
        return math.ldexp(math.sqrt(float(cs @ cs)), exp2), exp2

    if k == 1:
        return J_rot, np.array([_scaled_norm(G[:, 0])[0]], dtype=np.float64)

    cn_init = [_scaled_norm(G[:, c])[0] for c in range(k)]
    perm = sorted(range(k), key=lambda c: (cn_init[c], -c), reverse=True)
    G = G[:, perm]
    J_rot = J_rot[:, perm]

    for _ in range(max_sweeps):
        max_cos = 0.0
        for p in range(k - 1):
            for q in range(p + 1, k):
                np_n, exp_p = _scaled_norm(G[:, p])
                nq_n, exp_q = _scaled_norm(G[:, q])
                if np_n <= 0.0 or nq_n <= 0.0:
                    continue
                gp_s = np.ldexp(G[:, p], -exp_p) / math.ldexp(np_n, -exp_p)
                gq_s = np.ldexp(G[:, q], -exp_q) / math.ldexp(nq_n, -exp_q)
                cos_signed = max(-1.0, min(1.0, float(gp_s @ gq_s)))
                cos_pq = abs(cos_signed)
                if cos_pq > max_cos:
                    max_cos = cos_pq
                if cos_pq <= 1e-15:
                    continue
                exp_diff = exp_q - exp_p
                if exp_diff < -30:
                    t = -(math.ldexp(nq_n, -exp_p) / math.ldexp(np_n, -exp_p)) * cos_signed
                elif exp_diff > 30:
                    t = (math.ldexp(np_n, -exp_q) / math.ldexp(nq_n, -exp_q)) * cos_signed
                else:
                    emax = max(exp_p, exp_q)
                    rp = math.ldexp(np_n, -emax)
                    rq = math.ldexp(nq_n, -emax)
                    denom = 2.0 * rp * rq * cos_signed
                    if abs(denom) <= 1e-300:
                        continue
                    tau = ((rq - rp) * (rq + rp)) / denom
                    t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                gp, gq = G[:, p].copy(), G[:, q].copy()
                G[:, p] = c * gp - s * gq
                G[:, q] = s * gp + c * gq
                jp, jq = J_rot[:, p].copy(), J_rot[:, q].copy()
                J_rot[:, p] = c * jp - s * jq
                J_rot[:, q] = s * jp + c * jq
        if max_cos <= 1e-15:
            break

    s_vals = np.array([_scaled_norm(G[:, c])[0] for c in range(k)], dtype=np.float64)
    ord_s = sorted(range(k), key=lambda i: (float(s_vals[i]), -i), reverse=True)
    return J_rot[:, ord_s], s_vals[ord_s]


def _jacobi_col_orth_with_u_f64(G_in: np.ndarray, max_sweeps: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-sided column-Jacobi SVD G_in @ J_rot = U_orth * s_vals preserving multiscale singular values (ISS-49)."""
    G = G_in.copy()
    L, k = G.shape
    J_rot = np.eye(k, dtype=np.float64)

    def _scaled_norm(col: np.ndarray) -> Tuple[float, int]:
        mx = float(np.max(np.abs(col)))
        if mx == 0.0:
            return 0.0, 0
        _, exp2 = math.frexp(mx)
        cs = np.ldexp(col, -exp2)
        return math.ldexp(math.sqrt(float(cs @ cs)), exp2), exp2

    if k == 0:
        return J_rot, np.zeros(0, dtype=np.float64), np.zeros((L, 0), dtype=np.float64)
    if k == 1:
        s0, e0 = _scaled_norm(G[:, 0])
        if s0 <= 0.0:
            raise np.linalg.LinAlgError("Whitened design matrix is numerically singular.")
        u0 = np.ldexp(G[:, 0], -e0) / math.ldexp(s0, -e0)
        return J_rot, np.array([s0], dtype=np.float64), u0[:, None]

    cn_init = [_scaled_norm(G[:, c])[0] for c in range(k)]
    perm = sorted(range(k), key=lambda c: (cn_init[c], -c), reverse=True)
    G = G[:, perm]
    J_rot = J_rot[:, perm]

    for _ in range(max_sweeps):
        max_cos = 0.0
        for p in range(k - 1):
            for q in range(p + 1, k):
                np_n, exp_p = _scaled_norm(G[:, p])
                nq_n, exp_q = _scaled_norm(G[:, q])
                if np_n <= 0.0 or nq_n <= 0.0:
                    continue
                gp_s = np.ldexp(G[:, p], -exp_p) / math.ldexp(np_n, -exp_p)
                gq_s = np.ldexp(G[:, q], -exp_q) / math.ldexp(nq_n, -exp_q)
                cos_signed = max(-1.0, min(1.0, float(gp_s @ gq_s)))
                cos_pq = abs(cos_signed)
                if cos_pq > max_cos:
                    max_cos = cos_pq
                if cos_pq <= 1e-15:
                    continue
                exp_diff = exp_q - exp_p
                if exp_diff < -30:
                    t = -(math.ldexp(nq_n, -exp_p) / math.ldexp(np_n, -exp_p)) * cos_signed
                elif exp_diff > 30:
                    t = (math.ldexp(np_n, -exp_q) / math.ldexp(nq_n, -exp_q)) * cos_signed
                else:
                    emax = max(exp_p, exp_q)
                    rp = math.ldexp(np_n, -emax)
                    rq = math.ldexp(nq_n, -emax)
                    denom = 2.0 * rp * rq * cos_signed
                    if abs(denom) <= 1e-300:
                        continue
                    tau = ((rq - rp) * (rq + rp)) / denom
                    t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                gp, gq = G[:, p].copy(), G[:, q].copy()
                G[:, p] = c * gp - s * gq
                G[:, q] = s * gp + c * gq
                jp, jq = J_rot[:, p].copy(), J_rot[:, q].copy()
                J_rot[:, p] = c * jp - s * jq
                J_rot[:, q] = s * jp + c * jq
        if max_cos <= 1e-15:
            break

    s_list = [_scaled_norm(G[:, c]) for c in range(k)]
    s_vals = np.array([sv for sv, _ in s_list], dtype=np.float64)
    ord_s = sorted(range(k), key=lambda i: (float(s_vals[i]), -i), reverse=True)
    s_sorted = s_vals[ord_s]
    if float(s_sorted[-1]) <= 0.0:
        raise np.linalg.LinAlgError("Whitened design matrix is numerically singular.")
    J_sorted = J_rot[:, ord_s]
    G_sorted = G[:, ord_s]
    exp_sorted = [s_list[i][1] for i in ord_s]
    U_orth = np.empty((L, k), dtype=np.float64)
    for c_i in range(k):
        ec = exp_sorted[c_i]
        U_orth[:, c_i] = np.ldexp(G_sorted[:, c_i], -ec) / math.ldexp(float(s_sorted[c_i]), -ec)
        for p_i in range(c_i):
            U_orth[:, c_i] -= float(U_orth[:, p_i] @ U_orth[:, c_i]) * U_orth[:, p_i]
        n_u, eu = _scaled_norm(U_orth[:, c_i])
        if n_u <= 0.0:
            raise np.linalg.LinAlgError("Whitened design orthonormal basis collapsed.")
        U_orth[:, c_i] = np.ldexp(U_orth[:, c_i], -eu) / math.ldexp(n_u, -eu)
    return J_sorted, s_sorted, U_orth


def sym_sqrt(mat: np.ndarray) -> np.ndarray:
    """Compute the unique symmetric positive semidefinite square root via eigendecomposition."""
    sym = 0.5 * (mat + mat.T)
    if sym.size == 0:
        return sym.copy()
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, 0.0)
    out = (eigvecs * np.sqrt(clipped)) @ eigvecs.T
    return 0.5 * (out + out.T)


def _jacobi_sym_inv_half_from_factor(
    U_phi: np.ndarray,
    s_phi: np.ndarray,
    W_F: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Compute (Z Z^T)^{+1/2} where Z = U_phi @ diag(s_phi^2) @ W_F via scaled-norm one-sided Jacobi (ISS-31)."""
    m_j, r_j = W_F.shape
    G = (W_F.T * (s_phi * s_phi)[None, :]).copy()
    J_sorted, s_vals = _jacobi_col_orth_f64(G)
    s_sorted = s_vals[:r_j]
    J_keep = J_sorted[:, :r_j]
    pos = s_sorted > 0.0
    s_pos = s_sorted[pos]
    if s_pos.size == 0:
        return np.zeros((m_j, m_j), dtype=np.float64), 0
    U_z = U_phi @ J_keep[:, pos]
    C_inv_half = (U_z * (1.0 / s_pos)) @ U_z.T
    return 0.5 * (C_inv_half + C_inv_half.T), int(s_pos.size)


def sym_spd_roots_and_spectrum(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Phi^{1/2}, Phi^{-1/2}, orthogonal eigenvectors U_phi, and root singular values s_phi."""
    sym = 0.5 * (mat + mat.T)
    diag_vals = np.diag(sym)
    if diag_vals.size == 0 or np.any(diag_vals <= 0.0):
        raise ValueError("Matrix passed to sym_spd_roots is not strictly positive definite.")
    d_scale = np.sqrt(diag_vals)
    inv_d = 1.0 / d_scale
    R = (sym * inv_d[:, None]) * inv_d[None, :]
    R = 0.5 * (R + R.T)
    eig_r, vec_r = np.linalg.eigh(R)
    if float(np.min(eig_r)) <= 0.0:
        raise ValueError("Matrix passed to sym_spd_roots is not strictly positive definite.")
    L = (d_scale[:, None] * vec_r) * np.sqrt(eig_r)[None, :]
    U_l, s_l = _jacobi_col_orth_f64(L.T)
    if float(np.min(s_l)) <= 0.0:
        raise ValueError("Matrix passed to sym_spd_roots is numerically singular.")
    half = (U_l * s_l) @ U_l.T
    inv_half = (U_l * (1.0 / s_l)) @ U_l.T
    return 0.5 * (half + half.T), 0.5 * (inv_half + inv_half.T), U_l, s_l


def sym_spd_roots(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric Phi^{1/2} and Phi^{-1/2} via diagonal equilibration + column-Jacobi SVD."""
    half, inv_half, _, _ = sym_spd_roots_and_spectrum(mat)
    return half, inv_half


def sym_inv_sqrt(mat: np.ndarray, rel_tol: float = 1e-12) -> Tuple[np.ndarray, int]:
    """Compute the symmetric Moore-Penrose inverse square root and numerical rank."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    lmax = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if lmax <= 0.0:
        return np.zeros_like(sym), 0
    cutoff = rel_tol * lmax
    keep = eigvals > cutoff
    inv_sqrt_vals = np.where(keep, 1.0 / np.sqrt(np.maximum(eigvals, cutoff)), 0.0)
    rank = int(np.sum(keep))
    out = (eigvecs * inv_sqrt_vals) @ eigvecs.T
    return 0.5 * (out + out.T), rank


def sym_solve_spd(mat: np.ndarray, rhs: Optional[np.ndarray] = None) -> np.ndarray:
    """Invert or solve a symmetric positive definite linear system using diagonally equilibrated Cholesky."""
    sym = 0.5 * (mat + mat.T)
    diag_vals = np.diag(sym)
    if diag_vals.size == 0 or np.any(diag_vals <= 0.0):
        raise np.linalg.LinAlgError("Matrix passed to sym_solve_spd must have positive diagonal.")
    inv_d = 1.0 / np.sqrt(diag_vals)
    R = (sym * inv_d[:, None]) * inv_d[None, :]
    R = 0.5 * (R + R.T)
    chol = np.linalg.cholesky(R)
    if rhs is None:
        eye = np.eye(sym.shape[0], dtype=np.float64)
        z = np.linalg.solve(chol, eye)
        r_inv = np.linalg.solve(chol.T, z)
        inv = (r_inv * inv_d[:, None]) * inv_d[None, :]
        return 0.5 * (inv + inv.T)
    rhs_arr = np.asarray(rhs, dtype=np.float64)
    if rhs_arr.ndim == 1:
        rhs_s = inv_d * rhs_arr
        z = np.linalg.solve(chol, rhs_s)
        sol_s = np.linalg.solve(chol.T, z)
        return inv_d * sol_s
    rhs_s = inv_d[:, None] * rhs_arr
    z = np.linalg.solve(chol, rhs_s)
    sol_s = np.linalg.solve(chol.T, z)
    return inv_d[:, None] * sol_s


def _validate_ci_level(level: Any, name: str = "ci_level") -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float, np.number)):
        raise ValueError(f"'{name}' must be a finite numeric scalar strictly between 0 and 1.")
    fval = float(level)
    if not math.isfinite(fval) or not (0.0 < fval < 1.0):
        raise ValueError(f"'{name}' ({level}) must be finite and lie strictly between 0 and 1.")
    return fval


def _validate_fixed_variance(val: Optional[Any], name: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"'{name}' must be None or a non-negative finite scalar.")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"'{name}' ({val}) must be finite and >= 0.")
    return fval


def _validate_spd_matrix(mat_raw: Any, expected_dim: int, label: str) -> np.ndarray:
    """Validate symmetry and positive definiteness on the diagonally equilibrated correlation form (ISS-09)."""
    arr = np.asarray(mat_raw, dtype=np.float64)
    if arr.shape != (expected_dim, expected_dim):
        raise ValueError(f"{label} has shape {arr.shape}, expected ({expected_dim}, {expected_dim}).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values.")
    diag_raw = np.diag(arr)
    if np.any(diag_raw <= 0.0):
        raise ValueError(f"{label} must be positive definite with strictly positive diagonal entries.")
    sd_raw = np.sqrt(diag_raw)
    denom = np.outer(sd_raw, sd_raw)
    asym_rel = float(np.max(np.abs(arr - arr.T) / denom))
    if asym_rel > 1e-8:
        raise ValueError(f"{label} is not symmetric (max scale-normalized asymmetry {asym_rel:.3e} > 1e-8).")
    sym = 0.5 * (arr + arr.T)
    sd = np.sqrt(np.diag(sym))
    inv_sd = 1.0 / sd
    R_corr = (sym * inv_sd[:, None]) * inv_sd[None, :]
    R_corr = 0.5 * (R_corr + R_corr.T)
    eig_r = np.linalg.eigvalsh(R_corr)
    r_min = float(np.min(eig_r))
    r_max = float(np.max(eig_r))
    if r_min <= 0.0:
        raise ValueError(
            f"{label} must be symmetric positive definite (indefinite/singular correlation form: min_eig={r_min:.3e})."
        )
    if r_min <= 1e-10 * r_max:
        raise ValueError(
            f"{label} is nearly singular in correlation form (min_eig={r_min:.3e}, max_eig={r_max:.3e})."
        )
    return sym


def build_sampling_cov_block(v_j: np.ndarray, rho: float) -> np.ndarray:
    """Construct constant-sampling-correlation covariance block S_j^{1/2} R_j(rho) S_j^{1/2}."""
    if not math.isfinite(float(rho)):
        raise ValueError("Working correlation 'rho' must be finite.")
    m_j = v_j.shape[0]
    if m_j == 1:
        return np.array([[float(v_j[0])]], dtype=np.float64)
    if 1.0 + (m_j - 1.0) * rho <= 1e-10 or rho >= 1.0:
        raise ValueError(
            f"Invalid working correlation rho={rho} for cluster of size m_j={m_j}; "
            f"require -1/(m_j-1) < rho < 1 for m_j >= 2."
        )
    sd_j = np.sqrt(v_j)
    R_j = (1.0 - rho) * np.eye(m_j, dtype=np.float64) + rho * np.ones((m_j, m_j), dtype=np.float64)
    Sigma_j = np.outer(sd_j, sd_j) * R_j
    return 0.5 * (Sigma_j + Sigma_j.T)


def _normalize_cluster_id(raw_cid: Any, row_index: int) -> Any:
    if raw_cid is None:
        raise ValueError(f"Missing (None) cluster identifier at observation index {row_index}.")
    cid = raw_cid.item() if isinstance(raw_cid, np.generic) else raw_cid
    if isinstance(cid, bool):
        raise ValueError(f"Invalid boolean cluster identifier at observation index {row_index}.")
    if isinstance(cid, (float, np.floating)):
        fval = float(cid)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite (NaN/Inf) cluster identifier at observation index {row_index}.")
        if fval == 0.0:
            return 0
        if fval.is_integer():
            return int(fval)
        return fval
    if isinstance(cid, (int, np.integer)):
        return int(cid)
    if isinstance(cid, str):
        trimmed = cid.strip()
        if trimmed == "" or trimmed.lower() in MISSING_ID_SENTINELS:
            raise ValueError(f"Blank or missing-sentinel cluster identifier {cid!r} at observation index {row_index}.")
        return cid
    s_val = str(cid).strip()
    if s_val == "" or s_val.lower() in MISSING_ID_SENTINELS:
        raise ValueError(f"Blank or missing-sentinel cluster identifier at observation index {row_index}.")
    return cid


def _partition_clusters(
    y: Sequence[float],
    v: Optional[Sequence[float]],
    cluster: Sequence[Any],
    X: Optional[np.ndarray],
    add_intercept: bool,
    coef_names: Optional[Sequence[str]],
    rho: float,
    sigma_list: Optional[Union[Sequence[np.ndarray], Mapping[Any, np.ndarray]]],
    model_upper: str = "CHE",
) -> Tuple[List[ClusterBlock], np.ndarray, List[str]]:
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.size < 2:
        raise ValueError("Effect size vector 'y' must be one-dimensional with length >= 2.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("Effect size vector 'y' contains non-finite values.")
    n_obs = y_arr.size

    if len(cluster) != n_obs:
        raise ValueError(f"Length of 'cluster' ({len(cluster)}) must match length of 'y' ({n_obs}).")

    cluster_ids: List[Any] = []
    cluster_to_indices: Dict[Any, List[int]] = {}
    for idx, raw_cid in enumerate(cluster):
        key = _normalize_cluster_id(raw_cid, idx)
        if key not in cluster_to_indices:
            cluster_ids.append(key)
            cluster_to_indices[key] = []
        cluster_to_indices[key].append(idx)

    n_clusters = len(cluster_ids)
    if n_clusters < 2:
        raise ValueError("At least J >= 2 independent study clusters are required for cluster-robust inference.")

    if X is None:
        X_mat = np.ones((n_obs, 1), dtype=np.float64)
        names = ["intercept"] if coef_names is None else list(coef_names)
    else:
        X_raw = np.asarray(X, dtype=np.float64)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        if X_raw.ndim != 2 or X_raw.shape[0] != n_obs:
            raise ValueError(f"Design matrix 'X' must have shape ({n_obs}, p).")
        if add_intercept:
            X_mat = np.column_stack([np.ones(n_obs, dtype=np.float64), X_raw])
            names = ["intercept"] + [f"x{k + 1}" for k in range(X_raw.shape[1])] if coef_names is None else list(coef_names)
        else:
            X_mat = X_raw.copy()
            names = [f"beta{k + 1}" for k in range(X_mat.shape[1])] if coef_names is None else list(coef_names)

    if not np.all(np.isfinite(X_mat)):
        raise ValueError("Design matrix 'X' contains non-finite values.")
    p = X_mat.shape[1]
    if len(names) != p:
        raise ValueError(f"Length of 'coef_names' ({len(names)}) must equal number of columns in X ({p}).")
    clean_names: List[str] = []
    seen_names: Dict[str, int] = {}
    for idx_nm, raw_nm in enumerate(names):
        if not isinstance(raw_nm, str) or raw_nm.strip() == "":
            raise ValueError(f"Coefficient name at index {idx_nm} must be a non-empty string.")
        if raw_nm in seen_names:
            raise ValueError(
                f"Coefficient names in 'coef_names' must be unique; duplicate parameter name "
                f"{raw_nm!r} at indices {seen_names[raw_nm]} and {idx_nm}."
            )
        seen_names[raw_nm] = idx_nm
        clean_names.append(raw_nm)
    names = clean_names

    if n_obs <= p:
        raise ValueError(f"Number of observations N={n_obs} must exceed number of parameters p={p}.")

    col_max_abs = np.max(np.abs(X_mat), axis=0)
    if np.any(col_max_abs == 0.0):
        raise ValueError("Design matrix 'X' contains an identically zero column.")
    rank_x = _dd_pivoted_col_rank_blocks([X_mat], rel_tol=1e-25)
    if rank_x < p:
        raise ValueError(f"Stacked design matrix 'X' is rank-deficient (rank={rank_x} < p={p}).")

    v_arr: Optional[np.ndarray] = None
    if v is not None:
        v_arr = np.asarray(v, dtype=np.float64)
        if v_arr.ndim != 1 or v_arr.size != n_obs:
            raise ValueError(f"Sampling variance vector 'v' must be 1D with length {n_obs}.")
        if not np.all(np.isfinite(v_arr)) or np.any(v_arr <= 0.0):
            raise ValueError("All sampling variances in 'v' must be finite and strictly positive.")
    elif sigma_list is None:
        raise ValueError("Either sampling variance vector 'v' or custom 'sigma_list' must be provided.")

    blocks: List[ClusterBlock] = []
    for j_idx, cid in enumerate(cluster_ids):
        idx_arr = np.asarray(cluster_to_indices[cid], dtype=np.int64)
        m_j = int(idx_arr.size)
        y_j = y_arr[idx_arr]
        X_j = X_mat[idx_arr, :]

        if sigma_list is not None:
            if isinstance(sigma_list, Mapping):
                if cid not in sigma_list:
                    raise ValueError(f"Cluster '{cid}' missing from 'sigma_list' mapping.")
                S_raw = sigma_list[cid]
            else:
                if len(sigma_list) != n_clusters:
                    raise ValueError(f"Length of 'sigma_list' ({len(sigma_list)}) must equal J={n_clusters}.")
                S_raw = sigma_list[j_idx]
            Sigma_j = _validate_spd_matrix(S_raw, m_j, f"Custom Sigma_j for cluster '{cid}'")
            diag_sig = np.diag(Sigma_j).copy()

            # ISS-10: If both v and sigma_list are provided, enforce scale-aware diagonal agreement!
            if v_arr is not None:
                v_supplied = v_arr[idx_arr]
                scale_v = np.maximum(np.abs(v_supplied), np.abs(diag_sig))
                diff_v = np.abs(v_supplied - diag_sig)
                bad_mask = diff_v > 1e-10 * scale_v
                if np.any(bad_mask):
                    first_local = int(np.flatnonzero(bad_mask)[0])
                    orig_row = int(idx_arr[first_local])
                    raise ValueError(
                        f"Conflicting sampling variances for cluster '{cid}' at observation row {orig_row}: "
                        f"v={v_supplied[first_local]:.6g} vs diag(Sigma_j)={diag_sig[first_local]:.6g}."
                    )

            if model_upper == "HE" and m_j > 1:
                sd_sig = np.sqrt(diag_sig)
                R_sig = (Sigma_j / sd_sig[:, None]) / sd_sig[None, :]
                off_diag = R_sig - np.diag(np.diag(R_sig))
                if float(np.max(np.abs(off_diag))) > 1e-12:
                    raise ValueError(
                        f"Custom Sigma_j for cluster '{cid}' has non-zero off-diagonal covariances, "
                        f"which is incompatible with model='HE' (diagonal conditional sampling errors). "
                        f"Use model='CHE' or model='CE' for correlated sampling covariance blocks."
                    )
            v_j = diag_sig
        else:
            assert v_arr is not None
            v_j = v_arr[idx_arr]
            Sigma_j = build_sampling_cov_block(v_j, rho)

        if sigma_list is not None:
            rho_blk_val: Optional[float] = None
        else:
            rho_blk_val = float(rho)

        blocks.append(
            ClusterBlock(
                cluster_id=cid,
                indices=idx_arr,
                m_j=m_j,
                y_j=y_j,
                v_j=v_j,
                X_j=X_j,
                Sigma_j=Sigma_j,
                rho_sampling=rho_blk_val,
            )
        )

    return blocks, X_mat, names


def _geometric_variance_scale(blocks: Sequence[ClusterBlock]) -> float:
    """Compute order-invariant geometric mean sampling variance for dimensionless scale equivariance."""
    log_vals: List[float] = []
    for blk in blocks:
        for val in blk.v_j:
            log_vals.append(math.log(float(val)))
    log_vals.sort()
    mean_log = math.fsum(log_vals) / float(len(log_vals))
    scale = math.exp(mean_log)
    return scale if (math.isfinite(scale) and scale > 0.0) else 1.0


def _dd_pivoted_col_rank_blocks(
    X_blocks: Sequence[np.ndarray],
    rel_tol: float = 1e-25,
) -> int:
    """Row- and column-permutation-invariant 2-pass 106-bit MGS column rank on exact binary64 blocks (ISS-39, ISS-41, ISS-05)."""
    if not X_blocks:
        return 0
    n_clusters = len(X_blocks)
    n_params = int(X_blocks[0].shape[1])
    n_rows = sum(int(X_j.shape[0]) for X_j in X_blocks)
    if n_rows == 0 or n_params == 0:
        return 0

    Vh_list = [X_j.astype(np.float64, copy=True) for X_j in X_blocks]
    Vl_list = [np.zeros_like(q) for q in Vh_list]

    def _norm_col_dd(h_blocks: Sequence[np.ndarray], l_blocks: Sequence[np.ndarray], a_idx: int) -> Tuple[float, float]:
        mx = 0.0
        for j in range(n_clusters):
            if h_blocks[j].shape[0] > 0:
                v_mx = float(np.max(np.abs(h_blocks[j][:, a_idx])))
                if v_mx > mx:
                    mx = v_mx
        if mx == 0.0:
            for j in range(n_clusters):
                if l_blocks[j].shape[0] > 0:
                    v_mx = float(np.max(np.abs(l_blocks[j][:, a_idx])))
                    if v_mx > mx:
                        mx = v_mx
        if mx == 0.0:
            return 0.0, 0.0
        _, exp2 = math.frexp(mx)
        sh_exp = -exp2
        sq_terms: List[Tuple[float, int, float, float]] = []
        for j in range(n_clusters):
            if h_blocks[j].shape[0] == 0:
                continue
            ch = np.ldexp(h_blocks[j][:, a_idx], sh_exp)
            cl = np.ldexp(l_blocks[j][:, a_idx], sh_exp)
            ph, pl = _dd_mul(ch, cl, ch, cl)
            dh_j, dl_j = 0.0, 0.0
            for r_i in range(ph.shape[0]):
                dh_j, dl_j = _dd_add(dh_j, dl_j, float(ph[r_i]), float(pl[r_i]))
            sq_terms.append((dh_j + dl_j, j, dh_j, dl_j))
        sq_terms.sort(key=lambda t: (t[0], t[1]))
        tot_h, tot_l = 0.0, 0.0
        for _, _, dh_j, dl_j in sq_terms:
            tot_h, tot_l = _dd_add(tot_h, tot_l, dh_j, dl_j)
        rh, rl = _dd_sqrt_scalar(tot_h, tot_l)
        return math.ldexp(rh, -sh_exp), math.ldexp(rl, -sh_exp)

    def _dot_vecs_dd(
        uh_b: Sequence[np.ndarray],
        ul_b: Sequence[np.ndarray],
        vh_b: Sequence[np.ndarray],
        vl_b: Sequence[np.ndarray],
        a_idx: int,
    ) -> Tuple[float, float]:
        c_terms: List[Tuple[float, int, float, float]] = []
        for j in range(n_clusters):
            if uh_b[j].shape[0] == 0:
                continue
            ph, pl = _dd_mul(uh_b[j], ul_b[j], vh_b[j][:, a_idx], vl_b[j][:, a_idx])
            dh_j, dl_j = 0.0, 0.0
            for r_i in range(ph.shape[0]):
                dh_j, dl_j = _dd_add(dh_j, dl_j, float(ph[r_i]), float(pl[r_i]))
            c_terms.append((abs(dh_j + dl_j), j, dh_j, dl_j))
        c_terms.sort(key=lambda t: (t[0], t[1]))
        sh, sl = 0.0, 0.0
        for _, _, dh_j, dl_j in c_terms:
            sh, sl = _dd_add(sh, sl, dh_j, dl_j)
        return sh, sl

    init_norms = np.zeros(n_params, dtype=np.float64)
    col_keys: List[Tuple[float, ...]] = []
    for a in range(n_params):
        mx_a = 0.0
        for q in Vh_list:
            if q.shape[0] > 0:
                vm = float(np.max(np.abs(q[:, a])))
                if vm > mx_a:
                    mx_a = vm
        if mx_a > 0.0:
            _, exp_a = math.frexp(mx_a)
            if exp_a < -400 or exp_a > 400:
                for j in range(n_clusters):
                    if Vh_list[j].shape[0] > 0:
                        Vh_list[j][:, a] = _ldexp_safe_array(Vh_list[j][:, a], -int(exp_a))
        col_keys.append(tuple(sorted(float(val) for q in Vh_list for val in q[:, a])))
        inh, inl = _norm_col_dd(Vh_list, Vl_list, a)
        init_norms[a] = inh + inl
        if init_norms[a] > 0.0:
            inv_h, inv_l = _dd_div(1.0, 0.0, inh, inl)
            for j in range(n_clusters):
                if Vh_list[j].shape[0] > 0:
                    Vh_list[j][:, a], Vl_list[j][:, a] = _dd_mul(Vh_list[j][:, a], Vl_list[j][:, a], inv_h, inv_l)

    used = [False] * n_params
    basis_h: List[List[np.ndarray]] = []
    basis_l: List[List[np.ndarray]] = []
    r_out = 0

    for _ in range(n_params):
        cands: List[Tuple[float, float, float, int]] = []
        max_rel = -1.0
        for a in range(n_params):
            if used[a] or init_norms[a] <= 0.0:
                continue
            nh, nl = _norm_col_dd(Vh_list, Vl_list, a)
            rel = nh + nl
            cands.append((rel, nh, nl, a))
            if rel > max_rel:
                max_rel = rel
        if not cands or max_rel <= rel_tol:
            break
        tie_floor = max_rel - 1e-28 * max(1.0, max_rel)
        best_item = max(
            (item for item in cands if item[0] >= tie_floor),
            key=lambda item: (col_keys[item[3]], item[0]),
        )
        _, best_nh, best_nl, best_a = best_item
        used[best_a] = True
        r_out += 1
        inv_h, inv_l = _dd_div(1.0, 0.0, best_nh, best_nl)
        uh_cur = [np.zeros(0, dtype=np.float64) for _ in range(n_clusters)]
        ul_cur = [np.zeros(0, dtype=np.float64) for _ in range(n_clusters)]
        for j in range(n_clusters):
            if Vh_list[j].shape[0] > 0:
                uh_cur[j], ul_cur[j] = _dd_mul(Vh_list[j][:, best_a], Vl_list[j][:, best_a], inv_h, inv_l)

        for bh_prev, bl_prev in zip(basis_h, basis_l):
            c_terms: List[Tuple[float, int, float, float]] = []
            for j in range(n_clusters):
                if uh_cur[j].shape[0] == 0:
                    continue
                ph, pl = _dd_mul(bh_prev[j], bl_prev[j], uh_cur[j], ul_cur[j])
                dh_j, dl_j = 0.0, 0.0
                for r_i in range(ph.shape[0]):
                    dh_j, dl_j = _dd_add(dh_j, dl_j, float(ph[r_i]), float(pl[r_i]))
                c_terms.append((abs(dh_j + dl_j), j, dh_j, dl_j))
            c_terms.sort(key=lambda t: (t[0], t[1]))
            dh, dl = 0.0, 0.0
            for _, _, dh_j, dl_j in c_terms:
                dh, dl = _dd_add(dh, dl, dh_j, dl_j)
            for j in range(n_clusters):
                if uh_cur[j].shape[0] > 0:
                    uh_cur[j], ul_cur[j] = _dd_sub(uh_cur[j], ul_cur[j], *_dd_mul(bh_prev[j], bl_prev[j], dh, dl))

        u_mat_h = [u[:, None] for u in uh_cur]
        u_mat_l = [u[:, None] for u in ul_cur]
        unh, unl = _norm_col_dd(u_mat_h, u_mat_l, 0)
        if unh + unl > 0.0:
            iuh, iul = _dd_div(1.0, 0.0, unh, unl)
            for j in range(n_clusters):
                if uh_cur[j].shape[0] > 0:
                    uh_cur[j], ul_cur[j] = _dd_mul(uh_cur[j], ul_cur[j], iuh, iul)

        basis_h.append(uh_cur)
        basis_l.append(ul_cur)

        for a in range(n_params):
            if used[a] or init_norms[a] <= 0.0:
                continue
            for _ in range(2):
                dh, dl = _dot_vecs_dd(uh_cur, ul_cur, Vh_list, Vl_list, a)
                for j in range(n_clusters):
                    if Vh_list[j].shape[0] > 0:
                        ph, pl = _dd_mul(uh_cur[j], ul_cur[j], dh, dl)
                        Vh_list[j][:, a], Vl_list[j][:, a] = _dd_sub(Vh_list[j][:, a], Vl_list[j][:, a], ph, pl)

    return r_out


def _dd_qr_reparam(X_blocks: Sequence[np.ndarray]) -> Dict[str, Any]:
    """Row- and column-permutation-invariant pivoted 2-pass 106-bit MGS QR of stacked X (ISS-39, ISS-41)."""
    n_clusters = len(X_blocks)
    n_params = int(X_blocks[0].shape[1])
    Wh_list = [X_j.astype(np.float64, copy=True) for X_j in X_blocks]
    Wl_list = [np.zeros_like(q) for q in Wh_list]

    def _dot_basis_col_dd(
        bh_blocks: Sequence[np.ndarray],
        bl_blocks: Sequence[np.ndarray],
        a_idx: int,
    ) -> Tuple[float, float]:
        c_terms: List[Tuple[float, int, float, float]] = []
        for j in range(n_clusters):
            if Wh_list[j].shape[0] == 0:
                continue
            ph, pl = _dd_mul(bh_blocks[j], bl_blocks[j], Wh_list[j][:, a_idx], Wl_list[j][:, a_idx])
            dh_j, dl_j = 0.0, 0.0
            for r_i in range(ph.shape[0]):
                dh_j, dl_j = _dd_add(dh_j, dl_j, float(ph[r_i]), float(pl[r_i]))
            c_terms.append((abs(dh_j + dl_j), j, dh_j, dl_j))
        c_terms.sort(key=lambda t: (t[0], t[1]))
        sh, sl = 0.0, 0.0
        for _, _, dh_j, dl_j in c_terms:
            sh, sl = _dd_add(sh, sl, dh_j, dl_j)
        return sh, sl

    def _norm_work_col_dd(a_idx: int) -> Tuple[float, float]:
        mx = 0.0
        for j in range(n_clusters):
            if Wh_list[j].shape[0] > 0:
                v_mx = float(np.max(np.abs(Wh_list[j][:, a_idx])))
                if v_mx > mx:
                    mx = v_mx
        if mx == 0.0:
            for j in range(n_clusters):
                if Wl_list[j].shape[0] > 0:
                    v_mx = float(np.max(np.abs(Wl_list[j][:, a_idx])))
                    if v_mx > mx:
                        mx = v_mx
        if mx == 0.0:
            return 0.0, 0.0
        _, exp2 = math.frexp(mx)
        sh_exp = -exp2
        sq_terms: List[Tuple[float, int, float, float]] = []
        for j in range(n_clusters):
            ch = np.ldexp(Wh_list[j][:, a_idx], sh_exp)
            cl = np.ldexp(Wl_list[j][:, a_idx], sh_exp)
            ph, pl = _dd_mul(ch, cl, ch, cl)
            dh_j, dl_j = 0.0, 0.0
            for r_i in range(ph.shape[0]):
                dh_j, dl_j = _dd_add(dh_j, dl_j, float(ph[r_i]), float(pl[r_i]))
            sq_terms.append((dh_j + dl_j, j, dh_j, dl_j))
        sq_terms.sort(key=lambda t: (t[0], t[1]))
        tot_h, tot_l = 0.0, 0.0
        for _, _, dh_j, dl_j in sq_terms:
            tot_h, tot_l = _dd_add(tot_h, tot_l, dh_j, dl_j)
        rh, rl = _dd_sqrt_scalar(tot_h, tot_l)
        return math.ldexp(rh, -sh_exp), math.ldexp(rl, -sh_exp)

    col_scale_exp = np.zeros(n_params, dtype=np.int64)
    init_norms = np.zeros(n_params, dtype=np.float64)
    col_keys: List[Tuple[float, ...]] = []
    for a in range(n_params):
        mx_a = 0.0
        for q in Wh_list:
            if q.shape[0] > 0:
                vm = float(np.max(np.abs(q[:, a])))
                if vm > mx_a:
                    mx_a = vm
        if mx_a <= 0.0:
            raise ValueError("Stacked design matrix 'X' contains an identically zero column.")
        _, exp_a = math.frexp(mx_a)
        sc_e = 0 if (-400 <= exp_a <= 400) else int(exp_a)
        col_scale_exp[a] = sc_e
        if sc_e != 0:
            for j in range(n_clusters):
                if Wh_list[j].shape[0] > 0:
                    Wh_list[j][:, a] = _ldexp_safe_array(Wh_list[j][:, a], -sc_e)
        nh0, nl0 = _norm_work_col_dd(a)
        init_norms[a] = nh0 + nl0
        if init_norms[a] <= 0.0:
            raise ValueError("Stacked design matrix 'X' contains an identically zero column.")
        col_keys.append(tuple(sorted(float(val) for q in Wh_list for val in q[:, a])))

    used = [False] * n_params
    perm: List[int] = []
    R_col_hi = np.zeros((n_params, n_params), dtype=np.float64)
    R_col_lo = np.zeros((n_params, n_params), dtype=np.float64)
    R_tri_hi = np.zeros((n_params, n_params), dtype=np.float64)
    R_tri_lo = np.zeros((n_params, n_params), dtype=np.float64)
    Qh_list = [np.zeros((X_j.shape[0], n_params), dtype=np.float64) for X_j in X_blocks]
    Ql_list = [np.zeros((X_j.shape[0], n_params), dtype=np.float64) for X_j in X_blocks]

    for step in range(n_params):
        cands: List[Tuple[float, float, float, int]] = []
        max_rel = -1.0
        for a in range(n_params):
            if used[a]:
                continue
            nh, nl = _norm_work_col_dd(a)
            rel = (nh + nl) / init_norms[a]
            cands.append((rel, nh, nl, a))
            if rel > max_rel:
                max_rel = rel
        if not cands or max_rel <= 1e-25:
            raise ValueError(f"Stacked design matrix 'X' is rank-deficient (rank={step} < p={n_params}).")
        tie_floor = max_rel - 1e-28 * max(1.0, max_rel)
        _, piv_nh, piv_nl, piv = max(
            (item for item in cands if item[0] >= tie_floor),
            key=lambda item: (col_keys[item[3]], item[0]),
        )
        used[piv] = True
        perm.append(piv)
        for b in range(step):
            R_tri_hi[b, step] = R_col_hi[b, piv]
            R_tri_lo[b, step] = R_col_lo[b, piv]
        R_tri_hi[step, step], R_tri_lo[step, step] = piv_nh, piv_nl

        inv_nh, inv_nl = _dd_div(1.0, 0.0, piv_nh, piv_nl)
        q_step_h: List[np.ndarray] = []
        q_step_l: List[np.ndarray] = []
        for j in range(n_clusters):
            qh_j, ql_j = _dd_mul(Wh_list[j][:, piv], Wl_list[j][:, piv], inv_nh, inv_nl)
            Qh_list[j][:, step] = qh_j
            Ql_list[j][:, step] = ql_j
            q_step_h.append(qh_j)
            q_step_l.append(ql_j)

        for a in range(n_params):
            if used[a]:
                continue
            for _ in range(2):
                dh, dl = _dot_basis_col_dd(q_step_h, q_step_l, a)
                R_col_hi[step, a], R_col_lo[step, a] = _dd_add(
                    float(R_col_hi[step, a]), float(R_col_lo[step, a]), dh, dl
                )
                for j in range(n_clusters):
                    ph, pl = _dd_mul(q_step_h[j], q_step_l[j], dh, dl)
                    Wh_list[j][:, a], Wl_list[j][:, a] = _dd_sub(Wh_list[j][:, a], Wl_list[j][:, a], ph, pl)

    R_tri_inv_hi = np.zeros((n_params, n_params), dtype=np.float64)
    R_tri_inv_lo = np.zeros((n_params, n_params), dtype=np.float64)
    for col in range(n_params):
        R_tri_inv_hi[col, col], R_tri_inv_lo[col, col] = _dd_div(
            1.0, 0.0, float(R_tri_hi[col, col]), float(R_tri_lo[col, col])
        )
        for row in range(col - 1, -1, -1):
            sh, sl = 0.0, 0.0
            for k in range(row + 1, col + 1):
                ph, pl = _dd_mul(
                    float(R_tri_hi[row, k]),
                    float(R_tri_lo[row, k]),
                    float(R_tri_inv_hi[k, col]),
                    float(R_tri_inv_lo[k, col]),
                )
                sh, sl = _dd_add(sh, sl, ph, pl)
            R_tri_inv_hi[row, col], R_tri_inv_lo[row, col] = _dd_div(
                -sh, -sl, float(R_tri_hi[row, row]), float(R_tri_lo[row, row])
            )

    R_hi = np.zeros((n_params, n_params), dtype=np.float64)
    R_lo = np.zeros((n_params, n_params), dtype=np.float64)
    R_inv_hi = np.zeros((n_params, n_params), dtype=np.float64)
    R_inv_lo = np.zeros((n_params, n_params), dtype=np.float64)
    for step, orig_col in enumerate(perm):
        R_hi[:, orig_col] = R_tri_hi[:, step]
        R_lo[:, orig_col] = R_tri_lo[:, step]
        R_inv_hi[orig_col, :] = R_tri_inv_hi[step, :]
        R_inv_lo[orig_col, :] = R_tri_inv_lo[step, :]

    log_terms = sorted(
        (math.log(abs(float(R_tri_hi[a, a] + R_tri_lo[a, a]))) for a in range(n_params)),
        key=abs,
    )
    log_abs_det_R = math.fsum(log_terms) + float(np.sum(col_scale_exp)) * math.log(2.0)
    Q_blocks_dd = list(zip(Qh_list, Ql_list))
    Q_f64_blocks = [qh + ql for qh, ql in Q_blocks_dd]
    return {
        "Q_blocks_dd": Q_blocks_dd,
        "Q_f64_blocks": Q_f64_blocks,
        "R_dd": (R_hi, R_lo),
        "R_inv_dd": (R_inv_hi, R_inv_lo),
        "col_scale_exp": col_scale_exp,
        "log_abs_det_R": log_abs_det_R,
        "perm": perm,
    }


def _dd_project_y_orth(
    Q_blocks_dd: Sequence[Tuple[np.ndarray, np.ndarray]],
    y_blocks: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Three-step 106-bit Dekker double-double orthogonal projection y = Q_X gamma_OLS + y_perp (ISS-40)."""
    n_clusters = len(Q_blocks_dd)
    n_params = int(Q_blocks_dd[0][0].shape[1])
    gam_h = np.zeros(n_params, dtype=np.float64)
    gam_l = np.zeros(n_params, dtype=np.float64)
    yp_dd: List[Tuple[np.ndarray, np.ndarray]] = [(y_j.copy(), np.zeros_like(y_j)) for y_j in y_blocks]

    q_norms = _common_scaled_sq_norms([Qh for Qh, _ in Q_blocks_dd])
    order_q = sorted(range(n_clusters), key=lambda k: (q_norms[k], k))

    for _ in range(3):
        dg_h = np.zeros((n_params, 1), dtype=np.float64)
        dg_l = np.zeros((n_params, 1), dtype=np.float64)
        for k in order_q:
            Qh_k, Ql_k = Q_blocks_dd[k]
            yh_k, yl_k = yp_dd[k]
            qyk = _dd_matmul(Qh_k.T, Ql_k.T, yh_k[:, None], yl_k[:, None])
            dg_h, dg_l = _dd_add(dg_h, dg_l, qyk[0], qyk[1])
        gam_h, gam_l = _dd_add(gam_h, gam_l, dg_h[:, 0], dg_l[:, 0])
        new_yp: List[Tuple[np.ndarray, np.ndarray]] = []
        for j in range(n_clusters):
            Qh_j, Ql_j = Q_blocks_dd[j]
            y_j = y_blocks[j]
            qgh, qgl = _dd_matmul(Qh_j, Ql_j, gam_h[:, None], gam_l[:, None])
            rh, rl = _dd_sub(y_j, np.zeros_like(y_j), qgh[:, 0], qgl[:, 0])
            new_yp.append((rh, rl))
        yp_dd = new_yp

    y_perp_blocks = [rh + rl for rh, rl in yp_dd]
    return {
        "gamma_ols_dd": (gam_h, gam_l),
        "y_perp_dd_blocks": yp_dd,
        "y_perp_blocks": y_perp_blocks,
    }


def _prepare_reparam_blocks(blocks: Sequence[ClusterBlock]) -> Tuple[List[ClusterBlock], float, Dict[str, Any]]:
    """Prepare orthonormal-design, location-free blocks for invariant REML, CE, and HE estimation (ISS-40, ISS-41, ISS-49)."""
    qr = _dd_qr_reparam([b.X_j for b in blocks])
    yp = _dd_project_y_orth(qr["Q_blocks_dd"], [b.y_j for b in blocks])
    q_blocks: List[ClusterBlock] = []
    for b, yp_j, Q_j, Q_dd_j, yp_dd_j in zip(
        blocks, yp["y_perp_blocks"], qr["Q_f64_blocks"], qr["Q_blocks_dd"], yp["y_perp_dd_blocks"]
    ):
        m_j = b.m_j
        Qjh, Qjl = Q_dd_j
        yjh, yjl = yp_dd_j
        n_p = Qjh.shape[1]
        sx_h = np.zeros(n_p, dtype=np.float64)
        sx_l = np.zeros(n_p, dtype=np.float64)
        sy_h, sy_l = 0.0, 0.0
        for r_i in range(m_j):
            sx_h, sx_l = _dd_add(sx_h, sx_l, Qjh[r_i, :], Qjl[r_i, :])
            sy_h, sy_l = _dd_add(sy_h, sy_l, float(yjh[r_i]), float(yjl[r_i]))
        mux_h, mux_l = _dd_div(sx_h, sx_l, float(m_j), 0.0)
        muy_h, muy_l = _dd_div(sy_h, sy_l, float(m_j), 0.0)
        ones_c = np.ones((m_j, 1), dtype=np.float64)
        dx_h, dx_l = _dd_sub(Qjh, Qjl, ones_c @ mux_h[None, :], ones_c @ mux_l[None, :])
        dy_h, dy_l = _dd_sub(
            yjh,
            yjl,
            np.full(m_j, float(muy_h), dtype=np.float64),
            np.full(m_j, float(muy_l), dtype=np.float64),
        )
        q_blocks.append(
            ClusterBlock(
                cluster_id=b.cluster_id,
                indices=b.indices,
                m_j=m_j,
                y_j=yp_j,
                v_j=b.v_j,
                X_j=Q_j,
                Sigma_j=b.Sigma_j,
                X_dd_j=Q_dd_j,
                y_dd_j=yp_dd_j,
                mu_X_j=mux_h + mux_l,
                Delta_X_j=dx_h + dx_l,
                mu_y_j=float(muy_h + muy_l),
                delta_y_j=dy_h + dy_l,
                rho_sampling=b.rho_sampling,
            )
        )
    return q_blocks, float(qr["log_abs_det_R"]), {**qr, **yp}


def _reml_objective_and_derivs(
    tau2: float,
    omega2: float,
    blocks: Sequence[ClusterBlock],
    n_obs: int,
    n_params: int,
    identifiable_omega: bool = True,
    need_derivs: bool = False,
    _is_qr_prepared: bool = False,
    _log_abs_det_r: float = 0.0,
) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluate exact CHE-REML log-likelihood, score, Fisher info, and observed info via Woodbury & whitened SVD (ISS-49, ISS-59)."""
    del identifiable_omega
    if not _is_qr_prepared:
        work_blocks, log_det_r, _ = _prepare_reparam_blocks(blocks)
    else:
        work_blocks = list(blocks)
        log_det_r = float(_log_abs_det_r)

    t2 = max(0.0, float(tau2))
    w2 = max(0.0, float(omega2))

    logdet_v = 0.0
    fw_rows: List[np.ndarray] = []
    fy_vals: List[np.ndarray] = []

    block_cache: List[
        Tuple[
            Optional[np.ndarray],
            Optional[Tuple[np.ndarray, np.ndarray, float, float, float]],
            float,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
        ]
    ] = []

    for blk in work_blocks:
        m_j = blk.m_j
        rho_s = blk.rho_sampling
        if rho_s is not None and m_j > 1 and rho_s > 0.0:
            omr = 1.0 - rho_s
            d_vec = omr * blk.v_j + w2
            scale_0 = float(np.min(d_vec))
            d_rel = d_vec / scale_0
            inv_d_rel = 1.0 / d_rel
            inv_rt_d_rel = np.sqrt(inv_d_rel)
            s_vec = np.sqrt(blk.v_j)
            sd_rel = s_vec * inv_d_rel
            q_rel = blk.v_j * inv_d_rel
            g_rel = float(np.sum(q_rel))
            rg_j = (rho_s / scale_0) * g_rel
            logdet_sig0 = float(np.sum(np.log(d_vec))) + (math.log1p(rg_j) if rg_j < 1e8 else math.log(1.0 + rg_j))

            theta_1 = float(np.sum(sd_rel)) / g_rel
            one_perp_s = 1.0 - s_vec * theta_1
            w0_perp = inv_rt_d_rel * one_perp_s
            w0_par = theta_1 * math.sqrt(g_rel / (1.0 + rg_j))
            s_scaled = float(w0_perp @ w0_perp) + (w0_par * w0_par)
            a_scaled = (inv_d_rel * one_perp_s) + (theta_1 / (1.0 + rg_j)) * sd_rel
            pi_f = a_scaled / s_scaled
            L_W0_j = None
            cs_info: Optional[Tuple[np.ndarray, np.ndarray, float, float, float]] = (
                s_vec,
                inv_rt_d_rel / math.sqrt(scale_0),
                g_rel,
                rg_j,
                scale_0,
            )
        else:
            Sig0_j = blk.Sigma_j.copy()
            if w2 > 0.0:
                Sig0_j[np.diag_indices(m_j)] += w2
            Sig0_j = 0.5 * (Sig0_j + Sig0_j.T)
            diag_0 = np.diag(Sig0_j)
            scale_0 = float(np.min(diag_0))
            sd_0 = np.sqrt(diag_0)
            inv_sd_0 = 1.0 / sd_0
            R_0 = (Sig0_j * inv_sd_0[:, None]) * inv_sd_0[None, :]
            R_0 = 0.5 * (R_0 + R_0.T)
            chol_0 = np.linalg.cholesky(R_0)
            logdet_sig0 = 2.0 * float(np.sum(np.log(sd_0))) + 2.0 * float(np.sum(np.log(np.diag(chol_0))))

            eye_m = np.eye(m_j, dtype=np.float64)
            z_0 = np.linalg.solve(chol_0, eye_m)
            rel_inv_sd_0 = math.sqrt(scale_0) * inv_sd_0
            L_W0_scaled = rel_inv_sd_0[:, None] * z_0.T
            w_0 = z_0 @ rel_inv_sd_0
            s_scaled = float(w_0 @ w_0)
            a_scaled = L_W0_scaled @ w_0
            pi_f = a_scaled / s_scaled
            L_W0_j = inv_sd_0[:, None] * z_0.T
            cs_info = None

        ts_j = (t2 / scale_0) * s_scaled
        logdet_v += logdet_sig0 + (math.log1p(ts_j) if ts_j < 1e8 else math.log(1.0 + ts_j))
        alpha_j = s_scaled / (scale_0 + t2 * s_scaled)

        if blk.mu_X_j is not None and blk.Delta_X_j is not None:
            mu_x = blk.mu_X_j
            delta_x = blk.Delta_X_j
        else:
            mu_x = np.mean(blk.X_j, axis=0)
            delta_x = blk.X_j - mu_x[None, :]
        if blk.mu_y_j is not None and blk.delta_y_j is not None:
            mu_y = blk.mu_y_j
            delta_y = blk.delta_y_j
        else:
            mu_y = float(np.mean(blk.y_j))
            delta_y = blk.y_j - mu_y

        dx_bar = pi_f @ delta_x
        x_bar_j = mu_x + dx_bar
        X_perp_j = delta_x - dx_bar[None, :]

        dy_bar = float(pi_f @ delta_y)
        y_bar_j = mu_y + dy_bar
        y_perp_j = delta_y - dy_bar

        rt_alpha = math.sqrt(alpha_j)
        fw_rows.append(rt_alpha * x_bar_j[None, :])
        fy_vals.append(np.array([rt_alpha * y_bar_j], dtype=np.float64))
        if m_j > 1:
            if cs_info is not None:
                s_v, inv_rt_d, g_r, rg_r, sc_0 = cs_info
                sd_unscaled = s_v * (inv_rt_d * inv_rt_d) * sc_0
                th_X = (sd_unscaled @ X_perp_j) / g_r
                Xp_ps = X_perp_j - np.outer(s_v, th_X)
                th_y = float(sd_unscaled @ y_perp_j) / g_r
                yp_ps = y_perp_j - s_v * th_y
                par_scale = math.sqrt(g_r / (sc_0 * (1.0 + rg_r)))
                fw_rows.append(inv_rt_d[:, None] * Xp_ps)
                fy_vals.append(inv_rt_d * yp_ps)
                fw_rows.append(par_scale * th_X[None, :])
                fy_vals.append(np.array([par_scale * th_y], dtype=np.float64))
            else:
                assert L_W0_j is not None
                fw_rows.append(L_W0_j.T @ X_perp_j)
                fy_vals.append(L_W0_j.T @ y_perp_j)
        block_cache.append((L_W0_j, cs_info, alpha_j, pi_f, X_perp_j, x_bar_j, y_perp_j, y_bar_j))

    F_W = np.vstack(fw_rows)
    f_y = np.concatenate(fy_vals)
    J_f, s_f, U_f = _jacobi_col_orth_with_u_f64(F_W)
    logdet_xtwx = 2.0 * float(np.sum(np.log(s_f))) + 2.0 * log_det_r

    gamma_f = U_f.T @ f_y
    f_res = f_y - (U_f @ gamma_f)
    d_gam = U_f.T @ f_res
    gamma_f = gamma_f + d_gam
    f_res = f_res - (U_f @ d_gam)
    quad = float(f_res @ f_res)

    loglik = -0.5 * ((n_obs - n_params) * math.log(2.0 * math.pi) + logdet_v + logdet_xtwx + quad)
    if not need_derivs:
        return loglik, None, None, None

    inv_sf = 1.0 / s_f
    M_half = J_f * inv_sf[None, :]
    beta = M_half @ gamma_f

    sum_w_dot = 0.0
    sum_w_dot_sq = 0.0
    sum_tr_W = 0.0
    sum_norm_W_sq = 0.0
    sum_norm_w1_sq = 0.0

    MK1_sym = np.zeros((n_params, n_params), dtype=np.float64)
    MK2_sym = np.zeros((n_params, n_params), dtype=np.float64)
    MK11_sym = np.zeros((n_params, n_params), dtype=np.float64)
    MK22_sym = np.zeros((n_params, n_params), dtype=np.float64)
    tr_MK12 = 0.0

    uG1u = 0.0
    uG2u = 0.0
    gWg = np.zeros((2, 2), dtype=np.float64)
    q_vecs = np.zeros((2, n_params), dtype=np.float64)

    for L_W0_j, cs_info, alpha_j, pi_f, X_perp_j, x_bar_j, y_perp_j, y_bar_j in block_cache:
        m_j = pi_f.shape[0]
        r_perp_j = y_perp_j - (X_perp_j @ beta)
        r_bar_j = y_bar_j - float(x_bar_j @ beta)

        P_pi_j = np.eye(m_j, dtype=np.float64) - np.ones((m_j, 1), dtype=np.float64) @ pi_f[None, :]
        if cs_info is not None:
            s_v, inv_rt_d, g_r, rg_r, sc_0 = cs_info
            u_s = (s_v * inv_rt_d) * math.sqrt(sc_0 / g_r)
            P_us = np.eye(m_j, dtype=np.float64) - np.outer(u_s, u_s)
            L_cs = np.column_stack([inv_rt_d[:, None] * P_us, (1.0 / math.sqrt(1.0 + rg_r)) * (inv_rt_d * u_s)])
            L_perp_j = P_pi_j.T @ L_cs
            W0_Xperp_j = L_cs @ (L_cs.T @ X_perp_j)
            W0_rperp_j = L_cs @ (L_cs.T @ r_perp_j)
        else:
            assert L_W0_j is not None
            L_perp_j = P_pi_j.T @ L_W0_j
            W0_Xperp_j = L_W0_j @ (L_W0_j.T @ X_perp_j)
            W0_rperp_j = L_W0_j @ (L_W0_j.T @ r_perp_j)

        W_perp_j = L_perp_j @ L_perp_j.T
        W_perp_j = 0.5 * (W_perp_j + W_perp_j.T)
        W_j = W_perp_j + alpha_j * np.outer(pi_f, pi_f)
        W_j = 0.5 * (W_j + W_j.T)

        w1_j = alpha_j * pi_f
        w_dot = alpha_j
        sum_w_dot += w_dot
        sum_w_dot_sq += w_dot * w_dot
        sum_tr_W += float(np.trace(W_j))
        sum_norm_W_sq += float(np.sum(W_j * W_j))
        sum_norm_w1_sq += float(w1_j @ w1_j)

        z1_j = alpha_j * x_bar_j
        mz1_j = M_half.T @ z1_j
        oo_mz1 = np.outer(mz1_j, mz1_j)
        MK1_sym += oo_mz1
        MK11_sym += w_dot * oo_mz1

        WX_j = (P_pi_j.T @ W0_Xperp_j) + np.outer(w1_j, x_bar_j)
        WXM_j = WX_j @ M_half
        MK2_sym += WXM_j.T @ WXM_j
        MK22_sym += WXM_j.T @ (W_j @ WXM_j)
        z_w2_1 = WX_j.T @ w1_j
        tr_MK12 += float(mz1_j @ (M_half.T @ z_w2_1))

        s_u = alpha_j * r_bar_j
        u_j = (P_pi_j.T @ W0_rperp_j) + s_u * pi_f
        uG1u += s_u * s_u
        uG2u += float(u_j @ u_j)

        Wg2 = W_j @ u_j
        gWg[0, 0] += s_u * s_u * w_dot
        gWg[0, 1] += s_u * float(w1_j @ u_j)
        gWg[1, 0] = gWg[0, 1]
        gWg[1, 1] += float(u_j @ Wg2)

        q_vecs[0, :] += s_u * z1_j
        q_vecs[1, :] += WX_j.T @ u_j

    tr_PG1 = sum_w_dot - float(np.trace(MK1_sym))
    tr_PG2 = sum_tr_W - float(np.trace(MK2_sym))

    score = np.array(
        [
            0.5 * (uG1u - tr_PG1),
            0.5 * (uG2u - tr_PG2),
        ],
        dtype=np.float64,
    )

    I_11 = 0.5 * (sum_w_dot_sq - 2.0 * float(np.trace(MK11_sym)) + float(np.sum(MK1_sym * MK1_sym)))
    I_12 = 0.5 * (sum_norm_w1_sq - 2.0 * tr_MK12 + float(np.sum(MK1_sym * MK2_sym)))
    I_22 = 0.5 * (sum_norm_W_sq - 2.0 * float(np.trace(MK22_sym)) + float(np.sum(MK2_sym * MK2_sym)))

    fisher = np.array([[I_11, I_12], [I_12, I_22]], dtype=np.float64)
    qMh = q_vecs @ M_half
    qMq = qMh @ qMh.T
    obs_info = gWg - qMq - fisher
    obs_info = 0.5 * (obs_info + obs_info.T)

    return loglik, score, fisher, obs_info


def _raw_projected_kkt_gradient(theta: np.ndarray, score: np.ndarray, active_dims: Sequence[int]) -> float:
    if not active_dims:
        return 0.0
    vals: List[float] = []
    for idx in active_dims:
        if theta[idx] > 0.0:
            vals.append(abs(float(score[idx])))
        else:
            vals.append(max(0.0, float(score[idx])))
    return max(vals) if vals else 0.0


def _projected_kkt_gradient(
    theta: np.ndarray,
    score: np.ndarray,
    active_dims: Sequence[int],
    fisher: Optional[np.ndarray] = None,
) -> float:
    """Scale- and outlier-invariant Fisher-normalized projected KKT stationarity measure (ISS-44)."""
    if not active_dims:
        return 0.0
    vals: List[float] = []
    for idx in active_dims:
        g_proj = abs(float(score[idx])) if theta[idx] > 0.0 else max(0.0, float(score[idx]))
        if fisher is not None:
            denom = max(math.sqrt(max(0.0, float(fisher[idx, idx]))), 1e-300)
            vals.append(g_proj / denom)
        else:
            vals.append(g_proj)
    return max(vals) if vals else 0.0


def _variance_component_identifiability(
    Q_blocks_dd: Sequence[Tuple[np.ndarray, np.ndarray]],
    model_upper: str,
    tau2_fixed: Optional[float],
    omega2_fixed: Optional[float],
) -> Dict[str, Any]:
    """Detect exact 106-bit identifiability of (tau^2, omega^2, tau^2 + omega^2) on col(X)^perp (ISS-45)."""
    n_clusters = len(Q_blocks_dd)
    n_params = int(Q_blocks_dd[0][0].shape[1])
    m_list = [int(Qh.shape[0]) for Qh, _ in Q_blocks_dd]
    n_obs = int(sum(m_list))
    d_perp = n_obs - n_params

    Q_all_h = np.vstack([Qh for Qh, _ in Q_blocks_dd])
    Q_all_l = np.vstack([Ql for _, Ql in Q_blocks_dd])
    E_cl_h = np.zeros((n_obs, n_clusters), dtype=np.float64)
    row_ptr = 0
    for j, m_j in enumerate(m_list):
        E_cl_h[row_ptr : row_ptr + m_j, j] = 1.0
        row_ptr += m_j

    Uh = E_cl_h.copy()
    Ul = np.zeros_like(Uh)
    for _ in range(2):
        S_h, S_l = _dd_matmul(Q_all_h.T, Q_all_l.T, Uh, Ul)
        QS_h, QS_l = _dd_matmul(Q_all_h, Q_all_l, S_h, S_l)
        Uh, Ul = _dd_sub(Uh, Ul, QS_h, QS_l)

    col_sq_terms: List[Tuple[float, int, float, float]] = []
    for j in range(n_clusters):
        nh_j, nl_j = _dd_vec_norm_scaled(Uh[:, j], Ul[:, j])
        sq_h, sq_l = _dd_mul(nh_j, nl_j, nh_j, nl_j)
        col_sq_terms.append((float(sq_h + sq_l), j, sq_h, sq_l))
    col_sq_terms.sort(key=lambda item: (item[0], item[1]))
    t1_h, t1_l = 0.0, 0.0
    for _, _, sq_h, sq_l in col_sq_terms:
        t1_h, t1_l = _dd_add(t1_h, t1_l, sq_h, sq_l)
    T_1 = max(0.0, float(t1_h + t1_l))
    norm_u = math.sqrt(T_1)

    d1_zero = bool(norm_u <= 1e-22 * math.sqrt(float(max(1, n_obs))))
    c_h, c_l = _dd_div(t1_h, t1_l, float(d_perp), 0.0) if d_perp > 0 else (0.0, 0.0)
    c_ratio = max(0.0, float(c_h + c_l))

    if d1_zero or d_perp <= 0 or d_perp > n_clusters or c_ratio <= 0.0:
        d1_collinear_d2 = False
    else:
        Gu_h, Gu_l = _dd_matmul(Uh.T, Ul.T, Uh, Ul)
        UG_h, UG_l = _dd_matmul(Uh, Ul, Gu_h, Gu_l)
        cU_h, cU_l = _dd_mul(Uh, Ul, c_h, c_l)
        Ru_h, Ru_l = _dd_sub(UG_h, UG_l, cU_h, cU_l)
        ru_sq_terms: List[float] = []
        for j in range(n_clusters):
            rnh, rnl = _dd_vec_norm_scaled(Ru_h[:, j], Ru_l[:, j])
            rn = float(rnh + rnl)
            ru_sq_terms.append(rn * rn)
        ru_sq_terms.sort()
        norm_ru = math.sqrt(max(0.0, math.fsum(ru_sq_terms)))
        d1_collinear_d2 = bool(norm_ru <= (1e-20 * float(max(1, d_perp))) * (c_ratio * norm_u))

    if model_upper == "CE":
        omega2_id = False
        if d1_zero:
            tau2_id = False
            total_het_id = bool(tau2_fixed is not None)
        else:
            tau2_id = True
            total_het_id = True
    else:
        if d1_zero:
            tau2_id = False
            omega2_id = True
            total_het_id = bool(tau2_fixed is not None)
        elif d1_collinear_d2:
            if tau2_fixed is not None and omega2_fixed is not None:
                tau2_id = False
                omega2_id = False
                total_het_id = True
            elif tau2_fixed is not None:
                tau2_id = False
                omega2_id = True
                total_het_id = True
            elif omega2_fixed is not None:
                tau2_id = True
                omega2_id = False
                total_het_id = True
            else:
                tau2_id = False
                omega2_id = False
                dc_h, dc_l = _dd_sub(c_h, c_l, 1.0, 0.0)
                total_het_id = bool(abs(float(dc_h + dc_l)) <= 1e-24 * float(max(1, d_perp)))
        else:
            tau2_id = True
            omega2_id = True
            total_het_id = True

    return {
        "tau2_identifiable": tau2_id,
        "omega2_identifiable": omega2_id,
        "total_heterogeneity_identifiable": total_het_id,
        "d1_zero": d1_zero,
        "d1_collinear_d2": d1_collinear_d2,
        "c_ratio": c_ratio,
    }


def estimate_che_reml(
    blocks: Sequence[ClusterBlock],
    X_full: Optional[np.ndarray] = None,
    max_iter: int = 150,
    tol: float = 1e-13,
    grad_tol: float = 1e-10,
    tau2_fixed: Optional[float] = None,
    omega2_fixed: Optional[float] = None,
    _out_raw_score: Optional[List[float]] = None,
) -> Tuple[float, float, float, bool, int, float]:
    """Global multi-scale & boundary-face active-set Fisher/Newton CHE-REML solver (ISS-03, ISS-44, ISS-45)."""
    del X_full
    X_grouped = np.vstack([blk.X_j for blk in blocks])
    n_obs, n_params = X_grouped.shape

    t_fix = _validate_fixed_variance(tau2_fixed, "tau2_fixed")
    w_fix = _validate_fixed_variance(omega2_fixed, "omega2_fixed")
    q_blocks_raw, log_det_r, prep_aux = _prepare_reparam_blocks(blocks)
    id_info = _variance_component_identifiability(prep_aux["Q_blocks_dd"], "CHE", t_fix, w_fix)

    # ISS-45 & ISS-03: Restrict active_dims strictly to identifiable free directions on col(X)^perp
    t_eff_fix = t_fix
    w_eff_fix = w_fix
    if id_info["d1_zero"]:
        if t_eff_fix is None:
            t_eff_fix = 0.0
        active_dims = [] if w_eff_fix is not None else [1]
    elif id_info["d1_collinear_d2"]:
        if t_eff_fix is None and w_eff_fix is None:
            w_eff_fix = 0.0
            active_dims = [0]
        elif t_eff_fix is None:
            active_dims = [0]
        elif w_eff_fix is None:
            active_dims = [1]
        else:
            active_dims = []
    else:
        active_dims = []
        if t_eff_fix is None:
            active_dims.append(0)
        if w_eff_fix is None:
            active_dims.append(1)

    if not active_dims:
        t_val = 0.0 if t_eff_fix is None else t_eff_fix
        w_val = 0.0 if w_eff_fix is None else w_eff_fix
        ll_only, _, _, _ = _reml_objective_and_derivs(
            t_val,
            w_val,
            q_blocks_raw,
            n_obs,
            n_params,
            need_derivs=False,
            _is_qr_prepared=True,
            _log_abs_det_r=log_det_r,
        )
        if _out_raw_score is not None:
            _out_raw_score.append(0.0)
        return float(t_val), float(w_val), float(ll_only), True, 0, 0.0

    # Dimensionless variance-scale normalization so optimization is equivariant across arbitrary outcome units
    v_scale = _geometric_variance_scale(q_blocks_raw)
    sd_h, sd_l = _dd_sqrt_scalar(v_scale, 0.0)
    sd_scale = float(sd_h + sd_l)
    scaled_blocks = [
        ClusterBlock(
            cluster_id=b.cluster_id,
            indices=b.indices,
            m_j=b.m_j,
            y_j=b.y_j / sd_scale,
            v_j=b.v_j / v_scale,
            X_j=b.X_j,
            Sigma_j=b.Sigma_j / v_scale,
            X_dd_j=b.X_dd_j,
            y_dd_j=_dd_div(b.y_dd_j[0], b.y_dd_j[1], sd_h, sd_l) if b.y_dd_j is not None else None,
            mu_X_j=b.mu_X_j,
            Delta_X_j=b.Delta_X_j,
            mu_y_j=(b.mu_y_j / sd_scale) if b.mu_y_j is not None else None,
            delta_y_j=(b.delta_y_j / sd_scale) if b.delta_y_j is not None else None,
            rho_sampling=b.rho_sampling,
        )
        for b in q_blocks_raw
    ]
    t_fix_s = None if t_eff_fix is None else (t_eff_fix / v_scale)
    w_fix_s = None if w_eff_fix is None else (w_eff_fix / v_scale)

    ss_clusters = sorted(float(np.sum(sb.y_j * sb.y_j)) for sb in scaled_blocks)
    s0_sq = max(1e-4, math.fsum(ss_clusters) / float(n_obs - n_params))
    v_min_s = min(float(np.min(sb.v_j)) for sb in scaled_blocks)
    v_max_s = max(float(np.max(sb.v_j)) for sb in scaled_blocks)
    step_tol = 1e-14
    pos_floor = 1e-30 * max(v_min_s, 1e-300)

    def _polish_active_local(theta_start: np.ndarray, dims_use: Sequence[int]) -> Tuple[np.ndarray, float, int]:
        th = theta_start.copy()
        iters_local = 0
        for it in range(1, max_iter + 1):
            iters_local = it
            ll_c, sc_c, fi_c, ob_c = _reml_objective_and_derivs(
                th[0], th[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
            )
            assert sc_c is not None and fi_c is not None and ob_c is not None
            free_l: List[int] = [idx for idx in dims_use if th[idx] > 0.0 or sc_c[idx] > 0.0]
            if not free_l:
                break
            use_newton = it > 15
            stp = np.zeros(2, dtype=np.float64)
            if len(free_l) == 1:
                f0 = free_l[0]
                curv_f = float(fi_c[f0, f0])
                curv_h = float(ob_c[f0, f0])
                curv = curv_h if (use_newton and curv_h > 1e-10 * max(1e-300, curv_f)) else max(curv_f, 1e-300)
                stp[f0] = float(sc_c[f0]) / curv
            else:
                tr_F = float(fi_c[0, 0] + fi_c[1, 1])
                det_H = float(ob_c[0, 0] * ob_c[1, 1] - ob_c[0, 1] * ob_c[1, 0])
                tr_H = float(ob_c[0, 0] + ob_c[1, 1])
                min_eig_H = 0.5 * (tr_H - math.sqrt(max(0.0, tr_H * tr_H - 4.0 * det_H)))
                B_mat = ob_c if (use_newton and min_eig_H > 1e-9 * max(1e-300, tr_F)) else fi_c
                det_B = float(B_mat[0, 0] * B_mat[1, 1] - B_mat[0, 1] * B_mat[1, 0])
                if det_B <= 1e-24 * max(1e-300, tr_F * tr_F):
                    B_mat = fi_c + (1e-10 * max(1e-300, tr_F)) * np.eye(2, dtype=np.float64)
                    det_B = float(B_mat[0, 0] * B_mat[1, 1] - B_mat[0, 1] * B_mat[1, 0])
                stp[0] = float(B_mat[1, 1] * sc_c[0] - B_mat[0, 1] * sc_c[1]) / det_B
                stp[1] = float(-B_mat[1, 0] * sc_c[0] + B_mat[0, 0] * sc_c[1]) / det_B

            pg = _projected_kkt_gradient(th, sc_c, dims_use, fisher=fi_c)
            max_rs = max(abs(float(stp[idx])) / max(float(th[idx]), v_min_s) for idx in free_l)
            if pg < tol and max_rs < step_tol:
                break

            acc = False
            stalled = False
            alp = 1.0
            for _ in range(45):
                cand = th.copy()
                for idx in dims_use:
                    cand[idx] = max(0.0, th[idx] + alp * stp[idx])
                diff = cand - th
                if all(abs(float(diff[idx])) <= 1e-15 * max(float(th[idx]), pos_floor) for idx in dims_use):
                    acc = True
                    stalled = True
                    th = cand
                    break
                ll_n, _, _, _ = _reml_objective_and_derivs(
                    cand[0], cand[1], scaled_blocks, n_obs, n_params, need_derivs=False, _is_qr_prepared=True
                )
                d_der = float(sc_c @ diff)
                if ll_n >= ll_c + 1e-4 * max(0.0, d_der) and ll_n >= ll_c - 1e-15 * (1.0 + abs(ll_c)):
                    th = cand
                    acc = True
                    break
                alp *= 0.5

            if not acc:
                moved_fb = False
                gstp = np.zeros(2, dtype=np.float64)
                for idx in free_l:
                    gstp[idx] = float(sc_c[idx]) / max(float(fi_c[idx, idx]), 1e-300)
                alp = 0.25
                for _ in range(35):
                    cand = th.copy()
                    for idx in dims_use:
                        cand[idx] = max(0.0, th[idx] + alp * gstp[idx])
                    if all(abs(float(cand[idx] - th[idx])) <= 1e-15 * max(float(th[idx]), pos_floor) for idx in dims_use):
                        break
                    ll_n, _, _, _ = _reml_objective_and_derivs(
                        cand[0], cand[1], scaled_blocks, n_obs, n_params, need_derivs=False, _is_qr_prepared=True
                    )
                    if ll_n > ll_c:
                        th = cand
                        moved_fb = True
                        break
                    alp *= 0.5
                if not moved_fb:
                    stalled = True

            if stalled:
                break

        for _ in range(3):
            for idx in dims_use:
                if 0.0 < th[idx] < 1e-6 * v_min_s:
                    cz = th.copy()
                    cz[idx] = 0.0
                    ll_cur, _, _, _ = _reml_objective_and_derivs(
                        th[0], th[1], scaled_blocks, n_obs, n_params, need_derivs=False, _is_qr_prepared=True
                    )
                    ll_z, sc_z, fi_z, _ = _reml_objective_and_derivs(
                        cz[0], cz[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
                    )
                    assert sc_z is not None and fi_z is not None
                    if ll_z >= ll_cur - 1e-14 and _projected_kkt_gradient(cz, sc_z, [idx], fisher=fi_z) <= 1e-12:
                        th = cz

                for _ in range(25):
                    ll_cur, sc_k, fi_k, ob_k = _reml_objective_and_derivs(
                        th[0], th[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
                    )
                    assert sc_k is not None and fi_k is not None and ob_k is not None
                    g_i = float(sc_k[idx])
                    f_ii = max(float(fi_k[idx, idx]), 1e-300)
                    pg_i = _projected_kkt_gradient(th, sc_k, [idx], fisher=fi_k)
                    if th[idx] <= 0.0 and pg_i <= 1e-14:
                        break
                    curv = (
                        float(ob_k[idx, idx])
                        if float(ob_k[idx, idx]) > 1e-10 * f_ii
                        else f_ii
                    )
                    d_i = g_i / curv
                    if pg_i < 1e-14 and abs(d_i) <= step_tol * max(float(th[idx]), v_min_s):
                        break
                    ll_slack = 1e-11 * (1.0 + abs(ll_cur))
                    alp = 1.0
                    imp = False
                    for _ in range(30):
                        cand = th.copy()
                        cand[idx] = max(0.0, th[idx] + alp * d_i)
                        if abs(cand[idx] - th[idx]) <= 1e-15 * max(float(th[idx]), pos_floor):
                            break
                        ll_n, sc_n, fi_n, _ = _reml_objective_and_derivs(
                            cand[0], cand[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
                        )
                        assert sc_n is not None and fi_n is not None
                        cand_pg_i = _projected_kkt_gradient(cand, sc_n, [idx], fisher=fi_n)
                        if (ll_n > ll_cur) or (ll_n >= ll_cur - ll_slack and cand_pg_i < 0.9 * pg_i):
                            th = cand
                            imp = True
                            break
                        alp *= 0.5
                    if not imp:
                        break

        ll_end, _, _, _ = _reml_objective_and_derivs(
            th[0], th[1], scaled_blocks, n_obs, n_params, need_derivs=False, _is_qr_prepared=True
        )
        return th, float(ll_end), iters_local

    def _solve_1d_global(dim_idx: int, fixed_other: float) -> Tuple[np.ndarray, float, int]:
        """Isolate all 1D score sign-change stationary brackets across multi-scale grid and select global max (ISS-44)."""
        other_idx = 1 - dim_idx
        t_lo = min(1e-6, 0.02 * v_min_s)
        t_hi = max(100.0, 20.0 * v_max_s, 20.0 * s0_sq)

        def _eval_1d(val: float) -> Tuple[float, float, float, float]:
            pt = np.zeros(2, dtype=np.float64)
            pt[dim_idx] = val
            pt[other_idx] = fixed_other
            ll_v, sc_v, fi_v, ob_v = _reml_objective_and_derivs(
                pt[0], pt[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
            )
            assert sc_v is not None and fi_v is not None and ob_v is not None
            f_vv = max(float(fi_v[dim_idx, dim_idx]), 1e-300)
            curv_v = (
                float(ob_v[dim_idx, dim_idx])
                if float(ob_v[dim_idx, dim_idx]) > 1e-10 * f_vv
                else f_vv
            )
            return float(ll_v), float(sc_v[dim_idx]), curv_v, f_vv

        for _ in range(60):
            _, sc_hi, _, _ = _eval_1d(t_hi)
            if sc_hi <= 0.0:
                break
            t_hi *= 4.0

        log2_span = max(8.0, math.log2(max(2.0, t_hi / max(t_lo, 1e-300))))
        n_grid_1d = min(280, max(84, int(math.ceil(4.0 * log2_span))))
        grid_1d = np.concatenate([[0.0], np.geomspace(t_lo, t_hi, n_grid_1d)])
        lls_1d = np.empty(grid_1d.size, dtype=np.float64)
        scs_1d = np.empty(grid_1d.size, dtype=np.float64)
        for k_g, gv in enumerate(grid_1d):
            lls_1d[k_g], scs_1d[k_g], _, _ = _eval_1d(float(gv))

        brackets: List[Tuple[float, float]] = []
        for k_g in range(grid_1d.size - 1):
            a_v, b_v = float(grid_1d[k_g]), float(grid_1d[k_g + 1])
            ga, gb = float(scs_1d[k_g]), float(scs_1d[k_g + 1])
            if ga >= 0.0 and gb <= 0.0:
                brackets.append((a_v, b_v))
            elif ga < 0.0 and gb < 0.0:
                mid_v = 0.5 * (a_v + b_v) if a_v == 0.0 else math.sqrt(a_v * b_v)
                ll_m, gm, _, _ = _eval_1d(mid_v)
                if gm >= 0.0:
                    brackets.append((mid_v, b_v))
                elif ll_m > max(float(lls_1d[k_g]), float(lls_1d[k_g + 1])):
                    q1 = 0.5 * (a_v + mid_v) if a_v == 0.0 else math.sqrt(a_v * mid_v)
                    _, gq1, _, _ = _eval_1d(q1)
                    if gq1 >= 0.0:
                        brackets.append((q1, mid_v))

        cand_vals: List[float] = [0.0, float(grid_1d[int(np.argmax(lls_1d))])]
        total_iters_1d = 0
        for a_b, b_b in brackets:
            lo_b, hi_b = a_b, b_b
            cur = 0.5 * (lo_b + hi_b) if lo_b == 0.0 else math.sqrt(lo_b * hi_b)
            for _ in range(60):
                total_iters_1d += 1
                _, gc, curvc, f_cc = _eval_1d(cur)
                if abs(gc) / math.sqrt(f_cc) <= 1e-14 or (hi_b - lo_b) <= 1e-15 * max(cur, pos_floor):
                    break
                if gc > 0.0:
                    lo_b = cur
                else:
                    hi_b = cur
                nw = cur + gc / curvc
                if lo_b < nw < hi_b:
                    cur = nw
                else:
                    cur = 0.5 * (lo_b + hi_b)
            cand_vals.append(cur)

        best_pt_1d = np.zeros(2, dtype=np.float64)
        best_pt_1d[other_idx] = fixed_other
        best_ll_1d = -math.inf
        seen_pos_1d: List[float] = []
        seen_zero_1d = False
        for cv in cand_vals:
            if cv == 0.0:
                if seen_zero_1d:
                    continue
                seen_zero_1d = True
            else:
                if any(abs(cv - sv) <= 1e-11 * max(cv, sv) for sv in seen_pos_1d):
                    continue
                seen_pos_1d.append(cv)
            st = np.zeros(2, dtype=np.float64)
            st[dim_idx] = cv
            st[other_idx] = fixed_other
            if cv == 0.0:
                ll0, g0, _, f00 = _eval_1d(0.0)
                if max(0.0, g0) / math.sqrt(f00) <= grad_tol:
                    pol_pt, pol_ll, it_used = st, ll0, 0
                else:
                    pol_pt, pol_ll, it_used = _polish_active_local(st, [dim_idx])
            else:
                pol_pt, pol_ll, it_used = _polish_active_local(st, [dim_idx])
            total_iters_1d += it_used
            tie_tol = 1e-14 * (1.0 + max(abs(pol_ll), abs(best_ll_1d) if math.isfinite(best_ll_1d) else 0.0))
            if pol_ll > best_ll_1d + tie_tol or (
                abs(pol_ll - best_ll_1d) <= tie_tol and float(pol_pt[dim_idx]) < float(best_pt_1d[dim_idx])
            ):
                best_ll_1d = pol_ll
                best_pt_1d = pol_pt.copy()

        return best_pt_1d, best_ll_1d, total_iters_1d

    if len(active_dims) == 1:
        d0 = active_dims[0]
        other_val = (0.0 if w_fix_s is None else w_fix_s) if d0 == 0 else (0.0 if t_fix_s is None else t_fix_s)
        theta, _, n_iters = _solve_1d_global(d0, other_val)
    else:
        # 2D global search over origin, both 1D boundary faces, and multi-scale 2D interior peaks (ISS-44)
        candidates_2d: List[Tuple[np.ndarray, float]] = []
        n_iters = 0

        # 1. Origin corner (0, 0)
        orig_pt = np.zeros(2, dtype=np.float64)
        ll_orig, sc_orig, _, _ = _reml_objective_and_derivs(
            0.0, 0.0, scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
        )
        assert sc_orig is not None
        candidates_2d.append((orig_pt.copy(), float(ll_orig)))
        if float(sc_orig[0]) > 0.0 or float(sc_orig[1]) > 0.0:
            p_orig, ll_porig, it_o = _polish_active_local(orig_pt, [0, 1])
            n_iters += it_o
            candidates_2d.append((p_orig, ll_porig))

        # 2. Boundary face omega^2 = 0
        face_t, ll_ft, it_ft = _solve_1d_global(0, 0.0)
        n_iters += it_ft
        candidates_2d.append((face_t.copy(), ll_ft))
        _, sc_ft, _, _ = _reml_objective_and_derivs(
            face_t[0], face_t[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
        )
        if sc_ft is not None and float(sc_ft[1]) > 0.0:
            p_ft, ll_pft, it_pft = _polish_active_local(face_t, [0, 1])
            n_iters += it_pft
            candidates_2d.append((p_ft, ll_pft))

        # 3. Boundary face tau^2 = 0
        face_w, ll_fw, it_fw = _solve_1d_global(1, 0.0)
        n_iters += it_fw
        candidates_2d.append((face_w.copy(), ll_fw))
        _, sc_fw, _, _ = _reml_objective_and_derivs(
            face_w[0], face_w[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
        )
        if sc_fw is not None and float(sc_fw[0]) > 0.0:
            p_fw, ll_pfw, it_pfw = _polish_active_local(face_w, [0, 1])
            n_iters += it_pfw
            candidates_2d.append((p_fw, ll_pfw))

        # 4. Multi-scale 2D interior log-grid
        g2_lo = min(1e-5, 0.05 * v_min_s)
        g2_hi = max(20.0, 10.0 * v_max_s, 10.0 * s0_sq, 2.0 * max(float(face_t[0]), float(face_w[1])))
        span_2d = max(8.0, math.log2(max(2.0, g2_hi / max(g2_lo, 1e-300))))
        n_g2 = min(16, max(10, int(math.ceil(0.3 * span_2d))))
        g2_axis = np.geomspace(g2_lo, g2_hi, n_g2)
        ll_grid = np.empty((n_g2, n_g2), dtype=np.float64)
        for ia, ta in enumerate(g2_axis):
            for ib, wb in enumerate(g2_axis):
                ll_ab, _, _, _ = _reml_objective_and_derivs(
                    float(ta), float(wb), scaled_blocks, n_obs, n_params, need_derivs=False, _is_qr_prepared=True
                )
                ll_grid[ia, ib] = float(ll_ab)

        starts_2d: List[Tuple[float, np.ndarray]] = []
        for ia in range(n_g2):
            for ib in range(n_g2):
                val_c = float(ll_grid[ia, ib])
                nb_sub = ll_grid[max(0, ia - 1) : min(n_g2, ia + 2), max(0, ib - 1) : min(n_g2, ib + 2)]
                if val_c >= float(np.max(nb_sub)):
                    starts_2d.append((val_c, np.array([float(g2_axis[ia]), float(g2_axis[ib])], dtype=np.float64)))
        flat_best = int(np.argmax(ll_grid))
        ia_b, ib_b = divmod(flat_best, n_g2)
        starts_2d.append((float(ll_grid[ia_b, ib_b]), np.array([float(g2_axis[ia_b]), float(g2_axis[ib_b])], dtype=np.float64)))

        s0_mults = (0.02, 0.08, 0.25, 0.75, 2.0, 5.0)
        best_s0_ll = -math.inf
        best_s0_pt = np.array([0.25 * s0_sq, 0.25 * s0_sq], dtype=np.float64)
        for mt in s0_mults:
            for mw in s0_mults:
                ll_s0, _, _, _ = _reml_objective_and_derivs(
                    mt * s0_sq, mw * s0_sq, scaled_blocks, n_obs, n_params, need_derivs=False, _is_qr_prepared=True
                )
                if ll_s0 > best_s0_ll:
                    best_s0_ll = float(ll_s0)
                    best_s0_pt = np.array([mt * s0_sq, mw * s0_sq], dtype=np.float64)
        starts_2d.append((best_s0_ll, best_s0_pt))
        starts_2d.sort(key=lambda item: item[0], reverse=True)

        launched: List[np.ndarray] = []
        for _, st_pt in starts_2d:
            if any(
                float(np.max(np.abs(st_pt - lp) / np.maximum(np.maximum(st_pt, lp), pos_floor))) < 1e-4
                for lp in launched
            ):
                continue
            launched.append(st_pt)
            p_2d, ll_p2d, it_2d = _polish_active_local(st_pt, [0, 1])
            n_iters += it_2d
            candidates_2d.append((p_2d, ll_p2d))
            if len(launched) >= 6:
                break

        kkt_cands: List[Tuple[np.ndarray, float]] = []
        for c_pt, c_ll in candidates_2d:
            _, sc_chk, fi_chk, _ = _reml_objective_and_derivs(
                c_pt[0], c_pt[1], scaled_blocks, n_obs, n_params, need_derivs=True, _is_qr_prepared=True
            )
            if sc_chk is not None and fi_chk is not None and _projected_kkt_gradient(c_pt, sc_chk, [0, 1], fisher=fi_chk) <= grad_tol:
                kkt_cands.append((c_pt, c_ll))

        pool_cands = kkt_cands if kkt_cands else candidates_2d
        theta = pool_cands[0][0].copy()
        best_ll_2d = pool_cands[0][1]
        for c_pt, c_ll in pool_cands[1:]:
            tie_tol = 1e-14 * (1.0 + max(abs(c_ll), abs(best_ll_2d)))
            if c_ll > best_ll_2d + tie_tol or (
                abs(c_ll - best_ll_2d) <= tie_tol
                and (float(c_pt[0] + c_pt[1]), float(c_pt[1])) < (float(theta[0] + theta[1]), float(theta[1]))
            ):
                best_ll_2d = c_ll
                theta = c_pt.copy()

    theta_unscaled = np.array(
        [
            t_eff_fix if t_eff_fix is not None else float(theta[0]) * v_scale,
            w_eff_fix if w_eff_fix is not None else (float(theta[1]) * v_scale if 1 in active_dims else 0.0),
        ],
        dtype=np.float64,
    )
    if 1e-120 <= v_scale <= 1e120:
        ll_final, sc_final, fi_final, _ = _reml_objective_and_derivs(
            theta_unscaled[0],
            theta_unscaled[1],
            q_blocks_raw,
            n_obs,
            n_params,
            need_derivs=True,
            _is_qr_prepared=True,
            _log_abs_det_r=log_det_r,
        )
        assert sc_final is not None and fi_final is not None
        raw_proj_score = _raw_projected_kkt_gradient(theta_unscaled, sc_final, active_dims)
        final_proj_score = _projected_kkt_gradient(theta_unscaled, sc_final, active_dims, fisher=fi_final)
    else:
        ll_final, _, _, _ = _reml_objective_and_derivs(
            theta_unscaled[0],
            theta_unscaled[1],
            q_blocks_raw,
            n_obs,
            n_params,
            need_derivs=False,
            _is_qr_prepared=True,
            _log_abs_det_r=log_det_r,
        )
        theta_s_final = np.array([theta_unscaled[0] / v_scale, theta_unscaled[1] / v_scale], dtype=np.float64)
        _, sc_s_fin, fi_s_fin, _ = _reml_objective_and_derivs(
            theta_s_final[0],
            theta_s_final[1],
            scaled_blocks,
            n_obs,
            n_params,
            need_derivs=True,
            _is_qr_prepared=True,
        )
        assert sc_s_fin is not None and fi_s_fin is not None
        raw_s = _raw_projected_kkt_gradient(theta_s_final, sc_s_fin, active_dims)
        raw_proj_score = (raw_s / v_scale) if v_scale >= 1e-290 else (float("inf") if raw_s > 0.0 else 0.0)
        final_proj_score = _projected_kkt_gradient(theta_s_final, sc_s_fin, active_dims, fisher=fi_s_fin)
    if _out_raw_score is not None:
        _out_raw_score.append(raw_proj_score)
    converged = bool(final_proj_score <= grad_tol)

    return (
        float(theta_unscaled[0]),
        float(theta_unscaled[1]),
        float(ll_final),
        converged,
        int(n_iters),
        float(final_proj_score),
    )


def estimate_ce_mom(blocks: Sequence[ClusterBlock], n_params: int) -> float:
    """Scale-, basis-, and location-invariant closed-form Correlated Effects method-of-moments tau^2."""
    q_blocks, _, prep_aux = _prepare_reparam_blocks(blocks)
    id_info = _variance_component_identifiability(prep_aux["Q_blocks_dd"], "CE", None, None)
    if id_info["d1_zero"]:
        return 0.0
    v_scale = _geometric_variance_scale(q_blocks)
    sd_scale = math.sqrt(v_scale)

    XtW0X = np.zeros((n_params, n_params), dtype=np.float64)
    XtW0y = np.zeros(n_params, dtype=np.float64)
    w0_scalars: List[float] = []

    for blk in q_blocks:
        v_bar_s = float(np.mean(blk.v_j / v_scale))
        w0 = 1.0 / (blk.m_j * v_bar_s)
        w0_scalars.append(w0)
        XtW0X += w0 * (blk.X_j.T @ blk.X_j)
        XtW0y += w0 * (blk.X_j.T @ (blk.y_j / sd_scale))

    M0 = sym_solve_spd(XtW0X)
    beta0 = M0 @ XtW0y

    Q_E = 0.0
    sum_1W1 = 0.0
    sum_tr_WSigma = 0.0
    K_ones = np.zeros((n_params, n_params), dtype=np.float64)
    K_sigma = np.zeros((n_params, n_params), dtype=np.float64)

    for blk, w0 in zip(q_blocks, w0_scalars):
        y_s = blk.y_j / sd_scale
        Sig_s = blk.Sigma_j / v_scale
        r0 = y_s - blk.X_j @ beta0
        Q_E += w0 * float(r0 @ r0)
        sum_1W1 += w0 * float(blk.m_j)
        sum_tr_WSigma += w0 * float(np.trace(Sig_s))

        x_sum = np.sum(blk.X_j, axis=0)
        K_ones += (w0 * w0) * np.outer(x_sum, x_sum)
        K_sigma += (w0 * w0) * (blk.X_j.T @ Sig_s @ blk.X_j)

    A_ce = sum_1W1 - float(np.trace(M0 @ K_ones))
    C_ce = sum_tr_WSigma - float(np.trace(M0 @ K_sigma))
    if A_ce <= 1e-12 * max(1.0, sum_1W1):
        return 0.0
    return v_scale * max(0.0, (Q_E - C_ce) / A_ce)


def estimate_he_mom(
    blocks: Sequence[ClusterBlock],
    n_obs: int,
    n_params: int,
    tau2_fixed: Optional[float] = None,
    omega2_fixed: Optional[float] = None,
) -> Tuple[float, float]:
    """Scale-, basis-, and location-invariant precision-projected Hierarchical Effects MoM (ISS-03, ISS-40, ISS-41)."""
    t_fix = _validate_fixed_variance(tau2_fixed, "tau2_fixed")
    w_fix = _validate_fixed_variance(omega2_fixed, "omega2_fixed")
    if t_fix is not None and w_fix is not None:
        return float(t_fix), float(w_fix)

    q_blocks, _, prep_aux = _prepare_reparam_blocks(blocks)
    id_info = _variance_component_identifiability(prep_aux["Q_blocks_dd"], "HE", t_fix, w_fix)
    v_scale = _geometric_variance_scale(q_blocks)
    sd_scale = math.sqrt(v_scale)
    t_fix_s = None if t_fix is None else (t_fix / v_scale)
    w_fix_s = None if w_fix is None else (w_fix / v_scale)
    if id_info["d1_zero"] and t_fix_s is None:
        t_fix_s = 0.0
        t_fix = 0.0

    has_non_singleton = any(blk.m_j > 1 for blk in q_blocks) and (not id_info["d1_collinear_d2"])
    XtSinvX = np.zeros((n_params, n_params), dtype=np.float64)
    XtSinvy = np.zeros(n_params, dtype=np.float64)
    sinv_list: List[np.ndarray] = []

    for blk in q_blocks:
        v_s = blk.v_j / v_scale
        y_s = blk.y_j / sd_scale
        sinv = 1.0 / v_s
        sinv_list.append(sinv)
        XtSinvX += (blk.X_j.T * sinv) @ blk.X_j
        XtSinvy += blk.X_j.T @ (sinv * y_s)

    M1 = sym_solve_spd(XtSinvX)
    beta1 = M1 @ XtSinvy

    Q1 = 0.0
    Q2 = 0.0
    sum_w_dot = 0.0
    K1_ones = np.zeros((n_params, n_params), dtype=np.float64)
    K1_sq = np.zeros((n_params, n_params), dtype=np.float64)
    XUX = np.zeros((n_params, n_params), dtype=np.float64)
    XU_11_SinvX = np.zeros((n_params, n_params), dtype=np.float64)
    XU_SinvX = np.zeros((n_params, n_params), dtype=np.float64)

    for blk, sinv in zip(q_blocks, sinv_list):
        y_s = blk.y_j / sd_scale
        r1 = y_s - blk.X_j @ beta1
        Q1 += float(np.sum(sinv * (r1 * r1)))
        w_dot = float(np.sum(sinv))
        sum_w_dot += w_dot
        sr_sum = float(np.sum(sinv * r1))
        Q2 += (sr_sum * sr_sum) / w_dot

        z_j = blk.X_j.T @ sinv
        K1_ones += np.outer(z_j, z_j)
        K1_sq += (blk.X_j.T * (sinv * sinv)) @ blk.X_j

        u_z = np.outer(z_j, z_j) / w_dot
        XUX += u_z
        XU_11_SinvX += np.outer(z_j, z_j)
        z2_j = blk.X_j.T @ (sinv * sinv)
        XU_SinvX += np.outer(z_j, z2_j) / w_dot

    A1 = sum_w_dot - float(np.trace(M1 @ K1_ones))
    B1 = sum_w_dot - float(np.trace(M1 @ K1_sq))
    C1 = float(n_obs - n_params)
    coef_tol_1 = 1e-12 * max(1.0, sum_w_dot)

    # ISS-03: All-singleton conditional moment solving when either tau^2 or omega^2 is fixed
    if not has_non_singleton:
        if t_fix_s is not None:
            omega2_s = max(0.0, (Q1 - C1 - A1 * t_fix_s) / B1) if B1 > coef_tol_1 else 0.0
            return float(t_fix), float(v_scale * omega2_s)
        w_used_s = 0.0 if w_fix_s is None else float(w_fix_s)
        tau2_s = max(0.0, (Q1 - C1 - B1 * w_used_s) / A1) if A1 > coef_tol_1 else 0.0
        return float(v_scale * tau2_s), float(v_scale * w_used_s)

    MXUXM = M1 @ XUX @ M1
    A2 = sum_w_dot - 2.0 * float(np.trace(M1 @ XU_11_SinvX)) + float(np.sum(MXUXM * K1_ones.T))
    tr_UG2 = sum(float(np.sum(sinv * sinv)) / float(np.sum(sinv)) for sinv in sinv_list)
    B2 = tr_UG2 - 2.0 * float(np.trace(M1 @ XU_SinvX)) + float(np.sum(MXUXM * K1_sq.T))
    C2 = float(len(blocks)) - float(np.trace(M1 @ XUX))
    coef_tol_2 = 1e-12 * max(1.0, sum_w_dot)

    if w_fix_s is not None:
        tau2_cond_s = max(0.0, ((Q2 - C2) - B2 * w_fix_s) / A2) if A2 > coef_tol_2 else 0.0
        return float(v_scale * tau2_cond_s), float(w_fix)

    if t_fix_s is not None:
        omega2_cond_s = max(0.0, ((Q1 - C1) - A1 * t_fix_s) / B1) if B1 > coef_tol_1 else 0.0
        return float(t_fix), float(v_scale * omega2_cond_s)

    # ISS-29: Row- and column-equilibrated SVD solution of the 2 x 2 moment system
    A_sys = np.array([[A1, B1], [A2, B2]], dtype=np.float64)
    rhs_sys = np.array([Q1 - C1, Q2 - C2], dtype=np.float64)
    row_scales = np.linalg.norm(A_sys, axis=1)
    if np.any(row_scales <= coef_tol_1):
        tau2_fb = max(0.0, (Q2 - C2) / A2) if A2 > coef_tol_2 else 0.0
        return float(v_scale * tau2_fb), 0.0

    A_row = A_sys / row_scales[:, None]
    rhs_row = rhs_sys / row_scales
    col_scales = np.linalg.norm(A_row, axis=0)
    if np.any(col_scales <= 1e-12):
        tau2_fb = max(0.0, (Q2 - C2) / A2) if A2 > coef_tol_2 else 0.0
        return float(v_scale * tau2_fb), 0.0

    A_eq = A_row / col_scales[None, :]
    U_he, s_he, Vt_he = np.linalg.svd(A_eq, full_matrices=False)
    if float(s_he[-1]) <= 1e-10 * float(s_he[0]):
        tau2_fb = max(0.0, (Q2 - C2) / A2) if A2 > coef_tol_2 else 0.0
        return float(v_scale * tau2_fb), 0.0

    sol_eq = Vt_he.T @ ((U_he.T @ rhs_row) / s_he)
    sol_s = sol_eq / col_scales
    tau2_raw = float(sol_s[0])
    omega2_raw = float(sol_s[1])

    if tau2_raw >= 0.0 and omega2_raw >= 0.0:
        return float(v_scale * tau2_raw), float(v_scale * omega2_raw)
    if omega2_raw < 0.0 and tau2_raw >= 0.0:
        tau2_clamped = max(0.0, (Q2 - C2) / A2) if A2 > coef_tol_2 else 0.0
        return float(v_scale * tau2_clamped), 0.0
    if tau2_raw < 0.0 and omega2_raw >= 0.0:
        omega2_clamped = max(0.0, (Q1 - C1) / B1) if B1 > coef_tol_1 else 0.0
        return 0.0, float(v_scale * omega2_clamped)
    t_only = max(0.0, (Q2 - C2) / A2) if A2 > coef_tol_2 else 0.0
    w_only = max(0.0, (Q1 - C1) / B1) if B1 > coef_tol_1 else 0.0
    if t_only > 0.0 and t_only >= w_only:
        return float(v_scale * t_only), 0.0
    if w_only > 0.0:
        return 0.0, float(v_scale * w_only)
    return 0.0, 0.0


def _dd_vec_norm_scaled(col_hi: np.ndarray, col_lo: np.ndarray) -> Tuple[float, float]:
    mx = float(np.max(np.abs(col_hi))) if col_hi.size > 0 else 0.0
    if mx == 0.0:
        mx = float(np.max(np.abs(col_lo))) if col_lo.size > 0 else 0.0
    if mx == 0.0:
        return 0.0, 0.0
    _, exp2 = math.frexp(mx)
    sh = -exp2
    ch = np.ldexp(col_hi, sh)
    cl = np.ldexp(col_lo, sh)
    ph, pl = _dd_mul(ch, cl, ch, cl)
    nh, nl = 0.0, 0.0
    for r_i in range(ph.shape[0]):
        nh, nl = _dd_add(nh, nl, float(ph[r_i]), float(pl[r_i]))
    rh, rl = _dd_sqrt_scalar(nh, nl)
    return math.ldexp(rh, -sh), math.ldexp(rl, -sh)


def _structural_cluster_ranks(X_blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Compute exact structural rank m_j - (p - rank(X_{-j})) directly on off-study blocks in 106-bit (ISS-39)."""
    n_clusters = len(X_blocks)
    n_params = int(X_blocks[0].shape[1])
    out = np.zeros(n_clusters, dtype=np.int64)
    for j in range(n_clusters):
        m_j = int(X_blocks[j].shape[0])
        off_blocks = [X_blocks[k] for k in range(n_clusters) if k != j]
        r_out = _dd_pivoted_col_rank_blocks(off_blocks, rel_tol=1e-25)
        out[j] = max(0, m_j - (n_params - r_out))
    return out


def _compute_dd_bread_and_h_comp(
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    X_dd_blocks: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    W_roots_dd: Optional[Sequence[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]]] = None,
) -> Dict[str, Any]:
    """Compute 106-bit bread M_dd, orthonormal blocks Q_dd, and cancellation-free H_comp_dd (ISS-27, ISS-34, ISS-39)."""
    n_clusters = len(X_blocks)
    n_params = X_blocks[0].shape[1]

    Wh_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    Wih_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    Xw_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx_j, (X_j, W_j) in enumerate(zip(X_blocks, W_blocks)):
        if W_roots_dd is not None:
            wh, wih = W_roots_dd[idx_j]
        else:
            wh, wih, _, _ = _dd_spd_roots_and_spectrum(W_j)
        Wh_dd.append(wh)
        Wih_dd.append(wih)
        if X_dd_blocks is not None:
            Xjh, Xjl = X_dd_blocks[idx_j]
        else:
            Xjh, Xjl = X_j, np.zeros_like(X_j)
        Xw_dd.append(_dd_matmul(wh[0], wh[1], Xjh, Xjl))

    exps = np.zeros(n_params, dtype=np.int64)
    for c_idx in range(n_params):
        mx_c = max((float(np.max(np.abs(Xwh[:, c_idx]))) for Xwh, _ in Xw_dd if Xwh.shape[0] > 0), default=0.0)
        if mx_c <= 0.0:
            exps[c_idx] = 0
        else:
            _, exp_mc = math.frexp(mx_c)
            if -300 <= exp_mc <= 300:
                sq_terms = sorted(float(np.sum(Xwh[:, c_idx] * Xwh[:, c_idx])) for Xwh, _ in Xw_dd)
                col_sq_c = max(1e-300, math.fsum(sq_terms))
                exps[c_idx] = int(math.floor(0.5 * math.log2(col_sq_c)))
            else:
                sq_terms = sorted(
                    float(np.sum(_ldexp_safe_array(Xwh[:, c_idx], -int(exp_mc)) ** 2)) for Xwh, _ in Xw_dd
                )
                col_sq_c = max(1e-300, math.fsum(sq_terms))
                exps[c_idx] = int(math.floor(0.5 * math.log2(col_sq_c))) + int(exp_mc)

    use_fast_p2 = bool(np.all((exps >= -950) & (exps <= 950)))
    if use_fast_p2:
        d_p2 = np.ldexp(np.ones(n_params, dtype=np.float64), exps.astype(np.int32))
        di_p2 = 1.0 / d_p2
        Xw_eq_dd = [(Xwh * di_p2[None, :], Xwl * di_p2[None, :]) for Xwh, Xwl in Xw_dd]
    else:
        di_p2 = _ldexp_safe_array(np.ones(n_params, dtype=np.float64), -exps)
        Xw_eq_dd = [(_ldexp_safe_array(Xwh, -exps[None, :]), _ldexp_safe_array(Xwl, -exps[None, :])) for Xwh, Xwl in Xw_dd]
    xw_norms = _common_scaled_sq_norms([Xwh for Xwh, _ in Xw_eq_dd])
    order_all = sorted(range(n_clusters), key=lambda k: (xw_norms[k], k))

    Seq_hi = np.zeros((n_params, n_params), dtype=np.float64)
    Seq_lo = np.zeros((n_params, n_params), dtype=np.float64)
    for k in order_all:
        Xwh, Xwl = Xw_eq_dd[k]
        Seq_hi, Seq_lo = _dd_add(Seq_hi, Seq_lo, *_dd_matmul(Xwh.T, Xwl.T, Xwh, Xwl))
    Seq_hi, Seq_lo = _dd_sym(Seq_hi, Seq_lo)

    ev_h, ev_l, Uh, Ul = _dd_eigh_sym(Seq_hi, Seq_lo)
    sih_h = np.zeros(n_params, dtype=np.float64)
    sih_l = np.zeros(n_params, dtype=np.float64)
    si_h = np.zeros(n_params, dtype=np.float64)
    si_l = np.zeros(n_params, dtype=np.float64)
    for i in range(n_params):
        rh, rl = _dd_sqrt_scalar(float(ev_h[i]), float(ev_l[i]))
        sih_h[i], sih_l[i] = _dd_div(1.0, 0.0, rh, rl)
        si_h[i], si_l[i] = _dd_div(1.0, 0.0, float(ev_h[i]), float(ev_l[i]))

    Seq_ih = _dd_sym(*_dd_matmul(*_dd_mul(Uh, Ul, sih_h[None, :], sih_l[None, :]), Uh.T, Ul.T))
    Seq_inv = _dd_sym(*_dd_matmul(*_dd_mul(Uh, Ul, si_h[None, :], si_l[None, :]), Uh.T, Ul.T))
    if use_fast_p2:
        M_dd = ((Seq_inv[0] * di_p2[:, None]) * di_p2[None, :], (Seq_inv[1] * di_p2[:, None]) * di_p2[None, :])
    else:
        M_dd = (_ldexp_safe_mat_outer(Seq_inv[0], -exps, -exps), _ldexp_safe_mat_outer(Seq_inv[1], -exps, -exps))

    Q_dd = [_dd_matmul(Xwh, Xwl, Seq_ih[0], Seq_ih[1]) for Xwh, Xwl in Xw_eq_dd]
    q_norms = _common_scaled_sq_norms([Qh for Qh, _ in Q_dd])

    H_comp_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    for j in range(n_clusters):
        Qh, Ql = Q_dd[j]
        m_j = Qh.shape[0]
        QQ_dd = _dd_sym(*_dd_matmul(Qh, Ql, Qh.T, Ql.T))
        lam_h, lam_l, Uq_h, Uq_l = _dd_eigh_sym(QQ_dd[0], QQ_dd[1])

        hi_idx = [a for a in range(m_j) if float(lam_h[a]) > 0.25]
        lo_idx = [a for a in range(m_j) if float(lam_h[a]) <= 0.25]
        Pperp_h = np.zeros((m_j, m_j), dtype=np.float64)
        Pperp_l = np.zeros((m_j, m_j), dtype=np.float64)

        if hi_idx:
            U1h, U1l = Uq_h[:, hi_idx], Uq_l[:, hi_idx]
            QtU1_h, QtU1_l = _dd_matmul(Qh.T, Ql.T, U1h, U1l)
            inv_sig_h = np.zeros(len(hi_idx), dtype=np.float64)
            inv_sig_l = np.zeros(len(hi_idx), dtype=np.float64)
            for idx_a, a in enumerate(hi_idx):
                sh, sl = _dd_sqrt_scalar(float(lam_h[a]), float(lam_l[a]))
                inv_sig_h[idx_a], inv_sig_l[idx_a] = _dd_div(1.0, 0.0, sh, sl)
            Vh, Vl = _dd_mul(QtU1_h, QtU1_l, inv_sig_h[None, :], inv_sig_l[None, :])
            # Form Q_k @ V BEFORE squaring so O(delta) singular modes keep 106 - log2(1/delta) bits (ISS-39)
            qvk_raw: List[Tuple[int, np.ndarray, np.ndarray]] = []
            for k in range(n_clusters):
                if k == j:
                    continue
                Qkh, Qkl = Q_dd[k]
                qvk_h, qvk_l = _dd_matmul(Qkh, Qkl, Vh, Vl)
                qvk_raw.append((k, qvk_h, qvk_l))
            qvk_norms = _common_scaled_sq_norms([item[1] for item in qvk_raw])
            qv_terms = [(qvk_norms[idx_t], item[0], item[1], item[2]) for idx_t, item in enumerate(qvk_raw)]
            qv_terms.sort(key=lambda t: (t[0], t[1]))
            Mp_h = np.zeros((len(hi_idx), len(hi_idx)), dtype=np.float64)
            Mp_l = np.zeros((len(hi_idx), len(hi_idx)), dtype=np.float64)
            for _, _, qvk_h, qvk_l in qv_terms:
                Mp_h, Mp_l = _dd_add(Mp_h, Mp_l, *_dd_matmul(qvk_h.T, qvk_l.T, qvk_h, qvk_l))
            Mp_dd = _dd_sym(Mp_h, Mp_l)
            P1_dd = _dd_matmul(*_dd_matmul(U1h, U1l, Mp_dd[0], Mp_dd[1]), U1h.T, U1l.T)
            Pperp_h, Pperp_l = _dd_add(Pperp_h, Pperp_l, P1_dd[0], P1_dd[1])

        if lo_idx:
            U0h, U0l = Uq_h[:, lo_idx], Uq_l[:, lo_idx]
            oml_h = np.zeros(len(lo_idx), dtype=np.float64)
            oml_l = np.zeros(len(lo_idx), dtype=np.float64)
            for idx_a, a in enumerate(lo_idx):
                oml_h[idx_a], oml_l[idx_a] = _dd_sub(1.0, 0.0, float(lam_h[a]), float(lam_l[a]))
            P0_dd = _dd_matmul(*_dd_mul(U0h, U0l, oml_h[None, :], oml_l[None, :]), U0h.T, U0l.T)
            Pperp_h, Pperp_l = _dd_add(Pperp_h, Pperp_l, P0_dd[0], P0_dd[1])

        Pperp_h, Pperp_l = _dd_sym(Pperp_h, Pperp_l)
        Hc_dd = _dd_matmul(*_dd_matmul(Wih_dd[j][0], Wih_dd[j][1], Pperp_h, Pperp_l), Wh_dd[j][0], Wh_dd[j][1])
        H_comp_dd.append(Hc_dd)

    M_f64 = 0.5 * ((M_dd[0] + M_dd[1]) + (M_dd[0] + M_dd[1]).T)
    H_comp_blocks = [Hc_h + Hc_l for Hc_h, Hc_l in H_comp_dd]
    return {
        "M_dd": M_dd,
        "M_bread": M_f64,
        "Wh_dd": Wh_dd,
        "Wih_dd": Wih_dd,
        "Q_dd": Q_dd,
        "q_norms": q_norms,
        "Seq_ih": Seq_ih,
        "di_p2": di_p2,
        "exps_p2": exps,
        "H_comp_dd": H_comp_dd,
        "H_comp_blocks": H_comp_blocks,
    }


def _compute_dd_projectors_and_b_blocks(
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    Phi_blocks: Sequence[np.ndarray],
    proj_cache: Optional[Dict[str, Any]] = None,
    Q_blocks_dd: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    W_dd_blocks: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    W_roots_dd: Optional[Sequence[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]]] = None,
    Phi_dd_blocks: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    Phi_spectrum_dd_blocks: Optional[
        Sequence[
            Tuple[
                Tuple[np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray],
            ]
        ]
    ] = None,
) -> Dict[str, Any]:
    """Compute 106-bit cancellation-free residual covariances B_j_dd and structural ranks (ISS-34, ISS-39, ISS-41, ISS-49)."""
    n_clusters = len(X_blocks)
    if Q_blocks_dd is None:
        qr_local = _dd_qr_reparam(X_blocks)
        q_dd_use: Sequence[Tuple[np.ndarray, np.ndarray]] = qr_local["Q_blocks_dd"]
        q_f64_use = qr_local["Q_f64_blocks"]
    else:
        q_dd_use = Q_blocks_dd
        q_f64_use = [qh + ql for qh, ql in q_dd_use]

    base = (
        _compute_dd_bread_and_h_comp(q_f64_use, W_blocks, X_dd_blocks=q_dd_use, W_roots_dd=W_roots_dd)
        if proj_cache is None
        else proj_cache
    )
    M_dd = base["M_dd"]
    H_comp_dd = base["H_comp_dd"]
    structural_ranks = _structural_cluster_ranks(X_blocks)

    Ph_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    Pih_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    Uphi_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    lam_phi_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    F_dd: List[Tuple[np.ndarray, np.ndarray]] = []

    for idx_k, (W_j, Phi_j) in enumerate(zip(W_blocks, Phi_blocks)):
        Qkh, Qkl = q_dd_use[idx_k]
        if Phi_spectrum_dd_blocks is not None:
            ph, pih, u_p, lam_p = Phi_spectrum_dd_blocks[idx_k]
        elif Phi_dd_blocks is not None:
            ph, pih, u_p, lam_p = _dd_spd_roots_and_spectrum(Phi_dd_blocks[idx_k][0], Phi_dd_blocks[idx_k][1])
        else:
            ph, pih, u_p, lam_p = _dd_spd_roots_and_spectrum(Phi_j)
        Ph_dd.append(ph)
        Pih_dd.append(pih)
        Uphi_dd.append(u_p)
        lam_phi_dd.append(lam_p)
        Wjh, Wjl = W_dd_blocks[idx_k] if W_dd_blocks is not None else (W_j, np.zeros_like(W_j))
        xw_dd = _dd_matmul(Qkh.T, Qkl.T, Wjh, Wjl)
        fk_dd = _dd_matmul(xw_dd[0], xw_dd[1], ph[0], ph[1])
        F_dd.append(fk_dd)

    B_dd_list: List[Tuple[np.ndarray, np.ndarray]] = []
    for j in range(n_clusters):
        Qjh, Qjl = q_dd_use[j]
        m_j = int(Qjh.shape[0])
        Phi_hi_j, Phi_lo_j = Phi_dd_blocks[j] if Phi_dd_blocks is not None else (Phi_blocks[j], np.zeros_like(Phi_blocks[j]))
        QM_dd = _dd_matmul(Qjh, Qjl, M_dd[0], M_dd[1])
        Hc_h, Hc_l = H_comp_dd[j]
        B1_dd = _dd_matmul(*_dd_matmul(Hc_h, Hc_l, Phi_hi_j, Phi_lo_j), Hc_h.T, Hc_l.T)

        # Form unsquared cross-cluster linear map (Q_j M) F_k BEFORE summing outer products (ISS-39)
        qfk_raw: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for k in range(n_clusters):
            if k == j:
                continue
            Fkh, Fkl = F_dd[k]
            qfk_h, qfk_l = _dd_matmul(QM_dd[0], QM_dd[1], Fkh, Fkl)
            qfk_raw.append((k, qfk_h, qfk_l))
        qfk_norms = _common_scaled_sq_norms([item[1] for item in qfk_raw])
        qf_terms = [(qfk_norms[idx_t], item[0], item[1], item[2]) for idx_t, item in enumerate(qfk_raw)]
        qf_terms.sort(key=lambda t: (t[0], t[1]))
        B2_h = np.zeros((m_j, m_j), dtype=np.float64)
        B2_l = np.zeros((m_j, m_j), dtype=np.float64)
        for _, _, qfk_h, qfk_l in qf_terms:
            B2_h, B2_l = _dd_add(B2_h, B2_l, *_dd_matmul(qfk_h, qfk_l, qfk_h.T, qfk_l.T))

        Bj_dd = _dd_sym(*_dd_add(B1_dd[0], B1_dd[1], B2_h, B2_l))
        B_dd_list.append(Bj_dd)

    return {
        **base,
        "structural_ranks": structural_ranks,
        "Ph_dd": Ph_dd,
        "Pih_dd": Pih_dd,
        "Uphi_dd": Uphi_dd,
        "lam_phi_dd": lam_phi_dd,
        "F_tilde_dd": F_dd,
        "B_dd_list": B_dd_list,
    }


def _compute_h_comp_blocks(
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    """Build 106-bit-backed bread M, orthonormal blocks Q_j, and cancellation-free H_comp_blocks."""
    base = _compute_dd_bread_and_h_comp(X_blocks, W_blocks)
    Q_list = [Qh + Ql for Qh, Ql in base["Q_dd"]]
    W_half_list = [Wh + Wl for Wh, Wl in base["Wh_dd"]]
    W_inv_half_list = [Wih + Wil for Wih, Wil in base["Wih_dd"]]
    d_col = 1.0 / base["di_p2"]
    S_eq_inv_half = base["Seq_ih"][0] + base["Seq_ih"][1]
    return base["M_bread"], Q_list, W_half_list, W_inv_half_list, base["H_comp_blocks"], d_col, S_eq_inv_half


def _compute_gls_and_projectors(
    X_blocks: Sequence[np.ndarray],
    y_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    qr_cache: Optional[Dict[str, Any]] = None,
    W_roots_dd: Optional[Sequence[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]]] = None,
) -> Dict[str, Any]:
    """Compute 106-bit QR-reparameterized GLS estimates, residuals, and reference outcomes (ISS-32, ISS-40, ISS-41)."""
    qr = _dd_qr_reparam(X_blocks) if qr_cache is None else qr_cache
    Q_blocks_dd = qr["Q_blocks_dd"]
    Q_f64_blocks = qr["Q_f64_blocks"]
    R_inv_dd = qr["R_inv_dd"]
    yp = _dd_project_y_orth(Q_blocks_dd, y_blocks)
    gam_ols_h, gam_ols_l = yp["gamma_ols_dd"]
    yp_dd_blocks = yp["y_perp_dd_blocks"]

    base = _compute_dd_bread_and_h_comp(Q_f64_blocks, W_blocks, X_dd_blocks=Q_blocks_dd, W_roots_dd=W_roots_dd)
    n_clusters = len(X_blocks)
    n_params = X_blocks[0].shape[1]
    Wh_dd = base["Wh_dd"]
    Wih_dd = base["Wih_dd"]
    Q_dd = base["Q_dd"]
    q_norms = base["q_norms"]
    Seq_ih = base["Seq_ih"]
    di_p2 = base["di_p2"]
    exps_p2 = base.get("exps_p2", np.zeros(n_params, dtype=np.int64))
    use_fast_exps = bool(np.all((exps_p2 >= -950) & (exps_p2 <= 950)))
    H_comp_dd = base["H_comp_dd"]
    M_tilde_dd = base["M_dd"]
    col_scale_exp = qr.get("col_scale_exp", np.zeros(n_params, dtype=np.int64))
    has_col_scale = bool(np.any(col_scale_exp != 0))
    order_q = sorted(range(n_clusters), key=lambda k: (q_norms[k], k))

    dgam_h = np.zeros(n_params, dtype=np.float64)
    dgam_l = np.zeros(n_params, dtype=np.float64)

    # Three-step 106-bit Dekker double-double GLS refinement on location-free y_perp in orthonormal Q_X basis
    for _ in range(3):
        r_dd: List[Tuple[np.ndarray, np.ndarray]] = []
        for j in range(n_clusters):
            Qjh, Qjl = Q_blocks_dd[j]
            yph, ypl = yp_dd_blocks[j]
            Qbh, Qbl = _dd_matmul(Qjh, Qjl, dgam_h[:, None], dgam_l[:, None])
            rh, rl = _dd_sub(yph, ypl, Qbh[:, 0], Qbl[:, 0])
            r_dd.append((rh, rl))

        qy_h = np.zeros((n_params, 1), dtype=np.float64)
        qy_l = np.zeros((n_params, 1), dtype=np.float64)
        for k in order_q:
            wr_dd = _dd_matmul(Wh_dd[k][0], Wh_dd[k][1], r_dd[k][0][:, None], r_dd[k][1][:, None])
            qwr_dd = _dd_matmul(Q_dd[k][0].T, Q_dd[k][1].T, wr_dd[0], wr_dd[1])
            qy_h, qy_l = _dd_add(qy_h, qy_l, qwr_dd[0], qwr_dd[1])

        db_dd = _dd_matmul(Seq_ih[0], Seq_ih[1], qy_h, qy_l)
        if use_fast_exps:
            step_h = db_dd[0][:, 0] * di_p2
            step_l = db_dd[1][:, 0] * di_p2
        else:
            step_h = _ldexp_safe_array(db_dd[0][:, 0], -exps_p2)
            step_l = _ldexp_safe_array(db_dd[1][:, 0], -exps_p2)
        dgam_h, dgam_l = _dd_add(dgam_h, dgam_l, step_h, step_l)

    r_final_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    qy_list_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    for j in range(n_clusters):
        Qjh, Qjl = Q_blocks_dd[j]
        yph, ypl = yp_dd_blocks[j]
        Qbh, Qbl = _dd_matmul(Qjh, Qjl, dgam_h[:, None], dgam_l[:, None])
        rh, rl = _dd_sub(yph, ypl, Qbh[:, 0], Qbl[:, 0])
        r_final_dd.append((rh, rl))
        wr_dd = _dd_matmul(Wh_dd[j][0], Wh_dd[j][1], rh[:, None], rl[:, None])
        qy_list_dd.append(_dd_matmul(Q_dd[j][0].T, Q_dd[j][1].T, wr_dd[0], wr_dd[1]))

    e_blocks: List[np.ndarray] = []
    e_dd_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
    for j in range(n_clusters):
        qyo_h = np.zeros((n_params, 1), dtype=np.float64)
        qyo_l = np.zeros((n_params, 1), dtype=np.float64)
        for k in order_q:
            if k != j:
                qyo_h, qyo_l = _dd_add(qyo_h, qyo_l, qy_list_dd[k][0], qy_list_dd[k][1])
        t1_dd = _dd_matmul(H_comp_dd[j][0], H_comp_dd[j][1], r_final_dd[j][0][:, None], r_final_dd[j][1][:, None])
        t2_dd = _dd_matmul(
            Wih_dd[j][0], Wih_dd[j][1], *_dd_matmul(Q_dd[j][0], Q_dd[j][1], qyo_h, qyo_l)
        )
        eh, el = _dd_sub(t1_dd[0][:, 0], t1_dd[1][:, 0], t2_dd[0][:, 0], t2_dd[1][:, 0])
        e_dd_blocks.append((eh, el))
        e_blocks.append(eh + el)

    gam_hat_h, gam_hat_l = _dd_add(gam_ols_h, gam_ols_l, dgam_h, dgam_l)
    beta_eq_dd = _dd_matmul(R_inv_dd[0], R_inv_dd[1], gam_hat_h[:, None], gam_hat_l[:, None])
    M_eq_dd = _dd_sym(
        *_dd_matmul(*_dd_matmul(R_inv_dd[0], R_inv_dd[1], M_tilde_dd[0], M_tilde_dd[1]), R_inv_dd[0].T, R_inv_dd[1].T)
    )
    if not has_col_scale:
        beta_dd_out = (beta_eq_dd[0][:, 0], beta_eq_dd[1][:, 0])
        beta = beta_dd_out[0] + beta_dd_out[1]
        M_orig_dd = M_eq_dd
        M_bread_orig = 0.5 * ((M_eq_dd[0] + M_eq_dd[1]) + (M_eq_dd[0] + M_eq_dd[1]).T)
    else:
        beta_eq_f64 = (beta_eq_dd[0] + beta_eq_dd[1])[:, 0]
        beta = _ldexp_safe_array(beta_eq_f64, -col_scale_exp)
        beta_dd_out = (
            _ldexp_safe_array(beta_eq_dd[0][:, 0], -col_scale_exp),
            _ldexp_safe_array(beta_eq_dd[1][:, 0], -col_scale_exp),
        )
        M_eq_f64 = 0.5 * ((M_eq_dd[0] + M_eq_dd[1]) + (M_eq_dd[0] + M_eq_dd[1]).T)
        M_bread_orig = _ldexp_safe_mat_outer(M_eq_f64, -col_scale_exp, -col_scale_exp)
        M_orig_dd = (
            _ldexp_safe_mat_outer(M_eq_dd[0], -col_scale_exp, -col_scale_exp),
            _ldexp_safe_mat_outer(M_eq_dd[1], -col_scale_exp, -col_scale_exp),
        )

    # ISS-32 & ISS-36: Define y_ref_j strictly from whether 1_N lies in col(Q_X) = col(X) to machine precision
    eps_b64 = float(np.finfo(np.float64).eps)
    exact_unit_col = any(all(np.all(X_j[:, c_idx] == 1.0) for X_j in X_blocks) for c_idx in range(n_params))
    if exact_unit_col:
        has_exact_const = True
    else:
        q1_h = np.zeros((n_params, 1), dtype=np.float64)
        q1_l = np.zeros((n_params, 1), dtype=np.float64)
        for k in order_q:
            Qkh, Qkl = Q_blocks_dd[k]
            ones_k = np.ones((Qkh.shape[0], 1), dtype=np.float64)
            q1k = _dd_matmul(Qkh.T, Qkl.T, ones_k, np.zeros_like(ones_k))
            q1_h, q1_l = _dd_add(q1_h, q1_l, q1k[0], q1k[1])
        max_const_err = 0.0
        for j in range(n_clusters):
            Qjh, Qjl = Q_blocks_dd[j]
            qg_h, qg_l = _dd_matmul(Qjh, Qjl, q1_h, q1_l)
            err_h, err_l = _dd_sub(np.ones_like(qg_h), np.zeros_like(qg_l), qg_h, qg_l)
            err_j = float(np.max(np.abs(err_h + err_l)))
            if err_j > max_const_err:
                max_const_err = err_j
        has_exact_const = max_const_err <= (64.0 * eps_b64 * math.sqrt(float(n_params)))

    if has_exact_const:
        y_origin = float(y_blocks[0][0])
        v1_list: List[np.ndarray] = []
        vy_list: List[np.ndarray] = []
        v1_max = 0.0
        for j in range(n_clusters):
            m_j_c = int(y_blocks[j].shape[0])
            ones_c = np.ones((m_j_c, 1), dtype=np.float64)
            v1_dd = _dd_matmul(Wh_dd[j][0], Wh_dd[j][1], ones_c, np.zeros_like(ones_c))
            v1_f = (v1_dd[0] + v1_dd[1])[:, 0]
            if v1_f.size > 0:
                vm1 = float(np.max(np.abs(v1_f)))
                if vm1 > v1_max:
                    v1_max = vm1
            dy_h, dy_l = _dd_sub(y_blocks[j], np.zeros_like(y_blocks[j]), np.full(m_j_c, y_origin), np.zeros(m_j_c))
            vy_dd = _dd_matmul(Wh_dd[j][0], Wh_dd[j][1], dy_h[:, None], dy_l[:, None])
            vy_f = (vy_dd[0] + vy_dd[1])[:, 0]
            v1_list.append(v1_f)
            vy_list.append(vy_f)
        v1_exp = math.frexp(v1_max)[1] if (v1_max > 0.0 and math.isfinite(v1_max)) else 0
        v1_shift = 0 if (-240 <= v1_exp <= 240) else int(v1_exp)
        w_11_terms = []
        for j in range(n_clusters):
            v1_s = v1_list[j] if v1_shift == 0 else _ldexp_safe_array(v1_list[j], -v1_shift)
            w_11_terms.append((float(v1_s @ v1_s), j, float(v1_s @ vy_list[j])))
        w_11_terms.sort(key=lambda t: (t[0], t[1]))
        sum_1W1 = sum(t[0] for t in w_11_terms)
        sum_1Wy0 = sum(t[2] for t in w_11_terms)
        y_bar_delta = _ldexp_safe_scalar(sum_1Wy0 / sum_1W1, -v1_shift) if sum_1W1 > 0.0 else 0.0
        y_ref_blocks = [(y_j - y_origin) - y_bar_delta for y_j in y_blocks]
    else:
        y_ref_blocks = [y_j.copy() for y_j in y_blocks]

    return {
        "M_bread": M_bread_orig,
        "M_orig_dd": M_orig_dd,
        "M_tilde_dd": M_tilde_dd,
        "M_tilde_f64": base["M_bread"],
        "beta": beta,
        "beta_dd": beta_dd_out,
        "gamma_hat_dd": (gam_hat_h, gam_hat_l),
        "e_blocks": e_blocks,
        "e_dd_blocks": e_dd_blocks,
        "H_comp_blocks": base["H_comp_blocks"],
        "y_ref_blocks": y_ref_blocks,
        "y_perp_blocks": yp["y_perp_blocks"],
        "dd_cache": base,
        "qr": qr,
    }


def _eval_cr2_identity_err_dd(
    A_mat: np.ndarray,
    B_dd: Tuple[np.ndarray, np.ndarray],
    Phi_mat: np.ndarray,
    Phi_dd: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> float:
    z_a = np.zeros_like(A_mat)
    p_hi, p_lo = Phi_dd if Phi_dd is not None else (Phi_mat, np.zeros_like(Phi_mat))
    ab_hi, ab_lo = _dd_matmul(A_mat, z_a, B_dd[0], B_dd[1])
    aba_hi, aba_lo = _dd_matmul(ab_hi, ab_lo, A_mat.T, z_a)
    diff_hi, diff_lo = _dd_sub(aba_hi, aba_lo, p_hi, p_lo)
    return float(np.max(np.abs(diff_hi + diff_lo)))


def _polish_cr2_block_1ulp(
    A_base: np.ndarray,
    B_dd: Tuple[np.ndarray, np.ndarray],
    Phi_mat: np.ndarray,
    err_base: float,
    Phi_dd: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Deterministic symmetric 1-ULP binary64 rounding refinement when raw float64 rounding slightly exceeds 1e-12 (ISS-34)."""
    m = int(A_base.shape[0])
    z_a = np.zeros_like(A_base)
    p_hi, p_lo = Phi_dd if Phi_dd is not None else (Phi_mat, np.zeros_like(Phi_mat))
    ab_hi, ab_lo = _dd_matmul(A_base, z_a, B_dd[0], B_dd[1])
    aba_hi, aba_lo = _dd_matmul(ab_hi, ab_lo, A_base.T, z_a)
    e0_hi, e0_lo = _dd_sub(aba_hi, aba_lo, p_hi, p_lo)
    E0 = e0_hi + e0_lo
    B_f64 = B_dd[0] + B_dd[1]
    BA_T = B_f64 @ A_base.T

    best_A = A_base
    best_err = err_base

    if m <= 3:
        rr, cc = np.triu_indices(m)
        n_pairs = int(rr.size)
        patterns = np.array(list(product((-1, 0, 1), repeat=n_pairs)), dtype=np.int8)
        base_vals = A_base[rr, cc][None, :]
        lo_vals = np.nextafter(base_vals, -np.inf)
        hi_vals = np.nextafter(base_vals, np.inf)
        cand_vals = np.where(patterns < 0, lo_vals, np.where(patterns > 0, hi_vals, base_vals))
        cands = np.repeat(A_base[None, :, :], patterns.shape[0], axis=0)
        cands[:, rr, cc] = cand_vals
        cands[:, cc, rr] = cand_vals
        D = cands - A_base[None, :, :]
        cross = D @ BA_T[None, :, :]
        approx_res = E0[None, :, :] + cross + np.swapaxes(cross, 1, 2) + (D @ B_f64[None, :, :]) @ np.swapaxes(D, 1, 2)
        approx_errs = np.max(np.abs(approx_res), axis=(1, 2))
        top_order = np.argsort(approx_errs, kind="mergesort")[:8]
        for idx_c in top_order:
            cand_A = 0.5 * (cands[int(idx_c)] + cands[int(idx_c)].T)
            if float(np.min(np.linalg.eigvalsh(cand_A))) <= 0.0:
                continue
            exact_err = _eval_cr2_identity_err_dd(cand_A, B_dd, Phi_mat, Phi_dd=Phi_dd)
            if exact_err < best_err:
                best_err = exact_err
                best_A = cand_A
        return best_A

    # Coordinate-wise symmetric 1-ULP polish for m >= 4
    cur_A = A_base.copy()
    for _ in range(3):
        improved = False
        for r_i in range(m):
            for c_i in range(r_i, m):
                v0 = float(cur_A[r_i, c_i])
                for v_step in (float(np.nextafter(v0, -np.inf)), float(np.nextafter(v0, np.inf))):
                    cand_A = cur_A.copy()
                    cand_A[r_i, c_i] = v_step
                    cand_A[c_i, r_i] = v_step
                    cand_err = _eval_cr2_identity_err_dd(cand_A, B_dd, Phi_mat, Phi_dd=Phi_dd)
                    if cand_err < best_err and float(np.min(np.linalg.eigvalsh(cand_A))) > 0.0:
                        best_err = cand_err
                        best_A = cand_A
                        cur_A = cand_A
                        improved = True
        if not improved:
            break
    return best_A


def _compute_cr2_adjustment_whitened(
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    Phi_blocks: Sequence[np.ndarray],
    Phi_half_blocks: Sequence[np.ndarray],
    Phi_inv_half_blocks: Sequence[np.ndarray],
    M_bread: np.ndarray,
    H_comp_blocks: Sequence[np.ndarray],
    dd_cache: Optional[Dict[str, Any]] = None,
    Q_blocks_dd: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    W_dd_blocks: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    out_a_dd_list: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    Phi_dd_blocks: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    Phi_spectrum_dd_blocks: Optional[
        Sequence[
            Tuple[
                Tuple[np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray],
                Tuple[np.ndarray, np.ndarray],
            ]
        ]
    ] = None,
    R_dd: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    col_scale_exp: Optional[np.ndarray] = None,
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    np.ndarray,
    np.ndarray,
    List[np.ndarray],
    List[Tuple[np.ndarray, np.ndarray]],
]:
    """Construct symmetric Pustejovsky-Tipton CR2 matrices A_j in 106-bit double-double precision (ISS-34, ISS-39, ISS-49)."""
    del Phi_half_blocks, Phi_inv_half_blocks, M_bread, H_comp_blocks
    n_clusters = len(X_blocks)
    n_params = X_blocks[0].shape[1]
    if Q_blocks_dd is None:
        Q_blocks_dd = _dd_qr_reparam(X_blocks)["Q_blocks_dd"]
    aux = _compute_dd_projectors_and_b_blocks(
        X_blocks,
        W_blocks,
        Phi_blocks,
        proj_cache=dd_cache,
        Q_blocks_dd=Q_blocks_dd,
        W_dd_blocks=W_dd_blocks,
        Phi_dd_blocks=Phi_dd_blocks,
        Phi_spectrum_dd_blocks=Phi_spectrum_dd_blocks,
    )
    structural_ranks = aux["structural_ranks"]
    B_dd_list = aux["B_dd_list"]
    Ph_dd = aux["Ph_dd"]
    Pih_dd = aux["Pih_dd"]
    Uphi_dd = aux["Uphi_dd"]
    lam_phi_dd = aux["lam_phi_dd"]
    H_comp_dd = aux["H_comp_dd"]

    B_blocks: List[np.ndarray] = []
    A_blocks: List[np.ndarray] = []
    G_score_own_blocks: List[np.ndarray] = []
    G_tilde_score_own_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
    num_ranks = np.zeros(n_clusters, dtype=np.int64)

    for j in range(n_clusters):
        X_j = X_blocks[j]
        Qjh, Qjl = Q_blocks_dd[j]
        W_j = W_blocks[j]
        Wjh, Wjl = W_dd_blocks[j] if W_dd_blocks is not None else (W_j, np.zeros_like(W_j))
        m_j = X_j.shape[0]
        Bj_hi, Bj_lo = B_dd_list[j]
        B_f64 = 0.5 * ((Bj_hi + Bj_lo) + (Bj_hi + Bj_lo).T)
        B_blocks.append(B_f64)

        r_struct = int(structural_ranks[j])
        if r_struct == 0:
            num_ranks[j] = 0
            z_mm = np.zeros((m_j, m_j), dtype=np.float64)
            A_blocks.append(z_mm)
            if out_a_dd_list is not None:
                out_a_dd_list.append((z_mm, z_mm.copy()))
            G_score_own_blocks.append(np.zeros((n_params, m_j), dtype=np.float64))
            G_tilde_score_own_blocks.append(
                (np.zeros((n_params, m_j), dtype=np.float64), np.zeros((n_params, m_j), dtype=np.float64))
            )
            continue

        Bt_dd = _dd_sym(*_dd_matmul(*_dd_matmul(Pih_dd[j][0], Pih_dd[j][1], Bj_hi, Bj_lo), Pih_dd[j][0], Pih_dd[j][1]))
        bt_ev_h, bt_ev_l, bt_Uh, bt_Ul = _dd_eigh_sym(Bt_dd[0], Bt_dd[1])
        s1 = math.sqrt(max(0.0, float(bt_ev_h[0] + bt_ev_l[0])))
        keep_idx: List[int] = []
        for a in range(r_struct):
            val_a = float(bt_ev_h[a] + bt_ev_l[a])
            sa = math.sqrt(max(0.0, val_a))
            if val_a > 0.0 and sa > 1e-28 * max(1e-120, s1):
                keep_idx.append(a)

        r_num = len(keep_idx)
        if r_num == 0:
            num_ranks[j] = 0
            z_mm = np.zeros((m_j, m_j), dtype=np.float64)
            A_blocks.append(z_mm)
            if out_a_dd_list is not None:
                out_a_dd_list.append((z_mm, z_mm.copy()))
            G_score_own_blocks.append(np.zeros((n_params, m_j), dtype=np.float64))
            G_tilde_score_own_blocks.append(
                (np.zeros((n_params, m_j), dtype=np.float64), np.zeros((n_params, m_j), dtype=np.float64))
            )
            continue

        rt_h = np.zeros(r_num, dtype=np.float64)
        rt_l = np.zeros(r_num, dtype=np.float64)
        for idx_a, a in enumerate(keep_idx):
            rt_h[idx_a], rt_l[idx_a] = _dd_sqrt_scalar(float(bt_ev_h[a]), float(bt_ev_l[a]))
        Ft_dd = _dd_mul(bt_Uh[:, keep_idx], bt_Ul[:, keep_idx], rt_h[None, :], rt_l[None, :])

        # Map into U_phi eigenbasis so multiscale correlated Phi_j keeps separated column scales (ISS-01 + ISS-34)
        WF_dd = _dd_matmul(Uphi_dd[j][0].T, Uphi_dd[j][1].T, Ft_dd[0], Ft_dd[1])
        G_in_dd = _dd_mul(WF_dd[0].T, WF_dd[1].T, lam_phi_dd[j][0][None, :], lam_phi_dd[j][1][None, :])
        Jz_h, Jz_l, sz_h, sz_l = _dd_col_jacobi(G_in_dd[0], G_in_dd[1])

        pos_idx = [a for a in range(r_num) if float(sz_h[a] + sz_l[a]) > 0.0]
        actual_rank = len(pos_idx)
        num_ranks[j] = actual_rank
        if actual_rank == 0:
            z_mm = np.zeros((m_j, m_j), dtype=np.float64)
            A_blocks.append(z_mm)
            if out_a_dd_list is not None:
                out_a_dd_list.append((z_mm, z_mm.copy()))
            G_score_own_blocks.append(np.zeros((n_params, m_j), dtype=np.float64))
            G_tilde_score_own_blocks.append(
                (np.zeros((n_params, m_j), dtype=np.float64), np.zeros((n_params, m_j), dtype=np.float64))
            )
            continue

        inv_sz_h = np.zeros(actual_rank, dtype=np.float64)
        inv_sz_l = np.zeros(actual_rank, dtype=np.float64)
        for idx_a, a in enumerate(pos_idx):
            inv_sz_h[idx_a], inv_sz_l[idx_a] = _dd_div(1.0, 0.0, float(sz_h[a]), float(sz_l[a]))
        Uz_dd = _dd_matmul(Uphi_dd[j][0], Uphi_dd[j][1], Jz_h[:, pos_idx], Jz_l[:, pos_idx])
        Cih_dd = _dd_sym(
            *_dd_matmul(
                *_dd_mul(Uz_dd[0], Uz_dd[1], inv_sz_h[None, :], inv_sz_l[None, :]),
                Uz_dd[0].T,
                Uz_dd[1].T,
            )
        )
        Aj_dd = _dd_sym(*_dd_matmul(*_dd_matmul(Ph_dd[j][0], Ph_dd[j][1], Cih_dd[0], Cih_dd[1]), Ph_dd[j][0], Ph_dd[j][1]))
        A_j = 0.5 * ((Aj_dd[0] + Aj_dd[1]) + (Aj_dd[0] + Aj_dd[1]).T)
        phi_dd_j = Phi_dd_blocks[j] if Phi_dd_blocks is not None else None
        if actual_rank == m_j and r_struct == m_j:
            raw_err_j = _eval_cr2_identity_err_dd(A_j, B_dd_list[j], Phi_blocks[j], Phi_dd=phi_dd_j)
            if 1e-12 < raw_err_j <= 1e-6:
                A_j = _polish_cr2_block_1ulp(A_j, B_dd_list[j], Phi_blocks[j], raw_err_j, Phi_dd=phi_dd_j)
        A_blocks.append(A_j)
        if out_a_dd_list is not None:
            out_a_dd_list.append(Aj_dd)

        wa_dd = _dd_matmul(Wjh, Wjl, Aj_dd[0], Aj_dd[1])
        wah_dd = _dd_matmul(wa_dd[0], wa_dd[1], H_comp_dd[j][0], H_comp_dd[j][1])
        wahp_dd = _dd_matmul(wah_dd[0], wah_dd[1], Ph_dd[j][0], Ph_dd[j][1])

        gt_own_dd = _dd_matmul(Qjh.T, Qjl.T, wahp_dd[0], wahp_dd[1])
        G_tilde_score_own_blocks.append(gt_own_dd)

        if R_dd is not None and col_scale_exp is not None and np.any(col_scale_exp != 0):
            g_eq_dd = _dd_matmul(R_dd[0].T, R_dd[1].T, gt_own_dd[0], gt_own_dd[1])
            G_score_own_blocks.append(_ldexp_safe_array(g_eq_dd[0] + g_eq_dd[1], col_scale_exp[:, None]))
        else:
            g_own_dd = _dd_matmul(X_j.T, np.zeros_like(X_j.T), wahp_dd[0], wahp_dd[1])
            G_score_own_blocks.append(g_own_dd[0] + g_own_dd[1])

    return B_blocks, A_blocks, num_ranks, structural_ranks, G_score_own_blocks, G_tilde_score_own_blocks


def fit_cr2meta(
    y: Sequence[float],
    v: Optional[Sequence[float]] = None,
    cluster: Sequence[Any] = (),
    X: Optional[np.ndarray] = None,
    model: str = "CHE",
    rho: Optional[float] = 0.6,
    add_intercept: bool = False,
    coef_names: Optional[Sequence[str]] = None,
    sigma_list: Optional[Union[Sequence[np.ndarray], Mapping[Any, np.ndarray]]] = None,
    weights_list: Optional[Sequence[np.ndarray]] = None,
    tau2_fixed: Optional[float] = None,
    omega2_fixed: Optional[float] = None,
    ci_level: float = 0.95,
    reml_max_iter: int = 150,
    reml_tol: float = 1e-13,
    reml_grad_tol: float = 1e-10,
) -> CR2MetaResult:
    """Fit CHE, CE, or HE working-model meta-regression with exact CR0, CR1, and CR2 inference."""
    from .inference import evaluate_single_contrast_inference

    if not isinstance(model, str):
        raise ValueError("Working model 'model' must be a string ('CHE', 'CE', or 'HE').")
    model_upper = model.strip().upper()
    if model_upper not in ("CHE", "CE", "HE"):
        raise ValueError(f"Unsupported working model '{model}'; choose from 'CHE', 'CE', or 'HE'.")
    ci_level_val = _validate_ci_level(ci_level, "ci_level")

    has_custom_sigma = sigma_list is not None
    requested_rho: Optional[float]
    if rho is None:
        if not has_custom_sigma and model_upper != "HE":
            raise ValueError("Working correlation 'rho' cannot be None unless explicit 'sigma_list' is supplied or model='HE'.")
        requested_rho = None
        rho_for_partition = 0.0
    else:
        if isinstance(rho, bool) or not isinstance(rho, (int, float, np.number)) or not math.isfinite(float(rho)):
            raise ValueError("Working correlation 'rho' must be a finite numeric scalar.")
        rho_float = float(rho)
        if not (-1.0 < rho_float < 1.0):
            raise ValueError(f"Working correlation 'rho'={rho_float} must satisfy -1 < rho < 1.")
        requested_rho = rho_float
        rho_for_partition = 0.0 if model_upper == "HE" else rho_float

    t_fix = _validate_fixed_variance(tau2_fixed, "tau2_fixed")
    w_fix = _validate_fixed_variance(omega2_fixed, "omega2_fixed")
    if model_upper == "CE" and w_fix is not None and w_fix > 0.0:
        raise ValueError("Correlated Effects ('CE') fixes omega^2 = 0; positive 'omega2_fixed' is unsupported.")

    # ISS-43 & ISS-47: HE enforces rho = 0.0; CHE/CE with explicit sigma_list have no applicable scalar rho (rho = None)
    if model_upper == "HE":
        reported_rho: Optional[float] = 0.0
    elif has_custom_sigma:
        reported_rho = None
    else:
        assert requested_rho is not None
        reported_rho = requested_rho

    blocks, X_full, names = _partition_clusters(
        y=y,
        v=v,
        cluster=cluster,
        X=X,
        add_intercept=add_intercept,
        coef_names=coef_names,
        rho=rho_for_partition,
        sigma_list=sigma_list,
        model_upper=model_upper,
    )
    n_obs, n_params = X_full.shape
    n_clusters = len(blocks)

    reml_loglik: Optional[float] = None
    converged = True
    reml_iters = 0
    reml_proj_score: Optional[float] = None
    reml_raw_score: Optional[float] = None
    reml_gtol_out: Optional[float] = None

    if model_upper == "CHE":
        raw_sc_out: List[float] = []
        tau2, omega2, reml_loglik, converged, reml_iters, reml_proj_score = estimate_che_reml(
            blocks=blocks,
            max_iter=reml_max_iter,
            tol=reml_tol,
            grad_tol=reml_grad_tol,
            tau2_fixed=t_fix,
            omega2_fixed=w_fix,
            _out_raw_score=raw_sc_out,
        )
        reml_raw_score = raw_sc_out[0] if raw_sc_out else None
        reml_gtol_out = float(reml_grad_tol)
    elif model_upper == "CE":
        tau2 = float(t_fix) if t_fix is not None else estimate_ce_mom(blocks, n_params)
        omega2 = 0.0
    else:  # HE
        tau2, omega2 = estimate_he_mom(
            blocks=blocks,
            n_obs=n_obs,
            n_params=n_params,
            tau2_fixed=t_fix,
            omega2_fixed=w_fix,
        )

    Phi_blocks: List[np.ndarray] = []
    Phi_dd_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
    Phi_spectrum_dd_blocks: List[
        Tuple[
            Tuple[np.ndarray, np.ndarray],
            Tuple[np.ndarray, np.ndarray],
            Tuple[np.ndarray, np.ndarray],
            Tuple[np.ndarray, np.ndarray],
        ]
    ] = []
    Phi_half_blocks: List[np.ndarray] = []
    Phi_inv_half_blocks: List[np.ndarray] = []
    Ph_dd_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
    W_blocks: List[np.ndarray] = []
    W_dd_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
    W_roots_dd: List[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = []
    X_blocks: List[np.ndarray] = []
    y_blocks: List[np.ndarray] = []

    if weights_list is not None and len(weights_list) != n_clusters:
        raise ValueError(f"Length of 'weights_list' ({len(weights_list)}) must equal J={n_clusters}.")

    for j_idx, blk in enumerate(blocks):
        m_j = blk.m_j
        if model_upper == "HE":
            base_sig_j = np.diag(blk.v_j)
            w_comp_j = omega2
        elif model_upper == "CE":
            base_sig_j = blk.Sigma_j
            w_comp_j = 0.0
        else:
            base_sig_j = blk.Sigma_j
            w_comp_j = omega2

        phi_dd_j, ph_dd_j, pih_dd_j, uphi_dd_j, lam_dd_j = _dd_cov_block_roots(
            base_sig_j,
            w_comp_j,
            tau2,
            v_j=blk.v_j if (blk.rho_sampling is not None and model_upper != "HE") else None,
            rho_val=blk.rho_sampling if (blk.rho_sampling is not None and model_upper != "HE") else None,
        )
        Phi_j = 0.5 * ((phi_dd_j[0] + phi_dd_j[1]) + (phi_dd_j[0] + phi_dd_j[1]).T)
        Phi_half_j = 0.5 * ((ph_dd_j[0] + ph_dd_j[1]) + (ph_dd_j[0] + ph_dd_j[1]).T)
        Phi_inv_half_j = 0.5 * ((pih_dd_j[0] + pih_dd_j[1]) + (pih_dd_j[0] + pih_dd_j[1]).T)
        Phi_dd_blocks.append(phi_dd_j)
        Phi_spectrum_dd_blocks.append((ph_dd_j, pih_dd_j, uphi_dd_j, lam_dd_j))
        Ph_dd_blocks.append(ph_dd_j)

        if weights_list is not None:
            W_j = _validate_spd_matrix(weights_list[j_idx], m_j, f"Custom weight W_j for cluster '{blk.cluster_id}'")
            W_dd_j = (W_j, np.zeros_like(W_j))
            wh_j, wih_j, _, _ = _dd_spd_roots_and_spectrum(W_j)
            W_roots_dd.append((wh_j, wih_j))
        elif model_upper == "CE":
            v_bar = float(np.mean(blk.v_j))
            eye_m = np.eye(m_j, dtype=np.float64)
            denom_ce = float(m_j) * (v_bar + tau2)
            w_sc_h, w_sc_l = _dd_div(1.0, 0.0, denom_ce, 0.0)
            wh_sc_h, wh_sc_l = _dd_sqrt_scalar(w_sc_h, w_sc_l)
            wih_sc_h, wih_sc_l = _dd_sqrt_scalar(denom_ce, 0.0)
            W_j = (w_sc_h + w_sc_l) * eye_m
            W_dd_j = (w_sc_h * eye_m, w_sc_l * eye_m)
            W_roots_dd.append(((wh_sc_h * eye_m, wh_sc_l * eye_m), (wih_sc_h * eye_m, wih_sc_l * eye_m)))
        else:
            W_dd_j = _dd_sym(*_dd_matmul(pih_dd_j[0], pih_dd_j[1], pih_dd_j[0], pih_dd_j[1]))
            W_j = 0.5 * ((W_dd_j[0] + W_dd_j[1]) + (W_dd_j[0] + W_dd_j[1]).T)
            if not np.all(np.isfinite(W_j)):
                raise ValueError(
                    f"Working precision matrix W_j for cluster '{blk.cluster_id}' overflowed IEEE-754 binary64."
                )
            W_roots_dd.append((pih_dd_j, ph_dd_j))

        Phi_blocks.append(Phi_j)
        Phi_half_blocks.append(Phi_half_j)
        Phi_inv_half_blocks.append(Phi_inv_half_j)
        W_blocks.append(W_j)
        W_dd_blocks.append(W_dd_j)
        X_blocks.append(blk.X_j)
        y_blocks.append(blk.y_j)

    gls = _compute_gls_and_projectors(X_blocks, y_blocks, W_blocks, W_roots_dd=W_roots_dd)
    M_bread = gls["M_bread"]
    M_tilde_dd = gls["M_tilde_dd"]
    M_tilde_f64 = gls["M_tilde_f64"]
    beta = gls["beta"]
    gamma_hat_dd = gls["gamma_hat_dd"]
    e_blocks = gls["e_blocks"]
    e_dd_blocks = gls["e_dd_blocks"]
    H_comp_blocks = gls["H_comp_blocks"]
    y_ref_blocks = gls["y_ref_blocks"]
    y_perp_blocks = gls["y_perp_blocks"]
    dd_cache = gls["dd_cache"]
    qr_x = gls["qr"]
    Q_blocks_dd = qr_x["Q_blocks_dd"]
    Q_f64_blocks = qr_x["Q_f64_blocks"]
    R_dd = qr_x["R_dd"]
    R_inv_dd = qr_x["R_inv_dd"]
    col_scale_exp = qr_x.get("col_scale_exp", np.zeros(n_params, dtype=np.int64))
    has_col_scale = bool(np.any(col_scale_exp != 0))

    id_flags = _variance_component_identifiability(Q_blocks_dd, model_upper, t_fix, w_fix)

    # Order-invariant 106-bit accumulation of K_tilde_phi in Q_X basis & exact back-transformation (ISS-41, ISS-72)
    ft_dd_list: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx_k in range(n_clusters):
        Qkh, Qkl = Q_blocks_dd[idx_k]
        Wkh, Wkl = W_dd_blocks[idx_k]
        Phkh, Phkl = Ph_dd_blocks[idx_k]
        qw_dd = _dd_matmul(Qkh.T, Qkl.T, Wkh, Wkl)
        f_dd = _dd_matmul(qw_dd[0], qw_dd[1], Phkh, Phkl)
        ft_dd_list.append(f_dd)
    ft_norms = _common_scaled_sq_norms([f_dd[0] for f_dd in ft_dd_list])
    f_order = sorted(range(n_clusters), key=lambda k: (ft_norms[k], k))
    Kt_h = np.zeros((n_params, n_params), dtype=np.float64)
    Kt_l = np.zeros((n_params, n_params), dtype=np.float64)
    for k in f_order:
        Fkh, Fkl = ft_dd_list[k]
        Kt_h, Kt_l = _dd_add(Kt_h, Kt_l, *_dd_matmul(Fkh, Fkl, Fkh.T, Fkl.T))
    Kt_dd = _dd_sym(Kt_h, Kt_l)
    K_tilde_f64 = 0.5 * ((Kt_dd[0] + Kt_dd[1]) + (Kt_dd[0] + Kt_dd[1]).T)

    Vmod_tilde_dd = _dd_sym(
        *_dd_matmul(*_dd_matmul(M_tilde_dd[0], M_tilde_dd[1], Kt_dd[0], Kt_dd[1]), M_tilde_dd[0], M_tilde_dd[1])
    )
    vcov_model_tilde_f64 = 0.5 * ((Vmod_tilde_dd[0] + Vmod_tilde_dd[1]) + (Vmod_tilde_dd[0] + Vmod_tilde_dd[1]).T)

    K_eq_dd = _dd_sym(*_dd_matmul(*_dd_matmul(R_dd[0].T, R_dd[1].T, Kt_dd[0], Kt_dd[1]), R_dd[0], R_dd[1]))
    K_eq_f64 = 0.5 * ((K_eq_dd[0] + K_eq_dd[1]) + (K_eq_dd[0] + K_eq_dd[1]).T)
    K_phi = K_eq_f64 if not has_col_scale else _ldexp_safe_mat_outer(K_eq_f64, col_scale_exp, col_scale_exp)

    Vmod_eq_dd = _dd_sym(
        *_dd_matmul(
            *_dd_matmul(R_inv_dd[0], R_inv_dd[1], Vmod_tilde_dd[0], Vmod_tilde_dd[1]),
            R_inv_dd[0].T,
            R_inv_dd[1].T,
        )
    )
    Vmod_eq_f64 = 0.5 * ((Vmod_eq_dd[0] + Vmod_eq_dd[1]) + (Vmod_eq_dd[0] + Vmod_eq_dd[1]).T)
    vcov_model = Vmod_eq_f64 if not has_col_scale else _ldexp_safe_mat_outer(Vmod_eq_f64, -col_scale_exp, -col_scale_exp)

    A_cr2_dd_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
    (
        B_blocks,
        A_cr2_blocks,
        cluster_ranks,
        cluster_structural_ranks,
        G_score_own_blocks,
        G_tilde_score_own_dd_blocks,
    ) = _compute_cr2_adjustment_whitened(
        X_blocks=X_blocks,
        W_blocks=W_blocks,
        Phi_blocks=Phi_blocks,
        Phi_half_blocks=Phi_half_blocks,
        Phi_inv_half_blocks=Phi_inv_half_blocks,
        M_bread=M_bread,
        H_comp_blocks=H_comp_blocks,
        dd_cache=dd_cache,
        Q_blocks_dd=Q_blocks_dd,
        W_dd_blocks=W_dd_blocks,
        out_a_dd_list=A_cr2_dd_blocks,
        Phi_dd_blocks=Phi_dd_blocks,
        Phi_spectrum_dd_blocks=Phi_spectrum_dd_blocks,
        R_dd=R_dd,
        col_scale_exp=col_scale_exp,
    )

    s0_dd_list: List[Tuple[np.ndarray, np.ndarray]] = []
    s2_dd_list: List[Tuple[np.ndarray, np.ndarray]] = []
    s0_f_list: List[np.ndarray] = []
    s2_f_list: List[np.ndarray] = []
    for idx_j in range(n_clusters):
        Qjh, Qjl = Q_blocks_dd[idx_j]
        Wjh, Wjl = W_dd_blocks[idx_j]
        Ajh, Ajl = A_cr2_dd_blocks[idx_j]
        eh_j, el_j = e_dd_blocks[idx_j]
        we0_dd = _dd_matmul(Wjh, Wjl, eh_j[:, None], el_j[:, None])
        s0_dd = _dd_matmul(Qjh.T, Qjl.T, we0_dd[0], we0_dd[1])
        s0_dd_list.append(s0_dd)
        s0_f_list.append((s0_dd[0] + s0_dd[1])[:, 0])

        ae_dd = _dd_matmul(Ajh, Ajl, eh_j[:, None], el_j[:, None])
        wae_dd = _dd_matmul(Wjh, Wjl, ae_dd[0], ae_dd[1])
        s2_dd = _dd_matmul(Qjh.T, Qjl.T, wae_dd[0], wae_dd[1])
        s2_dd_list.append(s2_dd)
        s2_f_list.append((s2_dd[0] + s2_dd[1])[:, 0])

    s0_norms = _common_scaled_sq_norms(s0_f_list)
    s2_norms = _common_scaled_sq_norms(s2_f_list)
    s0_order = sorted(range(n_clusters), key=lambda k: (s0_norms[k], k))
    s2_order = sorted(range(n_clusters), key=lambda k: (s2_norms[k], k))

    meat0_h = np.zeros((n_params, n_params), dtype=np.float64)
    meat0_l = np.zeros((n_params, n_params), dtype=np.float64)
    for k in s0_order:
        s0h, s0l = s0_dd_list[k]
        meat0_h, meat0_l = _dd_add(meat0_h, meat0_l, *_dd_matmul(s0h, s0l, s0h.T, s0l.T))
    meat2_h = np.zeros((n_params, n_params), dtype=np.float64)
    meat2_l = np.zeros((n_params, n_params), dtype=np.float64)
    for k in s2_order:
        s2h, s2l = s2_dd_list[k]
        meat2_h, meat2_l = _dd_add(meat2_h, meat2_l, *_dd_matmul(s2h, s2l, s2h.T, s2l.T))

    Vcr0_tilde_dd = _dd_sym(
        *_dd_matmul(*_dd_matmul(M_tilde_dd[0], M_tilde_dd[1], meat0_h, meat0_l), M_tilde_dd[0], M_tilde_dd[1])
    )
    Vcr2_tilde_dd = _dd_sym(
        *_dd_matmul(*_dd_matmul(M_tilde_dd[0], M_tilde_dd[1], meat2_h, meat2_l), M_tilde_dd[0], M_tilde_dd[1])
    )
    vcov_cr2_tilde_f64 = 0.5 * ((Vcr2_tilde_dd[0] + Vcr2_tilde_dd[1]) + (Vcr2_tilde_dd[0] + Vcr2_tilde_dd[1]).T)

    Vcr0_eq_dd = _dd_sym(
        *_dd_matmul(
            *_dd_matmul(R_inv_dd[0], R_inv_dd[1], Vcr0_tilde_dd[0], Vcr0_tilde_dd[1]),
            R_inv_dd[0].T,
            R_inv_dd[1].T,
        )
    )
    Vcr0_eq_f64 = 0.5 * ((Vcr0_eq_dd[0] + Vcr0_eq_dd[1]) + (Vcr0_eq_dd[0] + Vcr0_eq_dd[1]).T)
    scale_cr1 = float(n_clusters) / float(n_clusters - 1)
    cr1p_available = n_clusters > n_params
    scale_cr1p = (float(n_clusters) / float(n_clusters - n_params)) if cr1p_available else float("nan")
    scale_cr1s = (float(n_clusters) * float(n_obs - 1)) / (float(n_clusters - 1) * float(n_obs - n_params))

    Vcr2_eq_dd = _dd_sym(
        *_dd_matmul(
            *_dd_matmul(R_inv_dd[0], R_inv_dd[1], Vcr2_tilde_dd[0], Vcr2_tilde_dd[1]),
            R_inv_dd[0].T,
            R_inv_dd[1].T,
        )
    )
    Vcr2_eq_f64 = 0.5 * ((Vcr2_eq_dd[0] + Vcr2_eq_dd[1]) + (Vcr2_eq_dd[0] + Vcr2_eq_dd[1]).T)

    if not has_col_scale:
        vcov_cr0 = Vcr0_eq_f64
        vcov_cr1 = scale_cr1 * vcov_cr0
        if cr1p_available:
            vcov_cr1p = scale_cr1p * vcov_cr0
        else:
            vcov_cr1p = np.full((n_params, n_params), np.nan, dtype=np.float64)
        vcov_cr1s = scale_cr1s * vcov_cr0
        vcov_cr2 = Vcr2_eq_f64
    else:
        vcov_cr0 = _ldexp_safe_mat_outer(Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
        vcov_cr1 = _ldexp_safe_mat_outer(scale_cr1 * Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
        if cr1p_available:
            vcov_cr1p = _ldexp_safe_mat_outer(scale_cr1p * Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
        else:
            vcov_cr1p = np.full((n_params, n_params), np.nan, dtype=np.float64)
        vcov_cr1s = _ldexp_safe_mat_outer(scale_cr1s * Vcr0_eq_f64, -col_scale_exp, -col_scale_exp)
        vcov_cr2 = _ldexp_safe_mat_outer(Vcr2_eq_f64, -col_scale_exp, -col_scale_exp)

    reparam_cache: Dict[str, Any] = {
        "Q_blocks_dd": Q_blocks_dd,
        "Q_f64_blocks": Q_f64_blocks,
        "R_dd": R_dd,
        "R_inv_dd": R_inv_dd,
        "col_scale_exp": col_scale_exp,
        "gamma_hat_dd": gamma_hat_dd,
        "M_tilde_dd": M_tilde_dd,
        "M_tilde_f64": M_tilde_f64,
        "K_tilde_dd": Kt_dd,
        "K_tilde_f64": K_tilde_f64,
        "F_tilde_dd": ft_dd_list,
        "Vmod_tilde_dd": Vmod_tilde_dd,
        "vcov_model_tilde_f64": vcov_model_tilde_f64,
        "vcov_cr2_tilde_f64": vcov_cr2_tilde_f64,
        "G_tilde_score_own_dd_blocks": G_tilde_score_own_dd_blocks,
        "Ph_f64_blocks": Phi_half_blocks,
        "Ph_dd_blocks": Ph_dd_blocks,
        "Phi_dd_blocks": Phi_dd_blocks,
        "Phi_spectrum_dd_blocks": Phi_spectrum_dd_blocks,
        "W_dd_blocks": W_dd_blocks,
        "W_roots_dd": W_roots_dd,
        "A_cr2_dd_blocks": A_cr2_dd_blocks,
        "e_dd_blocks": e_dd_blocks,
        "y_perp_blocks": y_perp_blocks,
        "unfixed_collinear_ridge": bool(
            model_upper in ("CHE", "HE")
            and id_flags["d1_collinear_d2"]
            and id_flags["total_heterogeneity_identifiable"]
            and t_fix is None
            and w_fix is None
            and max(b.m_j for b in blocks) > 1
            and (tau2 + omega2) > 0.0
        ),
        "orig_v_grouped": np.concatenate([b.v_j for b in blocks]) if not has_custom_sigma else None,
        "orig_sigma_list": [b.Sigma_j for b in blocks] if has_custom_sigma else None,
        "orig_weights_list": [W_blocks[i] for i in range(n_clusters)] if weights_list is not None else None,
        "ridge_companion_fits": [],
    }

    # ISS-63: Build non-recursive fixed-variance companion fits spanning any unfixed flat heterogeneity ridge
    # (c > 0 collinear segment {c * tau^2 + omega^2 = gamma} or c == 0 unidentifiable tau^2 ray) on multi-obs designs
    max_m_obs = max(b.m_j for b in blocks)
    companion_specs: List[Tuple[Optional[float], Optional[float]]] = []
    if (
        model_upper in ("CHE", "HE")
        and id_flags["d1_collinear_d2"]
        and t_fix is None
        and w_fix is None
        and max_m_obs > 1
    ):
        c_rat = float(id_flags["c_ratio"])
        gamma_ridge = c_rat * float(tau2) + float(omega2)
        if c_rat > 0.0 and gamma_ridge > 0.0:
            alt_t2 = 0.0 if (c_rat * float(tau2) >= 0.5 * gamma_ridge) else (gamma_ridge / c_rat)
            alt_w2 = max(0.0, gamma_ridge - c_rat * alt_t2)
            mid_t2 = 0.5 * gamma_ridge / c_rat
            mid_w2 = 0.5 * gamma_ridge
            companion_specs.append((alt_t2, alt_w2))
            companion_specs.append((mid_t2, mid_w2))
    elif id_flags["d1_zero"] and t_fix is None and max_m_obs > 1:
        v_ray = max(1e-6, _geometric_variance_scale(blocks))
        if model_upper == "CE":
            companion_specs.append((v_ray, None))
        else:
            companion_specs.append((v_ray, float(omega2)))

    if companion_specs:
        y_cat = np.concatenate(y_blocks)
        X_cat = np.vstack(X_blocks)
        cl_cat: List[Any] = []
        for blk in blocks:
            cl_cat.extend([blk.cluster_id] * int(blk.m_j))
        v_cat = reparam_cache["orig_v_grouped"]
        sig_cat = reparam_cache["orig_sigma_list"]
        w_cat = reparam_cache["orig_weights_list"]
        rho_comp = requested_rho if has_custom_sigma else reported_rho
        ridge_companions: List[CR2MetaResult] = []
        for ct2, cw2 in companion_specs:
            ridge_companions.append(
                fit_cr2meta(
                    y=y_cat,
                    v=v_cat,
                    cluster=cl_cat,
                    X=X_cat,
                    model=model_upper,
                    rho=rho_comp,
                    add_intercept=False,
                    coef_names=names,
                    sigma_list=sig_cat,
                    weights_list=w_cat,
                    tau2_fixed=ct2,
                    omega2_fixed=cw2,
                    ci_level=ci_level_val,
                )
            )
        reparam_cache["ridge_companion_fits"] = ridge_companions

    if not has_col_scale:
        se_cr1 = np.sqrt(np.maximum(0.0, np.diag(vcov_cr1)))
        se_cr0 = np.sqrt(np.maximum(0.0, np.diag(vcov_cr0)))
        se_model = np.sqrt(np.maximum(0.0, np.diag(vcov_model)))
    else:
        se_cr0_eq = np.sqrt(np.maximum(0.0, np.diag(Vcr0_eq_f64)))
        se_cr0 = _ldexp_safe_array(se_cr0_eq, -col_scale_exp)
        se_cr1 = _ldexp_safe_array(math.sqrt(scale_cr1) * se_cr0_eq, -col_scale_exp)
        se_model = _ldexp_safe_array(np.sqrt(np.maximum(0.0, np.diag(Vmod_eq_f64))), -col_scale_exp)

    se_cr2 = np.full(n_params, np.nan, dtype=np.float64)
    t_cr2 = np.full(n_params, np.nan, dtype=np.float64)
    df_satt = np.full(n_params, np.nan, dtype=np.float64)
    p_cr2 = np.full(n_params, np.nan, dtype=np.float64)
    ci_lower = np.full(n_params, np.nan, dtype=np.float64)
    ci_upper = np.full(n_params, np.nan, dtype=np.float64)
    small_df_flags: List[Optional[bool]] = []
    estimable = np.zeros(n_params, dtype=bool)
    reasons: List[Optional[str]] = []

    for k in range(n_params):
        c_vec = np.zeros(n_params, dtype=np.float64)
        c_vec[k] = 1.0
        inf_k = evaluate_single_contrast_inference(
            c_vec=c_vec,
            rhs=0.0,
            ci_level=ci_level_val,
            beta=beta,
            vcov_cr2=vcov_cr2,
            vcov_model=vcov_model,
            M_bread=M_bread,
            K_phi=K_phi,
            X_blocks=X_blocks,
            y_blocks=y_blocks,
            e_blocks=e_blocks,
            W_blocks=W_blocks,
            Phi_half_blocks=Phi_half_blocks,
            A_blocks=A_cr2_blocks,
            H_comp_blocks=H_comp_blocks,
            y_ref_blocks=y_ref_blocks,
            G_score_own_blocks=G_score_own_blocks,
            reparam_cache=reparam_cache,
        )
        estimable[k] = inf_k["estimable"]
        reasons.append(inf_k["non_estimable_reason"])
        se_cr2[k] = inf_k["se_cr2"]
        t_cr2[k] = inf_k["t_stat"]
        df_satt[k] = inf_k["df_satt"]
        p_cr2[k] = inf_k["p_value"]
        ci_lower[k] = inf_k["ci_lower"]
        ci_upper[k] = inf_k["ci_upper"]
        small_df_flags.append(inf_k["small_df_warning"])

        if inf_k["non_estimable_reason"] == "zero_cluster_score_variance":
            vcov_cr2[k, :] = 0.0
            vcov_cr2[:, k] = 0.0
            vcov_cr0[k, :] = 0.0
            vcov_cr0[:, k] = 0.0
            vcov_cr1[k, :] = 0.0
            vcov_cr1[:, k] = 0.0
            vcov_cr1s[k, :] = 0.0
            vcov_cr1s[:, k] = 0.0
            if cr1p_available:
                vcov_cr1p[k, :] = 0.0
                vcov_cr1p[:, k] = 0.0
            se_cr0[k] = 0.0
            se_cr1[k] = 0.0

    return CR2MetaResult(
        model=model_upper,
        beta=beta,
        coef_names=names,
        vcov_cr2=vcov_cr2,
        vcov_cr1=vcov_cr1,
        vcov_cr1p=vcov_cr1p,
        vcov_cr1s=vcov_cr1s,
        vcov_cr0=vcov_cr0,
        vcov_model=vcov_model,
        se_cr2=se_cr2,
        se_cr1=se_cr1,
        se_cr0=se_cr0,
        se_model=se_model,
        t_cr2=t_cr2,
        df_satt=df_satt,
        p_cr2=p_cr2,
        ci_lower_cr2=ci_lower,
        ci_upper_cr2=ci_upper,
        small_df_flags=small_df_flags,
        estimable=estimable,
        non_estimable_reasons=reasons,
        cr1p_available=cr1p_available,
        tau2=tau2,
        omega2=omega2,
        rho=reported_rho,
        reml_loglik=reml_loglik,
        converged=converged,
        reml_iterations=reml_iters,
        reml_max_projected_score=reml_proj_score,
        reml_grad_tol=reml_gtol_out,
        n_obs=n_obs,
        n_clusters=n_clusters,
        n_params=n_params,
        cluster_ids=[b.cluster_id for b in blocks],
        cluster_sizes=np.array([b.m_j for b in blocks], dtype=np.int64),
        cluster_ranks=cluster_ranks,
        ci_level=ci_level_val,
        M_bread=M_bread,
        K_phi=K_phi,
        X_blocks=X_blocks,
        y_blocks=y_blocks,
        e_blocks=e_blocks,
        Phi_blocks=Phi_blocks,
        Phi_half_blocks=Phi_half_blocks,
        Phi_inv_half_blocks=Phi_inv_half_blocks,
        W_blocks=W_blocks,
        B_blocks=B_blocks,
        A_cr2_blocks=A_cr2_blocks,
        H_comp_blocks=H_comp_blocks,
        y_ref_blocks=y_ref_blocks,
        G_score_own_blocks=G_score_own_blocks,
        cluster_structural_ranks=cluster_structural_ranks,
        reml_raw_projected_score=reml_raw_score,
        custom_sigma=has_custom_sigma,
        requested_rho=requested_rho,
        tau2_identifiable=bool(id_flags["tau2_identifiable"]),
        omega2_identifiable=bool(id_flags["omega2_identifiable"]),
        total_heterogeneity_identifiable=bool(id_flags["total_heterogeneity_identifiable"]),
        _reparam_cache=reparam_cache,
    )
