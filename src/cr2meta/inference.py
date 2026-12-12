"""Small-sample Satterthwaite degrees of freedom, AHZ F-tests, prediction intervals, and rho-sensitivity."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from .core import (
    CR2MetaResult,
    DF_WARNING_THRESHOLD,
    ESTIMABILITY_REL_TOL,
    SCORE_NOISE_EPS_MULT,
    _common_scaled_sq_norms,
    _compute_dd_bread_and_h_comp,
    _compute_gls_and_projectors,
    _compute_h_comp_blocks,
    _dd_add,
    _dd_col_jacobi,
    _dd_div,
    _dd_matmul,
    _dd_mul,
    _dd_pivoted_col_rank_blocks,
    _dd_qr_reparam,
    _dd_spd_roots_and_spectrum,
    _dd_sub,
    _dd_sym,
    _json_safe_float,
    _ldexp_safe_array,
    _ldexp_safe_mat_outer,
    _ldexp_safe_scalar,
    _validate_ci_level,
    fit_cr2meta,
    sym_inv_sqrt,
    sym_solve_spd,
    sym_spd_roots,
)

_EPS_106 = 2.0 ** -104
_MAX_FINITE_EXP_LOG = 709.782712893384


def _renorm_dd_vec(vh: np.ndarray, vl: np.ndarray, scale_exp: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Keep 106-bit vector entries well inside Dekker split range (<= 2^400) via exact binary shifts (ISS-65)."""
    mx = float(np.max(np.abs(vh + vl))) if vh.size > 0 else 0.0
    if mx > 0.0 and math.isfinite(mx):
        _, e_mx = math.frexp(mx)
        if e_mx > 400:
            delta = int(e_mx) - 256
            return _ldexp_safe_array(vh, -delta), _ldexp_safe_array(vl, -delta), int(scale_exp) + delta
    return vh, vl, int(scale_exp)


def _stirling_rem(x: float) -> float:
    """5-term Bernoulli-Stirling remainder ln Gamma(x) - [(x-0.5)ln(x) - x + 0.5 ln(2*pi)], err < 2e-19 for x >= 12."""
    inv = 1.0 / x
    inv2 = inv * inv
    return inv * (
        (1.0 / 12.0)
        + inv2 * (-(1.0 / 360.0) + inv2 * ((1.0 / 1260.0) + inv2 * (-(1.0 / 1680.0) + inv2 * (1.0 / 1188.0))))
    )


def _exact_betaln(a: float, b: float) -> float:
    """Cancellation-free log Beta(a, b) across small and large degrees of freedom (ISS-53)."""
    if a < b:
        a, b = b, a
    if a < 20.0:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if b < 20.0:
        return (
            math.lgamma(b)
            - b * math.log(a + b)
            - (a - 0.5) * math.log1p(b / a)
            + b
            + _stirling_rem(a)
            - _stirling_rem(a + b)
        )
    ab = a + b
    return (
        0.5 * math.log(2.0 * math.pi)
        - (a - 0.5) * math.log1p(b / a)
        - (b - 0.5) * math.log1p(a / b)
        - 0.5 * math.log(ab)
        + _stirling_rem(a)
        + _stirling_rem(b)
        - _stirling_rem(ab)
    )


def _betacf_lentz(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for DLMF 8.17.22 regularized incomplete beta."""
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2.0 * float(m)
        aa_even = (float(m) * (b - float(m)) * x) / ((qam + m2) * (a + m2))
        d = 1.0 + aa_even * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa_even / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c

        aa_odd = -((a + float(m)) * (qab + float(m)) * x) / ((a + m2) * (qap + m2))
        d = 1.0 + aa_odd * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa_odd / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-16:
            break
    return h


def _betainc_reg_pair(
    a: float,
    b: float,
    z: float,
    omz: float,
    log_z_override: Optional[float] = None,
    log_omz_override: Optional[float] = None,
) -> float:
    """Evaluate regularized incomplete beta I_z(a, b) to ~1e-15 given exact (z, 1 - z) pair (ISS-53, ISS-55, ISS-64)."""
    if log_z_override is None and z <= 0.0:
        return 0.0
    if log_omz_override is None and omz <= 0.0:
        return 1.0
    log_b = _exact_betaln(a, b)
    log_z = log_z_override if log_z_override is not None else (math.log1p(-omz) if omz < 0.25 else math.log(z))
    log_omz = log_omz_override if log_omz_override is not None else (math.log1p(-z) if z < 0.25 else math.log(omz))
    thresh = (a + 1.0) / (a + b + 2.0)
    if z < thresh and (omz > 0.0 or log_z_override is not None):
        log_pref = a * log_z + b * log_omz - math.log(a) - log_b
        if log_pref < -746.0:
            return 0.0
        return min(1.0, max(0.0, math.exp(log_pref) * _betacf_lentz(a, b, max(0.0, z))))
    log_pref = b * log_omz + a * log_z - math.log(b) - log_b
    if log_pref < -746.0:
        return 1.0
    return min(1.0, max(0.0, 1.0 - math.exp(log_pref) * _betacf_lentz(b, a, max(0.0, omz))))


def _betainc_from_log_ratio(a: float, b: float, log_ratio: float) -> float:
    """Overflow- and underflow-free I_{r/(1+r)}(a, b) from log_ratio = log(r) down to subnormal minimum (ISS-64)."""
    if log_ratio < 0.0:
        u = math.exp(log_ratio) if log_ratio >= -746.0 else 0.0
        z = u / (1.0 + u)
        omz = 1.0 / (1.0 + u)
        log_z = log_ratio - math.log1p(u)
        log_omz = -math.log1p(u)
    else:
        v = math.exp(-log_ratio) if (-log_ratio) >= -746.0 else 0.0
        z = 1.0 / (1.0 + v)
        omz = v / (1.0 + v)
        log_z = -math.log1p(v)
        log_omz = -log_ratio - math.log1p(v)
    return _betainc_reg_pair(a, b, z, omz, log_z_override=log_z, log_omz_override=log_omz)


def _student_t_two_sided_pval(abs_t: float, df: float) -> float:
    """Version-independent 16-digit two-sided Student-t p-value 2 * P(T_df >= |t|) (ISS-53, ISS-55, ISS-64)."""
    if math.isnan(abs_t) or math.isnan(df) or not math.isfinite(df) or df <= 0.0:
        return float("nan")
    if math.isinf(abs_t):
        return 0.0
    at = abs(float(abs_t))
    if at == 0.0:
        return 1.0
    if 1e-70 <= at <= 1e70 and 1e-70 <= df <= 1e70:
        t2 = at * at
        denom = df + t2
        return _betainc_reg_pair(0.5 * df, 0.5, df / denom, t2 / denom)
    return _betainc_from_log_ratio(0.5 * df, 0.5, math.log(df) - 2.0 * math.log(at))


def _student_t_central_prob(abs_t: float, df: float) -> float:
    """Version-independent 16-digit central Student-t probability P(|T_df| <= |t|) without cancellation near 0 (ISS-55, ISS-64)."""
    if math.isnan(abs_t) or math.isnan(df) or not math.isfinite(df) or df <= 0.0:
        return float("nan")
    if math.isinf(abs_t):
        return 1.0
    at = abs(float(abs_t))
    if at == 0.0:
        return 0.0
    if 1e-70 <= at <= 1e70 and 1e-70 <= df <= 1e70:
        t2 = at * at
        denom = df + t2
        return _betainc_reg_pair(0.5, 0.5 * df, t2 / denom, df / denom)
    return _betainc_from_log_ratio(0.5, 0.5 * df, 2.0 * math.log(at) - math.log(df))


def _student_t_crit_from_central_or_tail(
    central_level: Optional[float],
    alpha_two: Optional[float],
    df: float,
) -> float:
    """Solve P(|T_df| <= x) = central_level or P(|T_df| >= x) = alpha_two to 16 digits via monotone Halley (ISS-55, ISS-56)."""
    if not math.isfinite(df) or df <= 0.0:
        return float("nan")
    log_b = _exact_betaln(0.5 * df, 0.5)
    log_c_pdf = -0.5 * math.log(df) - log_b

    use_central = central_level is not None and (alpha_two is None or central_level < 0.5)
    if use_central:
        assert central_level is not None
        lvl = float(central_level)
        if not (0.0 <= lvl < 1.0):
            return float("nan")
        if lvl == 0.0:
            return 0.0
        if lvl < 1e-2:
            rt_u0 = min(0.5, 0.5 * lvl * math.exp(log_b))
            x = math.sqrt(df) * rt_u0 / math.sqrt(max(1e-300, 1.0 - rt_u0 * rt_u0))
        else:
            x = float(stats.t.ppf(0.5 + 0.5 * lvl, df=df))
            if not math.isfinite(x) or x <= 0.0:
                rt_u0 = min(0.5, 0.5 * lvl * math.exp(log_b))
                x = math.sqrt(df) * rt_u0 / math.sqrt(max(1e-300, 1.0 - rt_u0 * rt_u0))
        x = max(1e-308, x)
        cur_err = _student_t_central_prob(x, df) - lvl
        for _ in range(6):
            if abs(cur_err) <= 1e-16 * lvl:
                break
            r = (x * x) / df
            log_two_pdf = math.log(2.0) + log_c_pdf - 0.5 * (df + 1.0) * (math.log1p(r) if r < 1e8 else math.log(1.0 + r))
            if log_two_pdf < -745.0:
                break
            two_pdf = math.exp(log_two_pdf)
            delta_n = -cur_err / two_pdf
            # g(x) = P(|T| <= x) - lvl => g'(x) = 2*pdf(x), g''(x)/g'(x) = -((df + 1)*x)/(df + x^2)
            halley_denom = 1.0 + 0.5 * delta_n * ((df + 1.0) * x) / (df + x * x)
            step = (delta_n / halley_denom) if halley_denom > 0.25 else delta_n
            accepted = False
            damp = 1.0
            for _ in range(8):
                x_cand = x + damp * step
                if x_cand > 0.0 and math.isfinite(x_cand):
                    cand_err = _student_t_central_prob(x_cand, df) - lvl
                    if abs(cand_err) < abs(cur_err):
                        x = x_cand
                        cur_err = cand_err
                        accepted = True
                        break
                damp *= 0.5
            if not accepted or abs(damp * step) <= 1e-15 * x:
                break
        return float(x)

    assert alpha_two is not None
    alp = float(alpha_two)
    if not (0.0 < alp <= 1.0):
        return float("nan")
    if alp == 1.0:
        return 0.0
    x = float(stats.t.isf(0.5 * alp, df=df))
    if not math.isfinite(x) or x <= 0.0:
        log_z0 = (2.0 / df) * (math.log(0.5 * df * alp) + log_b)
        if log_z0 >= -1e-15:
            x = 1.0
        else:
            x = math.sqrt(df) * math.exp(-0.5 * log_z0) * math.sqrt(max(1e-300, -math.expm1(log_z0)))
    if not math.isfinite(x) or x <= 0.0:
        return float("inf")
    cur_err = _student_t_two_sided_pval(x, df) - alp
    for _ in range(6):
        if abs(cur_err) <= 1e-16 * alp:
            break
        r = (x * x) / df
        log_two_pdf = math.log(2.0) + log_c_pdf - 0.5 * (df + 1.0) * (math.log1p(r) if r < 1e8 else math.log(1.0 + r))
        if log_two_pdf < -745.0:
            break
        two_pdf = math.exp(log_two_pdf)
        delta_n = cur_err / two_pdf
        halley_denom = 1.0 + 0.5 * delta_n * ((df + 1.0) * x) / (df + x * x)
        step = (delta_n / halley_denom) if halley_denom > 0.25 else delta_n
        accepted = False
        damp = 1.0
        for _ in range(8):
            x_cand = x + damp * step
            if x_cand > 0.0 and math.isfinite(x_cand):
                cand_err = _student_t_two_sided_pval(x_cand, df) - alp
                if abs(cand_err) < abs(cur_err):
                    x = x_cand
                    cur_err = cand_err
                    accepted = True
                    break
            damp *= 0.5
        if not accepted or abs(damp * step) <= 1e-15 * x:
            break
    return float(x)


def _student_t_crit_level(level: float, df: float) -> float:
    """Two-sided confidence/prediction critical quantile t_{(1 + level)/2, df} preserving precision for all level in (0, 1)."""
    if not (math.isfinite(level) and math.isfinite(df)) or df <= 0.0 or not (0.0 < level < 1.0):
        return float("nan")
    lvl = float(level)
    if lvl < 0.5:
        return _student_t_crit_from_central_or_tail(central_level=lvl, alpha_two=None, df=df)
    return _student_t_crit_from_central_or_tail(central_level=None, alpha_two=1.0 - lvl, df=df)


def _student_t_ppf(prob: float, df: float) -> float:
    """Version-independent 16-digit Student-t quantile via monotone Halley polishing (ISS-53, ISS-55, ISS-56)."""
    if not (math.isfinite(prob) and math.isfinite(df)) or df <= 0.0 or not (0.0 < prob < 1.0):
        return float("nan")
    if prob == 0.5:
        return 0.0
    if prob < 0.5:
        return -_student_t_ppf(1.0 - prob, df)
    if prob < 0.75:
        return _student_t_crit_from_central_or_tail(central_level=2.0 * (prob - 0.5), alpha_two=None, df=df)
    return _student_t_crit_from_central_or_tail(central_level=None, alpha_two=2.0 * (1.0 - prob), df=df)


def _fisher_f_sf(f_stat: float, dfn: float, dfd: float) -> float:
    """Version-independent 16-digit Fisher-F upper-tail p-value P(F_{dfn, dfd} >= f_stat) (ISS-53, ISS-64)."""
    if math.isnan(f_stat) or not (math.isfinite(dfn) and math.isfinite(dfd)) or dfn <= 0.0 or dfd <= 0.0:
        return float("nan")
    if f_stat == float("-inf"):
        return float("nan")
    if math.isinf(f_stat):
        return 0.0
    if f_stat <= 0.0:
        return 1.0
    f_val = float(f_stat)
    dfn_f = float(dfn)
    dfd_f = float(dfd)
    if 1e-70 <= f_val <= 1e70 and 1e-70 <= dfn_f <= 1e70 and 1e-70 <= dfd_f <= 1e70:
        num_part = dfn_f * f_val
        denom = dfd_f + num_part
        return _betainc_reg_pair(0.5 * dfd_f, 0.5 * dfn_f, dfd_f / denom, num_part / denom)
    return _betainc_from_log_ratio(0.5 * dfd_f, 0.5 * dfn_f, math.log(dfd_f) - math.log(dfn_f) - math.log(f_val))


@dataclass
class ContrastResult:
    """Single linear contrast c^T beta = rhs inference with CR2 and Satterthwaite df."""

    contrast: np.ndarray
    rhs: float
    estimable: bool
    non_estimable_reason: Optional[str]
    estimate: float
    se_cr2: float
    t_stat: float
    df_satt: float
    p_value: float
    ci_lower: float
    ci_upper: float
    ci_level: float
    small_df_warning: Optional[bool]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contrast": [_json_safe_float(float(v)) for v in self.contrast],
            "rhs": _json_safe_float(self.rhs),
            "estimable": bool(self.estimable),
            "non_estimable_reason": self.non_estimable_reason,
            "estimate": _json_safe_float(self.estimate),
            "se_cr2": _json_safe_float(self.se_cr2),
            "t_stat": _json_safe_float(self.t_stat),
            "df_satt": _json_safe_float(self.df_satt),
            "p_value": _json_safe_float(self.p_value),
            "ci_lower": _json_safe_float(self.ci_lower),
            "ci_upper": _json_safe_float(self.ci_upper),
            "ci_level": _json_safe_float(self.ci_level),
            "small_df_warning": self.small_df_warning,
        }


@dataclass
class WaldAHZResult:
    """Tipton & Pustejovsky (2015) AHZ multi-parameter cluster-robust Wald F-test."""

    C_matrix: np.ndarray
    d_vector: np.ndarray
    q_num_df: int
    estimable: bool
    non_estimable_reason: Optional[str]
    Q_wald: float
    F_stat: float
    wishart_df: float
    eta_ahz: float
    p_value: float
    small_df_warning: Optional[bool]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "q_num_df": int(self.q_num_df),
            "estimable": bool(self.estimable),
            "non_estimable_reason": self.non_estimable_reason,
            "Q_wald": _json_safe_float(self.Q_wald),
            "F_stat": _json_safe_float(self.F_stat),
            "wishart_df": _json_safe_float(self.wishart_df),
            "eta_ahz": _json_safe_float(self.eta_ahz),
            "p_value": _json_safe_float(self.p_value),
            "small_df_warning": self.small_df_warning,
        }


@dataclass
class PredictionIntervalResult:
    """Cluster-robust meta-analytic prediction interval for a new study's true effect at x_new."""

    x_new: np.ndarray
    estimable: bool
    non_estimable_reason: Optional[str]
    predicted_mean: float
    se_mean_cr2: float
    tau2: float
    omega2: float
    se_pred: float
    df_satt: float
    t_crit: float
    pi_lower: float
    pi_upper: float
    ci_mean_lower: float
    ci_mean_upper: float
    level: float
    small_df_warning: Optional[bool]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x_new": [_json_safe_float(float(v)) for v in self.x_new],
            "estimable": bool(self.estimable),
            "non_estimable_reason": self.non_estimable_reason,
            "predicted_mean": _json_safe_float(self.predicted_mean),
            "se_mean_cr2": _json_safe_float(self.se_mean_cr2),
            "tau2": _json_safe_float(self.tau2),
            "omega2": _json_safe_float(self.omega2),
            "total_heterogeneity": _json_safe_float(self.tau2 + self.omega2),
            "se_pred": _json_safe_float(self.se_pred),
            "df_satt": _json_safe_float(self.df_satt),
            "t_crit": _json_safe_float(self.t_crit),
            "pi_lower": _json_safe_float(self.pi_lower),
            "pi_upper": _json_safe_float(self.pi_upper),
            "ci_mean_lower": _json_safe_float(self.ci_mean_lower),
            "ci_mean_upper": _json_safe_float(self.ci_mean_upper),
            "level": _json_safe_float(self.level),
            "small_df_warning": self.small_df_warning,
        }


def compute_p_matrix_single(
    c_vec: np.ndarray,
    M_bread: np.ndarray,
    K_phi: np.ndarray,
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    Phi_half_blocks: Sequence[np.ndarray],
    A_blocks: Sequence[np.ndarray],
    H_comp_blocks: Optional[Sequence[np.ndarray]] = None,
    G_score_own_blocks: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """Construct the exact J x J Satterthwaite Gram matrix P_c = G_c G_c^T without cancellation (ISS-27, ISS-34, ISS-41)."""
    del K_phi
    c_arr = np.asarray(c_vec, dtype=np.float64).reshape(-1)
    n_clusters = len(X_blocks)
    n_params = int(X_blocks[0].shape[1])

def _accumulate_p_from_col_blocks(col_blocks: Sequence[np.ndarray], n_clusters: int) -> Tuple[np.ndarray, int]:
    """Accumulate P = sum_k G_{.,k} G_{.,k}^T with exact power-of-two scaling so tr(P^2) never overflows/underflows."""
    cb_max = max((float(np.max(np.abs(cb))) for cb in col_blocks if cb.size > 0), default=0.0)
    if not math.isfinite(cb_max) or cb_max == 0.0:
        return np.zeros((n_clusters, n_clusters), dtype=np.float64), 0
    _, exp_cb = math.frexp(cb_max)
    cb_shift = 0 if (-240 <= exp_cb <= 240) else int(exp_cb)
    P_acc = np.zeros((n_clusters, n_clusters), dtype=np.float64)
    for cb in col_blocks:
        cb_s = cb if cb_shift == 0 else _ldexp_safe_array(cb, -cb_shift)
        P_acc += cb_s @ cb_s.T
    P_acc = 0.5 * (P_acc + P_acc.T)
    p_max = float(np.max(np.abs(P_acc))) if P_acc.size > 0 else 0.0
    if not math.isfinite(p_max) or p_max == 0.0:
        return P_acc, 2 * cb_shift
    _, exp_p = math.frexp(p_max)
    p_norm_shift = 0 if (-240 <= exp_p <= 240) else int(exp_p)
    P_norm = P_acc if p_norm_shift == 0 else _ldexp_safe_array(P_acc, -p_norm_shift)
    return P_norm, (2 * cb_shift + p_norm_shift)


def _compute_p_matrix_single_scaled(
    c_vec: np.ndarray,
    M_bread: np.ndarray,
    K_phi: np.ndarray,
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    Phi_half_blocks: Sequence[np.ndarray],
    A_blocks: Sequence[np.ndarray],
    H_comp_blocks: Optional[Sequence[np.ndarray]] = None,
    G_score_own_blocks: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, int]:
    """Return (P_norm, tot_p_exp) such that P_c = 2^tot_p_exp * P_norm (tot_p_exp == 0 on moderate scales)."""
    del K_phi
    c_arr = np.asarray(c_vec, dtype=np.float64).reshape(-1)
    n_clusters = len(X_blocks)
    n_params = int(X_blocks[0].shape[1])

    x_max_all = max((float(np.max(np.abs(X_j))) for X_j in X_blocks if X_j.size > 0), default=0.0)
    x_exp_all = math.frexp(x_max_all)[1] if (x_max_all > 0.0 and math.isfinite(x_max_all)) else 0
    if n_params >= 2 or x_exp_all < -400 or x_exp_all > 400:
        qr = _dd_qr_reparam(X_blocks)
        Q_dd_list = qr["Q_blocks_dd"]
        Q_f64_list = qr["Q_f64_blocks"]
        R_inv_h, R_inv_l = qr["R_inv_dd"]
        col_sc = qr.get("col_scale_exp", np.zeros(n_params, dtype=np.int64))
        has_cs = bool(np.any(col_sc != 0))
        base = _compute_dd_bread_and_h_comp(Q_f64_list, W_blocks, X_dd_blocks=Q_dd_list)
        M_th, M_tl = base["M_dd"]
        Hc_dd_list = base["H_comp_dd"]
        M_eq_dd = _dd_sym(*_dd_matmul(*_dd_matmul(R_inv_h, R_inv_l, M_th, M_tl), R_inv_h.T, R_inv_l.T))
        M_eq_f64 = 0.5 * ((M_eq_dd[0] + M_eq_dd[1]) + (M_eq_dd[0] + M_eq_dd[1]).T)
        M_orig_f64 = M_eq_f64 if not has_cs else _ldexp_safe_mat_outer(M_eq_f64, -col_sc, -col_sc)
        m_bread_ok = bool(np.all(np.isfinite(M_bread))) and bool(np.all(np.isfinite(M_orig_f64)))
        m_scale = max(1e-300, float(np.max(np.abs(M_bread)))) if m_bread_ok else 1.0
        if has_cs or (m_bread_ok and float(np.max(np.abs(M_orig_f64 - M_bread))) <= 1e-5 * m_scale):
            if not has_cs:
                c_eq = c_arr
                c_eq_shift = 0
            else:
                nz_c = [a for a in range(n_params) if c_arr[a] != 0.0]
                if not nz_c:
                    return np.zeros((n_clusters, n_clusters), dtype=np.float64), 0
                eff_exp_c = max(math.frexp(abs(float(c_arr[a])))[1] - int(col_sc[a]) for a in nz_c)
                c_eq_shift = 0 if (-400 <= eff_exp_c <= 400) else int(eff_exp_c)
                c_eq = _ldexp_safe_array(c_arr, -col_sc - c_eq_shift)
            ct_h, ct_l = _dd_matmul(R_inv_h.T, R_inv_l.T, c_eq[:, None], np.zeros((n_params, 1), dtype=np.float64))
            cM_h, cM_l = _dd_matmul(ct_h.T, ct_l.T, M_th, M_tl)
            F_dd_list: List[Tuple[np.ndarray, np.ndarray]] = []
            for idx_k in range(n_clusters):
                Qkh, Qkl = Q_dd_list[idx_k]
                W_k = W_blocks[idx_k]
                Ph_k = Phi_half_blocks[idx_k]
                qw_dd = _dd_matmul(Qkh.T, Qkl.T, W_k, np.zeros((W_k.shape[0], W_k.shape[1]), dtype=np.float64))
                fk_dd = _dd_matmul(qw_dd[0], qw_dd[1], Ph_k, np.zeros((Ph_k.shape[0], Ph_k.shape[1]), dtype=np.float64))
                F_dd_list.append(fk_dd)
            f_norms_dd = _common_scaled_sq_norms([fk_dd[0] for fk_dd in F_dd_list])
            k_order = sorted(range(n_clusters), key=lambda k: (f_norms_dd[k], k))

            r_dd_list: List[Tuple[np.ndarray, np.ndarray]] = []
            g_own_dd: List[np.ndarray] = []
            for j in range(n_clusters):
                Qjh, Qjl = Q_dd_list[j]
                W_j = W_blocks[j]
                Ph_j = Phi_half_blocks[j]
                A_j = A_blocks[j]
                cMQ_dd = _dd_matmul(cM_h, cM_l, Qjh.T, Qjl.T)
                cMQW_dd = _dd_matmul(cMQ_dd[0], cMQ_dd[1], W_j, np.zeros((W_j.shape[0], W_j.shape[1]), dtype=np.float64))
                lj_dd = _dd_matmul(cMQW_dd[0], cMQW_dd[1], A_j, np.zeros((A_j.shape[0], A_j.shape[1]), dtype=np.float64))
                lQ_dd = _dd_matmul(lj_dd[0], lj_dd[1], Qjh, Qjl)
                rj_dd = _dd_matmul(lQ_dd[0], lQ_dd[1], M_th, M_tl)
                r_dd_list.append(rj_dd)
                lh_dd = _dd_matmul(lj_dd[0], lj_dd[1], Hc_dd_list[j][0], Hc_dd_list[j][1])
                lhp_dd = _dd_matmul(lh_dd[0], lh_dd[1], Ph_j, np.zeros((Ph_j.shape[0], Ph_j.shape[1]), dtype=np.float64))
                g_own_dd.append((lhp_dd[0] + lhp_dd[1])[0, :])

            col_blocks_dd: List[np.ndarray] = []
            for k in k_order:
                Fkh, Fkl = F_dd_list[k]
                m_k = Fkh.shape[1]
                col_block = np.empty((n_clusters, m_k), dtype=np.float64)
                for j in range(n_clusters):
                    if j == k:
                        col_block[j, :] = g_own_dd[j]
                    else:
                        rf_dd = _dd_matmul(r_dd_list[j][0], r_dd_list[j][1], Fkh, Fkl)
                        col_block[j, :] = -(rf_dd[0] + rf_dd[1])[0, :]
                col_blocks_dd.append(col_block)
            P_n_dd, p_exp_dd = _accumulate_p_from_col_blocks(col_blocks_dd, n_clusters)
            return P_n_dd, (p_exp_dd + 2 * c_eq_shift)

    cM = c_arr @ M_bread

    use_g_own = G_score_own_blocks is not None and len(G_score_own_blocks) == n_clusters
    if not use_g_own:
        if H_comp_blocks is None or len(H_comp_blocks) != n_clusters:
            _, _, _, _, h_blocks, _, _ = _compute_h_comp_blocks(X_blocks, W_blocks)
        else:
            h_blocks = list(H_comp_blocks)
    else:
        h_blocks = []

    f_list = [(X_k.T @ W_k) @ Phi_half_k for X_k, W_k, Phi_half_k in zip(X_blocks, W_blocks, Phi_half_blocks)]
    f_norms = _common_scaled_sq_norms(f_list)
    k_order = sorted(range(n_clusters), key=lambda k: (f_norms[k], k))

    l_list: List[np.ndarray] = []
    r_list: List[np.ndarray] = []
    g_own_list: List[np.ndarray] = []

    for j in range(n_clusters):
        X_j = X_blocks[j]
        W_j = W_blocks[j]
        Phi_half_j = Phi_half_blocks[j]
        A_j = A_blocks[j]

        l_j = ((cM @ X_j.T) @ W_j) @ A_j
        r_j = (l_j @ X_j) @ M_bread
        if use_g_own:
            assert G_score_own_blocks is not None
            g_jj = cM @ G_score_own_blocks[j]
        else:
            g_jj = (l_j @ h_blocks[j]) @ Phi_half_j

        l_list.append(l_j)
        r_list.append(r_j)
        g_own_list.append(g_jj)

    col_blocks_raw: List[np.ndarray] = []
    for k in k_order:
        F_k = f_list[k]
        m_k = F_k.shape[1]
        col_block = np.empty((n_clusters, m_k), dtype=np.float64)
        for j in range(n_clusters):
            if j == k:
                col_block[j, :] = g_own_list[j]
            else:
                col_block[j, :] = -(r_list[j] @ F_k)
        col_blocks_raw.append(col_block)
    return _accumulate_p_from_col_blocks(col_blocks_raw, n_clusters)


def compute_p_matrix_single(
    c_vec: np.ndarray,
    M_bread: np.ndarray,
    K_phi: np.ndarray,
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    Phi_half_blocks: Sequence[np.ndarray],
    A_blocks: Sequence[np.ndarray],
    H_comp_blocks: Optional[Sequence[np.ndarray]] = None,
    G_score_own_blocks: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """Compute symmetric J x J Satterthwaite Gram matrix P_c for linear contrast c^T beta."""
    P_norm, tot_p_exp = _compute_p_matrix_single_scaled(
        c_vec=c_vec,
        M_bread=M_bread,
        K_phi=K_phi,
        X_blocks=X_blocks,
        W_blocks=W_blocks,
        Phi_half_blocks=Phi_half_blocks,
        A_blocks=A_blocks,
        H_comp_blocks=H_comp_blocks,
        G_score_own_blocks=G_score_own_blocks,
    )
    if tot_p_exp == 0:
        return P_norm
    P_out = _ldexp_safe_array(P_norm, tot_p_exp)
    return 0.5 * (P_out + P_out.T)


def compute_satterthwaite_df_single(
    c_vec: np.ndarray,
    M_bread: np.ndarray,
    K_phi: np.ndarray,
    X_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    Phi_half_blocks: Sequence[np.ndarray],
    A_blocks: Sequence[np.ndarray],
    H_comp_blocks: Optional[Sequence[np.ndarray]] = None,
) -> float:
    """Compute exact Tipton (2015) Satterthwaite degrees of freedom for linear contrast c^T beta."""
    c_arr = np.asarray(c_vec, dtype=np.float64).reshape(-1)
    c_scale = float(np.max(np.abs(c_arr))) if c_arr.size > 0 else 0.0
    if c_scale == 0.0 or not np.all(np.isfinite(c_arr)):
        return float("nan")
    _, exp_c = math.frexp(c_scale)
    c_unit = _ldexp_safe_array(c_arr, -exp_c)

    P_norm, _ = _compute_p_matrix_single_scaled(
        c_vec=c_unit,
        M_bread=M_bread,
        K_phi=K_phi,
        X_blocks=X_blocks,
        W_blocks=W_blocks,
        Phi_half_blocks=Phi_half_blocks,
        A_blocks=A_blocks,
        H_comp_blocks=H_comp_blocks,
    )
    tr_P = float(np.trace(P_norm))
    tr_P2 = float(np.sum(P_norm * P_norm))
    if not math.isfinite(tr_P) or not math.isfinite(tr_P2) or tr_P <= 0.0 or tr_P2 <= 0.0:
        return float("nan")
    return (tr_P * tr_P) / tr_P2


def _eval_scaled_score_se(u_raw: Sequence[float], noise_raw: Sequence[float]) -> Tuple[bool, float, int]:
    """Return (is_zero_score, se_unit_scaled, u_shift) with exact power-of-two scaling (ISS-73)."""
    sc_max = 0.0
    for val in u_raw:
        av = abs(float(val))
        if av > sc_max:
            sc_max = av
    for val in noise_raw:
        av = abs(float(val))
        if av > sc_max:
            sc_max = av
    if not math.isfinite(sc_max) or sc_max == 0.0:
        return True, 0.0, 0
    _, exp_u = math.frexp(sc_max)
    u_shift = 0 if (-400 <= exp_u <= 400) else int(exp_u)
    if u_shift == 0:
        u_terms = sorted(float(v) * float(v) for v in u_raw)
        noise_terms = sorted(float(v) * float(v) for v in noise_raw)
    else:
        u_terms = sorted(_ldexp_safe_scalar(float(v), -u_shift) ** 2 for v in u_raw)
        noise_terms = sorted(_ldexp_safe_scalar(float(v), -u_shift) ** 2 for v in noise_raw)
    var_scaled = max(0.0, math.fsum(u_terms))
    noise_sq_sum = math.fsum(noise_terms)
    is_deg = bool(var_scaled <= noise_sq_sum)
    se_scaled = 0.0 if is_deg else math.sqrt(var_scaled)
    return is_deg, se_scaled, u_shift


def _check_1d_score_degeneracy(
    l_list: Sequence[np.ndarray],
    e_blocks: Sequence[np.ndarray],
    y_ref_blocks: Sequence[np.ndarray],
) -> Tuple[bool, float]:
    """Return (is_degenerate, var_sum) using origin-invariant residual-score cancellation error (ISS-02, ISS-73)."""
    u_raw: List[float] = []
    noise_raw: List[float] = []
    for l_j, e_j, y_ref_j in zip(l_list, e_blocks, y_ref_blocks):
        u_raw.append(float(l_j @ e_j))
        amp_j = float(np.abs(l_j) @ (np.abs(e_j) + np.abs(y_ref_j)))
        noise_raw.append(SCORE_NOISE_EPS_MULT * amp_j)
    is_deg, se_scaled, u_shift = _eval_scaled_score_se(u_raw, noise_raw)
    var_sum = 0.0 if is_deg else _ldexp_safe_scalar(se_scaled * se_scaled, 2 * u_shift)
    return is_deg, var_sum


def evaluate_single_contrast_inference(
    c_vec: np.ndarray,
    rhs: float,
    ci_level: float,
    beta: np.ndarray,
    vcov_cr2: np.ndarray,
    vcov_model: np.ndarray,
    M_bread: np.ndarray,
    K_phi: np.ndarray,
    X_blocks: Sequence[np.ndarray],
    y_blocks: Sequence[np.ndarray],
    e_blocks: Sequence[np.ndarray],
    W_blocks: Sequence[np.ndarray],
    Phi_half_blocks: Sequence[np.ndarray],
    A_blocks: Sequence[np.ndarray],
    H_comp_blocks: Optional[Sequence[np.ndarray]] = None,
    y_ref_blocks: Optional[Sequence[np.ndarray]] = None,
    G_score_own_blocks: Optional[Sequence[np.ndarray]] = None,
    reparam_cache: Optional[Dict[str, Any]] = None,
    _skip_col_equil: bool = False,
) -> Dict[str, Any]:
    """Scale-, basis-, and origin-invariant contrast inference with structural estimability and zero-score checks."""
    del vcov_cr2
    c_arr = np.asarray(c_vec, dtype=np.float64).reshape(-1)
    n_clusters = len(X_blocks)

    if H_comp_blocks is None or len(H_comp_blocks) != n_clusters or y_ref_blocks is None or len(y_ref_blocks) != n_clusters:
        gls_aux = _compute_gls_and_projectors(X_blocks, y_blocks, W_blocks)
        h_blocks = gls_aux["H_comp_blocks"]
        y_refs = gls_aux["y_ref_blocks"]
    else:
        h_blocks = list(H_comp_blocks)
        y_refs = list(y_ref_blocks)

    c_valid = c_arr.size > 0 and bool(np.all(np.isfinite(c_arr)))
    c_raw_max = float(np.max(np.abs(c_arr))) if c_valid else 0.0
    if (not c_valid) or c_raw_max == 0.0:
        est_bad = float(c_arr @ beta) if (c_valid and c_arr.size == beta.size) else float("nan")
        return {
            "estimable": False,
            "non_estimable_reason": "rank_deficient_cluster_subspace",
            "estimate": est_bad,
            "se_cr2": float("nan"),
            "t_stat": float("nan"),
            "df_satt": float("nan"),
            "p_value": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "small_df_warning": None,
        }

    col_sc_cache = (
        reparam_cache.get("col_scale_exp")
        if (reparam_cache is not None and not _skip_col_equil)
        else None
    )
    has_col_sc = col_sc_cache is not None and bool(np.any(np.asarray(col_sc_cache) != 0))
    if has_col_sc:
        assert col_sc_cache is not None
        cs_arr = np.asarray(col_sc_cache, dtype=np.int64)
        eff_exp_c = max(
            math.frexp(abs(float(c_arr[a])))[1] - int(cs_arr[a])
            for a in range(c_arr.size)
            if c_arr[a] != 0.0
        )
        pre_exp_c = 0 if (-400 <= eff_exp_c <= 400) else int(eff_exp_c)
        c_pre = _ldexp_safe_array(c_arr, -cs_arr - pre_exp_c)
    else:
        _, raw_exp_c = math.frexp(c_raw_max)
        pre_exp_c = 0 if (-500 <= raw_exp_c <= 500) else int(raw_exp_c)
        c_pre = c_arr if pre_exp_c == 0 else _ldexp_safe_array(c_arr, -pre_exp_c)
    rhs_f = float(rhs)
    diff_scale_exp = 0

    if reparam_cache is not None:
        R_inv_h, R_inv_l = reparam_cache["R_inv_dd"]
        gam_h, gam_l = reparam_cache["gamma_hat_dd"]
        ct_h, ct_l = _dd_matmul(R_inv_h.T, R_inv_l.T, c_pre[:, None], np.zeros((c_pre.size, 1), dtype=np.float64))
        est_dd = _dd_matmul(ct_h.T, ct_l.T, gam_h[:, None], gam_l[:, None])
        est_eq_h = float(est_dd[0][0, 0])
        est_eq_l = float(est_dd[1][0, 0])
        est_eq = est_eq_h + est_eq_l
        est = est_eq if pre_exp_c == 0 else _ldexp_safe_scalar(est_eq, pre_exp_c)

        est_exp = math.frexp(est_eq)[1] if est_eq != 0.0 else -1075
        rhs_exp = (math.frexp(rhs_f)[1] - pre_exp_c) if rhs_f != 0.0 else -1075
        max_diff_exp = max(est_exp, rhs_exp)
        if max_diff_exp > 400:
            diff_scale_exp = int(max_diff_exp) - 256
            est_sh = _ldexp_safe_scalar(est_eq_h, -diff_scale_exp)
            est_sl = _ldexp_safe_scalar(est_eq_l, -diff_scale_exp)
            rhs_s = _ldexp_safe_scalar(rhs_f, -pre_exp_c - diff_scale_exp)
            diff_dd = _dd_sub(est_sh, est_sl, rhs_s, 0.0)
        else:
            rhs_eq = rhs_f if pre_exp_c == 0 else _ldexp_safe_scalar(rhs_f, -pre_exp_c)
            diff_dd = _dd_sub(est_eq_h, est_eq_l, rhs_eq, 0.0)
        diff_eq = float(diff_dd[0] + diff_dd[1])

        c_tilde_approx = (ct_h + ct_l)[:, 0]
        c_scale_raw = float(np.max(np.abs(c_tilde_approx)))
        if c_scale_raw == 0.0 or not np.all(np.isfinite(c_tilde_approx)):
            return {
                "estimable": False,
                "non_estimable_reason": "rank_deficient_cluster_subspace",
                "estimate": est,
                "se_cr2": float("nan"),
                "t_stat": float("nan"),
                "df_satt": float("nan"),
                "p_value": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "small_df_warning": None,
            }
        # Exact power-of-two scaling of 106-bit contrast vector without reciprocal overflow (ISS-05)
        _, exp_c = math.frexp(c_scale_raw)
        cu_h = _ldexp_safe_array(ct_h[:, 0], -exp_c)
        cu_l = _ldexp_safe_array(ct_l[:, 0], -exp_c)

        M_th, M_tl = reparam_cache["M_tilde_dd"]
        Vm_th, Vm_tl = reparam_cache["Vmod_tilde_dd"]
        Q_dd_list = reparam_cache["Q_blocks_dd"]
        F_dd_list = reparam_cache["F_tilde_dd"]
        G_own_dd_list = reparam_cache["G_tilde_score_own_dd_blocks"]
        e_dd_list = reparam_cache["e_dd_blocks"]
        W_dd_list = reparam_cache.get("W_dd_blocks")
        A_dd_list = reparam_cache.get("A_cr2_dd_blocks")
        y_perp_list = reparam_cache.get("y_perp_blocks")

        vm_c = _dd_matmul(Vm_th, Vm_tl, cu_h[:, None], cu_l[:, None])
        vw_dd = _dd_matmul(cu_h[None, :], cu_l[None, :], vm_c[0], vm_c[1])

        cM_h, cM_l = _dd_matmul(cu_h[None, :], cu_l[None, :], M_th, M_tl)
        f_norms = _common_scaled_sq_norms([Fh for Fh, _ in F_dd_list])
        k_order = sorted(range(n_clusters), key=lambda k: (f_norms[k], k))

        l_unit_dd: List[Tuple[np.ndarray, np.ndarray]] = []
        l_unit_list: List[np.ndarray] = []
        r_dd_list: List[Tuple[np.ndarray, np.ndarray]] = []
        g_own_list: List[np.ndarray] = []

        for j in range(n_clusters):
            Qjh, Qjl = Q_dd_list[j]
            Wjh, Wjl = W_dd_list[j] if W_dd_list is not None else (W_blocks[j], np.zeros_like(W_blocks[j]))
            Ajh, Ajl = A_dd_list[j] if A_dd_list is not None else (A_blocks[j], np.zeros_like(A_blocks[j]))
            cMQ_dd = _dd_matmul(cM_h, cM_l, Qjh.T, Qjl.T)
            cMQW_dd = _dd_matmul(cMQ_dd[0], cMQ_dd[1], Wjh, Wjl)
            lj_dd = _dd_matmul(cMQW_dd[0], cMQW_dd[1], Ajh, Ajl)
            l_unit_dd.append(lj_dd)
            l_unit_list.append((lj_dd[0] + lj_dd[1])[0, :])

            lQ_dd = _dd_matmul(lj_dd[0], lj_dd[1], Qjh, Qjl)
            rj_dd = _dd_matmul(lQ_dd[0], lQ_dd[1], M_th, M_tl)
            r_dd_list.append(rj_dd)

            Goh, Gol = G_own_dd_list[j]
            gjj_dd = _dd_matmul(cM_h, cM_l, Goh, Gol)
            g_own_list.append((gjj_dd[0] + gjj_dd[1])[0, :])

        col_blocks_unit: List[np.ndarray] = []
        for k in k_order:
            Fkh, Fkl = F_dd_list[k]
            m_k = Fkh.shape[1]
            col_block = np.empty((n_clusters, m_k), dtype=np.float64)
            for j in range(n_clusters):
                if j == k:
                    col_block[j, :] = g_own_list[j]
                else:
                    rf_dd = _dd_matmul(r_dd_list[j][0], r_dd_list[j][1], Fkh, Fkl)
                    col_block[j, :] = -(rf_dd[0] + rf_dd[1])[0, :]
            col_blocks_unit.append(col_block)
        P_norm, tot_p_exp = _accumulate_p_from_col_blocks(col_blocks_unit, n_clusters)
        tr_P_norm = float(np.trace(P_norm))
        tr_P2_norm = float(np.sum(P_norm * P_norm))
        var_work_norm = float(
            _ldexp_safe_scalar(float(vw_dd[0][0, 0]), -tot_p_exp)
            + _ldexp_safe_scalar(float(vw_dd[1][0, 0]), -tot_p_exp)
        )

        if (
            not math.isfinite(var_work_norm)
            or var_work_norm <= 0.0
            or not math.isfinite(tr_P_norm)
            or tr_P_norm <= 0.0
            or not math.isfinite(tr_P2_norm)
            or tr_P2_norm <= 0.0
            or abs(tr_P_norm - var_work_norm) > ESTIMABILITY_REL_TOL * var_work_norm
        ):
            return {
                "estimable": False,
                "non_estimable_reason": "rank_deficient_cluster_subspace",
                "estimate": est,
                "se_cr2": float("nan"),
                "t_stat": float("nan"),
                "df_satt": float("nan"),
                "p_value": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "small_df_warning": None,
            }

        df_satt = (tr_P_norm * tr_P_norm) / tr_P2_norm
        u_raw: List[float] = []
        noise_raw: List[float] = []
        for j in range(n_clusters):
            lj_h, lj_l = l_unit_dd[j]
            eh_j, el_j = e_dd_list[j]
            uj_dd = _dd_matmul(lj_h, lj_l, eh_j[:, None], el_j[:, None])
            u_raw.append(float(uj_dd[0][0, 0] + uj_dd[1][0, 0]))
            yp_j = y_perp_list[j] if y_perp_list is not None else e_blocks[j]
            amp_j = float(np.abs(l_unit_list[j]) @ (np.abs(e_blocks[j]) + np.abs(yp_j) + np.abs(y_blocks[j])))
            noise_raw.append(1024.0 * _EPS_106 * amp_j)
        is_zero_score, se_unit_scaled, u_shift = _eval_scaled_score_se(u_raw, noise_raw)
    else:
        est_eq = float(c_pre @ beta)
        est = est_eq if pre_exp_c == 0 else _ldexp_safe_scalar(est_eq, pre_exp_c)
        est_exp = math.frexp(est_eq)[1] if est_eq != 0.0 else -1075
        rhs_exp = (math.frexp(rhs_f)[1] - pre_exp_c) if rhs_f != 0.0 else -1075
        max_diff_exp = max(est_exp, rhs_exp)
        if max_diff_exp > 400:
            diff_scale_exp = int(max_diff_exp) - 256
            diff_eq = _ldexp_safe_scalar(est_eq, -diff_scale_exp) - _ldexp_safe_scalar(rhs_f, -pre_exp_c - diff_scale_exp)
        else:
            rhs_eq = rhs_f if pre_exp_c == 0 else _ldexp_safe_scalar(rhs_f, -pre_exp_c)
            diff_eq = est_eq - rhs_eq
        c_scale_eq = float(np.max(np.abs(c_pre)))
        _, exp_c = math.frexp(c_scale_eq)
        c_unit = _ldexp_safe_array(c_pre, -exp_c)
        var_work_raw = float(c_unit @ vcov_model @ c_unit)
        P_norm, tot_p_exp = _compute_p_matrix_single_scaled(
            c_vec=c_unit,
            M_bread=M_bread,
            K_phi=K_phi,
            X_blocks=X_blocks,
            W_blocks=W_blocks,
            Phi_half_blocks=Phi_half_blocks,
            A_blocks=A_blocks,
            H_comp_blocks=h_blocks,
            G_score_own_blocks=G_score_own_blocks,
        )
        tr_P_norm = float(np.trace(P_norm))
        tr_P2_norm = float(np.sum(P_norm * P_norm))
        var_work_norm = _ldexp_safe_scalar(var_work_raw, -tot_p_exp)
        if (
            not math.isfinite(var_work_norm)
            or var_work_norm <= 0.0
            or not math.isfinite(tr_P_norm)
            or tr_P_norm <= 0.0
            or not math.isfinite(tr_P2_norm)
            or tr_P2_norm <= 0.0
            or abs(tr_P_norm - var_work_norm) > ESTIMABILITY_REL_TOL * var_work_norm
        ):
            return {
                "estimable": False,
                "non_estimable_reason": "rank_deficient_cluster_subspace",
                "estimate": est,
                "se_cr2": float("nan"),
                "t_stat": float("nan"),
                "df_satt": float("nan"),
                "p_value": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "small_df_warning": None,
            }
        df_satt = (tr_P_norm * tr_P_norm) / tr_P2_norm
        cM_unit = c_unit @ M_bread
        l_unit_list = [((cM_unit @ X_j.T) @ W_j) @ A_j for X_j, W_j, A_j in zip(X_blocks, W_blocks, A_blocks)]
        u_raw_fb = [float(l_j @ e_j) for l_j, e_j in zip(l_unit_list, e_blocks)]
        noise_raw_fb = [
            SCORE_NOISE_EPS_MULT * float(np.abs(l_j) @ (np.abs(e_j) + np.abs(yr_j)))
            for l_j, e_j, yr_j in zip(l_unit_list, e_blocks, y_refs)
        ]
        is_zero_score, se_unit_scaled, u_shift = _eval_scaled_score_se(u_raw_fb, noise_raw_fb)

    tot_exp_c = int(pre_exp_c) + int(exp_c)
    half_p_exp, rem_p_exp = divmod(int(tot_p_exp), 2)
    rt_work_norm = math.sqrt(math.ldexp(var_work_norm, rem_p_exp))
    se_model_eq = _ldexp_safe_scalar(rt_work_norm, exp_c + half_p_exp)
    se_model_c = _ldexp_safe_scalar(rt_work_norm, tot_exp_c + half_p_exp)
    se_unit = 0.0 if is_zero_score else _ldexp_safe_scalar(se_unit_scaled, u_shift)
    se_cr2_eq = 0.0 if is_zero_score else _ldexp_safe_scalar(se_unit_scaled, u_shift + exp_c)
    se_cr2 = 0.0 if is_zero_score else _ldexp_safe_scalar(se_unit_scaled, u_shift + tot_exp_c)

    # ISS-63: Withhold unconditional contrast inference when estimate, working-model SE, CR2 SE,
    # or Satterthwaite df vary across feasible allocations along an unfixed flat heterogeneity ridge
    comp_fits = reparam_cache.get("ridge_companion_fits") if isinstance(reparam_cache, dict) else None
    if comp_fits:
        for comp_fit in comp_fits:
            comp_inf = evaluate_single_contrast_inference(
                c_vec=c_pre,
                rhs=0.0,
                ci_level=ci_level,
                beta=comp_fit.beta,
                vcov_cr2=comp_fit.vcov_cr2,
                vcov_model=comp_fit.vcov_model,
                M_bread=comp_fit.M_bread,
                K_phi=comp_fit.K_phi,
                X_blocks=comp_fit.X_blocks,
                y_blocks=comp_fit.y_blocks,
                e_blocks=comp_fit.e_blocks,
                W_blocks=comp_fit.W_blocks,
                Phi_half_blocks=comp_fit.Phi_half_blocks,
                A_blocks=comp_fit.A_cr2_blocks,
                H_comp_blocks=comp_fit.H_comp_blocks,
                y_ref_blocks=comp_fit.y_ref_blocks,
                G_score_own_blocks=comp_fit.G_score_own_blocks,
                reparam_cache=comp_fit._reparam_cache,
                _skip_col_equil=True,
            )
            comp_zero = comp_inf["non_estimable_reason"] == "zero_cluster_score_variance"
            comp_bad_struct = (not comp_inf["estimable"]) and (not comp_zero)
            comp_se = 0.0 if comp_zero else float(comp_inf["se_cr2"])
            comp_se_mod = float(comp_inf.get("se_model_c", float("nan")))
            comp_df = float(comp_inf["df_satt"])
            max_se = max(se_cr2_eq, comp_se if math.isfinite(comp_se) else 0.0)
            max_se_mod = max(se_model_eq, comp_se_mod if math.isfinite(comp_se_mod) else 0.0, 1e-300)
            est_tol = 1e-10 * max(1.0, abs(est_eq), abs(float(comp_inf["estimate"])), max_se)
            se_tol = 1e-10 * max(max_se, 1e-300)
            df_tol = 1e-9 * max(1.0, df_satt)
            if (
                comp_bad_struct
                or (not math.isfinite(comp_se_mod) or abs(comp_se_mod - se_model_eq) > 1e-10 * max_se_mod)
                or (comp_zero != is_zero_score)
                or abs(float(comp_inf["estimate"]) - est_eq) > est_tol
                or (not is_zero_score and (not math.isfinite(comp_se) or abs(comp_se - se_cr2_eq) > se_tol))
                or (not math.isfinite(comp_df) or abs(comp_df - df_satt) > df_tol)
            ):
                return {
                    "estimable": False,
                    "non_estimable_reason": "allocation_dependent_on_heterogeneity_ridge",
                    "estimate": est,
                    "se_model_c": se_model_c,
                    "se_cr2": float("nan"),
                    "t_stat": float("nan"),
                    "df_satt": float("nan"),
                    "p_value": float("nan"),
                    "ci_lower": float("nan"),
                    "ci_upper": float("nan"),
                    "small_df_warning": None,
                }

    if is_zero_score:
        return {
            "estimable": False,
            "non_estimable_reason": "zero_cluster_score_variance",
            "estimate": est,
            "se_model_c": se_model_c,
            "se_cr2": 0.0,
            "t_stat": float("nan"),
            "df_satt": df_satt,
            "p_value": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "small_df_warning": None,
        }

    if u_shift == 0:
        diff_unit_s = _ldexp_safe_scalar(diff_eq, -exp_c)
        t_scaled = diff_unit_s / se_unit
        if diff_scale_exp == 0:
            t_stat = t_scaled
            p_val = float(_student_t_two_sided_pval(abs(t_stat), df_satt))
            log_t_abs = math.log(abs(t_stat)) if t_stat != 0.0 else float("-inf")
        else:
            t_stat = _ldexp_safe_scalar(t_scaled, diff_scale_exp)
            if t_scaled == 0.0:
                p_val = 1.0
                log_t_abs = float("-inf")
            else:
                log_t_abs = math.log(abs(t_scaled)) + float(diff_scale_exp) * math.log(2.0)
                p_val = float(_betainc_from_log_ratio(0.5 * df_satt, 0.5, math.log(df_satt) - 2.0 * log_t_abs))
        t_crit = float(_student_t_crit_level(ci_level, df_satt))
        est_unit_out = _ldexp_safe_scalar(est_eq, -exp_c)
        se_unit_out = se_unit
        tot_exp_out = tot_exp_c
        half_w_unit = t_crit * se_unit
        ci_low = _ldexp_safe_scalar(est_unit_out - half_w_unit, tot_exp_c) if math.isfinite(t_crit) else float("nan")
        ci_high = _ldexp_safe_scalar(est_unit_out + half_w_unit, tot_exp_c) if math.isfinite(t_crit) else float("nan")
    else:
        if diff_eq == 0.0:
            t_stat = 0.0
            p_val = 1.0
            log_t_abs = float("-inf")
        else:
            dm, de = math.frexp(diff_eq)
            t_mant = dm / se_unit_scaled
            t_tot_exp = int(de) - int(exp_c) - int(u_shift) + int(diff_scale_exp)
            t_stat = _ldexp_safe_scalar(t_mant, t_tot_exp)
            log_t_abs = math.log(abs(t_mant)) + float(t_tot_exp) * math.log(2.0)
            p_val = float(_betainc_from_log_ratio(0.5 * df_satt, 0.5, math.log(df_satt) - 2.0 * log_t_abs))
        t_crit = float(_student_t_crit_level(ci_level, df_satt))
        e_est_u = (math.frexp(est_eq)[1] - int(exp_c)) if est_eq != 0.0 else -2000
        e_se_u = (math.frexp(se_unit_scaled)[1] + int(u_shift)) if se_unit_scaled > 0.0 else -2000
        ci_shift = int(max(e_est_u, e_se_u))
        est_unit_out = _ldexp_safe_scalar(est_eq, -exp_c - ci_shift)
        se_unit_out = _ldexp_safe_scalar(se_unit_scaled, u_shift - ci_shift)
        tot_exp_out = tot_exp_c + ci_shift
        ci_low = (
            _ldexp_safe_scalar(est_unit_out - t_crit * se_unit_out, tot_exp_out)
            if math.isfinite(t_crit)
            else float("nan")
        )
        ci_high = (
            _ldexp_safe_scalar(est_unit_out + t_crit * se_unit_out, tot_exp_out)
            if math.isfinite(t_crit)
            else float("nan")
        )
    small_flag = bool(df_satt < DF_WARNING_THRESHOLD)
    if not (math.isfinite(t_crit) and math.isfinite(ci_low) and math.isfinite(ci_high)):
        return {
            "estimable": False,
            "non_estimable_reason": "numerical_interval_overflow",
            "estimate": est,
            "se_model_c": se_model_c,
            "se_cr2": se_cr2,
            "t_stat": t_stat,
            "log_t_abs": log_t_abs,
            "df_satt": df_satt,
            "p_value": p_val,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "small_df_warning": small_flag,
        }

    return {
        "estimable": True,
        "non_estimable_reason": None,
        "estimate": est,
        "se_model_c": se_model_c,
        "se_cr2": se_cr2,
        "est_unit": est_unit_out,
        "se_unit": se_unit_out,
        "tot_exp_c": tot_exp_out,
        "t_stat": t_stat,
        "log_t_abs": log_t_abs,
        "df_satt": df_satt,
        "p_value": p_val,
        "ci_lower": ci_low,
        "ci_upper": ci_high,
        "small_df_warning": small_flag,
    }


def contrast_test(
    result: CR2MetaResult,
    c: Sequence[float],
    rhs: float = 0.0,
    ci_level: Optional[float] = None,
) -> ContrastResult:
    """Test single linear contrast H0: c^T beta = rhs using CR2 and Satterthwaite df."""
    c_arr = np.asarray(c, dtype=np.float64).reshape(-1)
    if c_arr.size != result.n_params:
        raise ValueError(f"Contrast vector length ({c_arr.size}) must match p={result.n_params}.")
    if not np.all(np.isfinite(c_arr)):
        raise ValueError("Contrast vector 'c' contains non-finite values.")
    if np.all(c_arr == 0.0):
        raise ValueError("Contrast vector 'c' must be non-zero.")
    if isinstance(rhs, bool) or not isinstance(rhs, (int, float, np.number)) or not math.isfinite(float(rhs)):
        raise ValueError("Null hypothesis value 'rhs' must be a finite scalar.")

    level = result.ci_level if ci_level is None else _validate_ci_level(ci_level, "ci_level")
    inf = evaluate_single_contrast_inference(
        c_vec=c_arr,
        rhs=float(rhs),
        ci_level=level,
        beta=result.beta,
        vcov_cr2=result.vcov_cr2,
        vcov_model=result.vcov_model,
        M_bread=result.M_bread,
        K_phi=result.K_phi,
        X_blocks=result.X_blocks,
        y_blocks=result.y_blocks,
        e_blocks=result.e_blocks,
        W_blocks=result.W_blocks,
        Phi_half_blocks=result.Phi_half_blocks,
        A_blocks=result.A_cr2_blocks,
        H_comp_blocks=result.H_comp_blocks,
        y_ref_blocks=result.y_ref_blocks,
        G_score_own_blocks=result.G_score_own_blocks,
        reparam_cache=result._reparam_cache,
    )

    return ContrastResult(
        contrast=c_arr,
        rhs=float(rhs),
        estimable=inf["estimable"],
        non_estimable_reason=inf["non_estimable_reason"],
        estimate=inf["estimate"],
        se_cr2=inf["se_cr2"],
        t_stat=inf["t_stat"],
        df_satt=inf["df_satt"],
        p_value=inf["p_value"],
        ci_lower=inf["ci_lower"],
        ci_upper=inf["ci_upper"],
        ci_level=level,
        small_df_warning=inf["small_df_warning"],
    )


def wald_test_ahz(
    result: CR2MetaResult,
    C: np.ndarray,
    d: Optional[Sequence[float]] = None,
) -> WaldAHZResult:
    """Perform basis-invariant Tipton & Pustejovsky (2015) AHZ multi-parameter Wald F-test H0: C beta = d."""
    C_mat = np.asarray(C, dtype=np.float64)
    if C_mat.ndim == 1:
        C_mat = C_mat.reshape(1, -1)
    if C_mat.ndim != 2 or C_mat.shape[1] != result.n_params:
        raise ValueError(f"Constraint matrix 'C' must have shape (q, {result.n_params}).")
    if not np.all(np.isfinite(C_mat)):
        raise ValueError("Constraint matrix 'C' contains non-finite values.")
    q = int(C_mat.shape[0])
    if q < 1:
        raise ValueError("Constraint matrix 'C' must have at least q >= 1 row.")

    if d is None:
        d_vec = np.zeros(q, dtype=np.float64)
    else:
        d_vec = np.asarray(d, dtype=np.float64).reshape(-1)
        if d_vec.size != q:
            raise ValueError(f"Null vector 'd' must have length q={q}.")
        if not np.all(np.isfinite(d_vec)):
            raise ValueError("Null vector 'd' contains non-finite values.")

    row_max = np.max(np.abs(C_mat), axis=1)
    if np.any(row_max == 0.0):
        raise ValueError("Constraint matrix 'C' contains an identically zero row.")
    res, _ = _eval_wald_ahz_core(result, C_mat, d_vec)
    return res


def _eval_wald_ahz_core(
    result: CR2MetaResult,
    C_mat: np.ndarray,
    d_vec: np.ndarray,
) -> Tuple[WaldAHZResult, float]:
    """Internal AHZ evaluator returning (WaldAHZResult, log_Q) for overflow-safe ridge checks (ISS-05, ISS-65)."""
    q = int(C_mat.shape[0])
    # ISS-02: Exact 1-row consistency (F = t^2, eta_AHZ = df_Satt, identical availability)
    if q == 1:
        inf_1 = evaluate_single_contrast_inference(
            c_vec=C_mat[0, :],
            rhs=float(d_vec[0]),
            ci_level=result.ci_level,
            beta=result.beta,
            vcov_cr2=result.vcov_cr2,
            vcov_model=result.vcov_model,
            M_bread=result.M_bread,
            K_phi=result.K_phi,
            X_blocks=result.X_blocks,
            y_blocks=result.y_blocks,
            e_blocks=result.e_blocks,
            W_blocks=result.W_blocks,
            Phi_half_blocks=result.Phi_half_blocks,
            A_blocks=result.A_cr2_blocks,
            H_comp_blocks=result.H_comp_blocks,
            y_ref_blocks=result.y_ref_blocks,
            G_score_own_blocks=result.G_score_own_blocks,
            reparam_cache=result._reparam_cache,
        )
        df_1 = float(inf_1["df_satt"])
        ci_only_overflow = inf_1["non_estimable_reason"] == "numerical_interval_overflow"
        if (not inf_1["estimable"]) and (not ci_only_overflow):
            return (
                WaldAHZResult(
                    C_matrix=C_mat,
                    d_vector=d_vec,
                    q_num_df=1,
                    estimable=False,
                    non_estimable_reason=inf_1["non_estimable_reason"],
                    Q_wald=float("nan"),
                    F_stat=float("nan"),
                    wishart_df=df_1,
                    eta_ahz=df_1,
                    p_value=float("nan"),
                    small_df_warning=None,
                ),
                float("nan"),
            )
        t_1 = float(inf_1["t_stat"])
        log_t_1 = float(inf_1.get("log_t_abs", math.log(abs(t_1)) if t_1 != 0.0 else float("-inf")))
        log_q_1 = 2.0 * log_t_1
        q_1 = t_1 * t_1
        p_1 = float(inf_1["p_value"])
        return (
            WaldAHZResult(
                C_matrix=C_mat,
                d_vector=d_vec,
                q_num_df=1,
                estimable=True,
                non_estimable_reason=None,
                Q_wald=q_1,
                F_stat=q_1,
                wishart_df=df_1,
                eta_ahz=df_1,
                p_value=p_1,
                small_df_warning=bool(df_1 < DF_WARNING_THRESHOLD),
            ),
            log_q_1,
        )

    raw_row_max = np.max(np.abs(C_mat), axis=1)
    if np.any(raw_row_max == 0.0):
        raise ValueError("Constraint matrix 'C' contains an identically zero row.")
    raw_exps = np.array([math.frexp(float(rm))[1] for rm in raw_row_max], dtype=np.int64)
    C_row_eq = _ldexp_safe_array(C_mat, -raw_exps[:, None])
    rank_c_input = _dd_pivoted_col_rank_blocks([C_row_eq.T], rel_tol=1e-25)
    if rank_c_input < q:
        raise ValueError(f"Constraint matrix 'C' must have full row rank (rank={rank_c_input} < q={q}).")

    col_sc_ahz = (
        result._reparam_cache.get("col_scale_exp")
        if result._reparam_cache is not None
        else None
    )
    if col_sc_ahz is not None and bool(np.any(np.asarray(col_sc_ahz) != 0)):
        cs_ahz = np.asarray(col_sc_ahz, dtype=np.int64)
        eff_exps = np.array(
            [
                max(
                    math.frexp(abs(float(C_mat[r_i, a])))[1] - int(cs_ahz[a])
                    for a in range(C_mat.shape[1])
                    if C_mat[r_i, a] != 0.0
                )
                for r_i in range(q)
            ],
            dtype=np.int64,
        )
        pre_exps = np.where((eff_exps < -400) | (eff_exps > 400), eff_exps, 0)
        C_pre = _ldexp_safe_array(C_mat, -pre_exps[:, None] - cs_ahz[None, :])
    else:
        pre_exps = np.where((raw_exps < -500) | (raw_exps > 500), raw_exps, 0)
        C_pre = C_mat if not np.any(pre_exps != 0) else _ldexp_safe_array(C_mat, -pre_exps[:, None])
    diff_scale_exp = 0

    n_clusters = result.n_clusters
    if len(result.H_comp_blocks) == n_clusters and len(result.y_ref_blocks) == n_clusters:
        h_blocks = result.H_comp_blocks
        y_refs = result.y_ref_blocks
    else:
        gls_aux = _compute_gls_and_projectors(result.X_blocks, result.y_blocks, result.W_blocks)
        h_blocks = gls_aux["H_comp_blocks"]
        y_refs = gls_aux["y_ref_blocks"]
    del y_refs

    if result._reparam_cache is not None:
        rc = result._reparam_cache
        R_inv_h, R_inv_l = rc["R_inv_dd"]
        gam_h, gam_l = rc["gamma_hat_dd"]
        Ct_h, Ct_l = _dd_matmul(C_pre, np.zeros_like(C_pre), R_inv_h, R_inv_l)
        cg_h, cg_l = _dd_matmul(Ct_h, Ct_l, gam_h[:, None], gam_l[:, None])
        cg_f = (cg_h + cg_l)[:, 0]
        max_diff_exp = -1075
        for r_i in range(q):
            if cg_f[r_i] != 0.0:
                max_diff_exp = max(max_diff_exp, math.frexp(float(cg_f[r_i]))[1])
            if d_vec[r_i] != 0.0:
                max_diff_exp = max(max_diff_exp, math.frexp(float(d_vec[r_i]))[1] - int(pre_exps[r_i]))
        if max_diff_exp > 400:
            diff_scale_exp = int(max_diff_exp) - 256
            cg_sh = _ldexp_safe_array(cg_h[:, 0], -diff_scale_exp)
            cg_sl = _ldexp_safe_array(cg_l[:, 0], -diff_scale_exp)
            d_pre_s = _ldexp_safe_array(d_vec, -pre_exps - diff_scale_exp)
            raw_diff_dd = _dd_sub(cg_sh, cg_sl, d_pre_s, np.zeros_like(d_pre_s))
        else:
            d_pre = d_vec if not np.any(pre_exps != 0) else _ldexp_safe_array(d_vec, -pre_exps)
            raw_diff_dd = _dd_sub(cg_h[:, 0], cg_l[:, 0], d_pre, np.zeros_like(d_pre))
        Vm_h, Vm_l = rc["Vmod_tilde_dd"]
        M_th, M_tl = rc["M_tilde_dd"]
        Q_dd_list = rc["Q_blocks_dd"]
        F_dd_list = rc["F_tilde_dd"]
        G_own_dd_list = rc["G_tilde_score_own_dd_blocks"]
        e_dd_list = rc["e_dd_blocks"]
        W_dd_list = rc.get("W_dd_blocks")
        A_dd_list = rc.get("A_cr2_dd_blocks")
        y_perp_list = rc.get("y_perp_blocks")
    else:
        Ct_h, Ct_l = C_pre.copy(), np.zeros_like(C_pre)
        cg_f = C_pre @ result.beta
        max_diff_exp = -1075
        for r_i in range(q):
            if cg_f[r_i] != 0.0:
                max_diff_exp = max(max_diff_exp, math.frexp(float(cg_f[r_i]))[1])
            if d_vec[r_i] != 0.0:
                max_diff_exp = max(max_diff_exp, math.frexp(float(d_vec[r_i]))[1] - int(pre_exps[r_i]))
        if max_diff_exp > 400:
            diff_scale_exp = int(max_diff_exp) - 256
            raw_diff_dd = (
                _ldexp_safe_array(cg_f, -diff_scale_exp) - _ldexp_safe_array(d_vec, -pre_exps - diff_scale_exp),
                np.zeros_like(d_vec),
            )
        else:
            d_pre = d_vec if not np.any(pre_exps != 0) else _ldexp_safe_array(d_vec, -pre_exps)
            raw_diff_dd = (cg_f - d_pre, np.zeros_like(d_vec))
        Vm_h, Vm_l = result.vcov_model.copy(), np.zeros_like(result.vcov_model)
        M_th, M_tl = result.M_bread.copy(), np.zeros_like(result.M_bread)
        Q_dd_list = [(X_j, np.zeros_like(X_j)) for X_j in result.X_blocks]
        F_dd_list = [
            ((X_k.T @ W_k) @ Ph_k, np.zeros((result.n_params, X_k.shape[0])))
            for X_k, W_k, Ph_k in zip(result.X_blocks, result.W_blocks, result.Phi_half_blocks)
        ]
        G_own_dd_list = (
            [(G_j, np.zeros_like(G_j)) for G_j in result.G_score_own_blocks]
            if len(result.G_score_own_blocks) == n_clusters
            else []
        )
        e_dd_list = [(e_j, np.zeros_like(e_j)) for e_j in result.e_blocks]
        W_dd_list = None
        A_dd_list = None
        y_perp_list = None

    row_max_w = np.max(np.abs(Ct_h + Ct_l), axis=1)
    if np.any(row_max_w == 0.0):
        raise ValueError("Constraint matrix 'C' contains an identically zero row.")
    row_exps = np.array([math.frexp(float(rm))[1] for rm in row_max_w], dtype=np.int64)
    Cr_h = _ldexp_safe_array(Ct_h, -row_exps[:, None])
    Cr_l = _ldexp_safe_array(Ct_l, -row_exps[:, None])
    diff_rh = _ldexp_safe_array(raw_diff_dd[0], -row_exps)
    diff_rl = _ldexp_safe_array(raw_diff_dd[1], -row_exps)
    diff_rh, diff_rl, diff_scale_exp = _renorm_dd_vec(diff_rh, diff_rl, diff_scale_exp)

    # ISS-05 + ISS-02 + ISS-73: 106-bit working-metric orthonormalization of C_row without squaring C_w
    Vmh_dd, Vmih_dd, _, _ = _dd_spd_roots_and_spectrum(Vm_h, Vm_l)
    Cw_h, Cw_l = _dd_matmul(Cr_h, Cr_l, Vmh_dd[0], Vmh_dd[1])
    cw_row_max = np.max(np.abs(Cw_h + Cw_l), axis=1)
    if np.any(cw_row_max == 0.0):
        return (
            WaldAHZResult(
                C_matrix=C_mat,
                d_vector=d_vec,
                q_num_df=q,
                estimable=False,
                non_estimable_reason="unresolved_constraint_rank",
                Q_wald=float("nan"),
                F_stat=float("nan"),
                wishart_df=float("nan"),
                eta_ahz=float("nan"),
                p_value=float("nan"),
                small_df_warning=None,
            ),
            float("nan"),
        )
    cw_exps = np.array([math.frexp(float(rm))[1] for rm in cw_row_max], dtype=np.int64)
    Cw_h = _ldexp_safe_array(Cw_h, -cw_exps[:, None])
    Cw_l = _ldexp_safe_array(Cw_l, -cw_exps[:, None])
    diff_wh = _ldexp_safe_array(diff_rh, -cw_exps)
    diff_wl = _ldexp_safe_array(diff_rl, -cw_exps)
    diff_wh, diff_wl, diff_scale_exp = _renorm_dd_vec(diff_wh, diff_wl, diff_scale_exp)

    # Column-Jacobi on C_w^T in R^{p x q}: C_w^T = V_sub^T @ diag(s_c) @ U_c^T
    Uc_h, Uc_l, sc_h, sc_l = _dd_col_jacobi(Cw_h.T, Cw_l.T, max_sweeps=40)
    sc_f = sc_h + sc_l
    if sc_f.size < q or float(sc_f[-1]) <= 1e-24 * float(sc_f[0]):
        return (
            WaldAHZResult(
                C_matrix=C_mat,
                d_vector=d_vec,
                q_num_df=q,
                estimable=False,
                non_estimable_reason="unresolved_constraint_rank",
                Q_wald=float("nan"),
                F_stat=float("nan"),
                wishart_df=float("nan"),
                eta_ahz=float("nan"),
                p_value=float("nan"),
                small_df_warning=None,
            ),
            float("nan"),
        )

    inv_sc_h = np.zeros(q, dtype=np.float64)
    inv_sc_l = np.zeros(q, dtype=np.float64)
    for r_i in range(q):
        inv_sc_h[r_i], inv_sc_l[r_i] = _dd_div(1.0, 0.0, float(sc_h[r_i]), float(sc_l[r_i]))
    # V_sub^T = C_w^T @ U_c @ diag(1 / s_c) -> V_sub = diag(1 / s_c) @ U_c^T @ C_w
    UtCw_h, UtCw_l = _dd_matmul(Uc_h.T, Uc_l.T, Cw_h, Cw_l)
    Vsub_h, Vsub_l = _dd_mul(UtCw_h, UtCw_l, inv_sc_h[:, None], inv_sc_l[:, None])
    Corth_h, Corth_l = _dd_matmul(Vsub_h, Vsub_l, Vmih_dd[0], Vmih_dd[1])
    Ut_diff_h, Ut_diff_l = _dd_matmul(Uc_h.T, Uc_l.T, diff_wh[:, None], diff_wl[:, None])
    diff_orth_h, diff_orth_l = _dd_mul(Ut_diff_h[:, 0], Ut_diff_l[:, 0], inv_sc_h, inv_sc_l)
    diff_orth_h, diff_orth_l, diff_scale_exp = _renorm_dd_vec(diff_orth_h, diff_orth_l, diff_scale_exp)

    CM_h, CM_l = _dd_matmul(Corth_h, Corth_l, M_th, M_tl)
    f_norms = _common_scaled_sq_norms([Fh for Fh, _ in F_dd_list])
    k_order = sorted(range(n_clusters), key=lambda k: (f_norms[k], k))

    L_raw_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    R_raw_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    G_own_raw: List[np.ndarray] = []

    use_g_own = len(G_own_dd_list) == n_clusters
    for j in range(n_clusters):
        Qjh, Qjl = Q_dd_list[j]
        Wjh, Wjl = W_dd_list[j] if W_dd_list is not None else (result.W_blocks[j], np.zeros_like(result.W_blocks[j]))
        Phi_half_j = result.Phi_half_blocks[j]
        Ajh, Ajl = A_dd_list[j] if A_dd_list is not None else (result.A_cr2_blocks[j], np.zeros_like(result.A_cr2_blocks[j]))
        H_comp_j = h_blocks[j]

        cmq_dd = _dd_matmul(CM_h, CM_l, Qjh.T, Qjl.T)
        cmqw_dd = _dd_matmul(cmq_dd[0], cmq_dd[1], Wjh, Wjl)
        L_dd = _dd_matmul(cmqw_dd[0], cmqw_dd[1], Ajh, Ajl)
        lQ_dd = _dd_matmul(L_dd[0], L_dd[1], Qjh, Qjl)
        R_dd_j = _dd_matmul(lQ_dd[0], lQ_dd[1], M_th, M_tl)
        if use_g_own:
            Goh, Gol = G_own_dd_list[j]
            gjj_dd = _dd_matmul(CM_h, CM_l, Goh, Gol)
            G_jj = gjj_dd[0] + gjj_dd[1]
        else:
            G_jj = ((L_dd[0] + L_dd[1]) @ H_comp_j) @ Phi_half_j

        L_raw_dd.append(L_dd)
        R_raw_dd.append(R_dd_j)
        G_own_raw.append(G_jj)

    G_raw: List[np.ndarray] = []
    G_raw_dd: List[Tuple[np.ndarray, np.ndarray]] = []
    for j in range(n_clusters):
        pieces_h: List[np.ndarray] = []
        pieces_l: List[np.ndarray] = []
        for k in k_order:
            if k == j:
                if use_g_own:
                    Goh, Gol = G_own_dd_list[j]
                    gjj_dd = _dd_matmul(CM_h, CM_l, Goh, Gol)
                    pieces_h.append(gjj_dd[0])
                    pieces_l.append(gjj_dd[1])
                else:
                    pieces_h.append(G_own_raw[j])
                    pieces_l.append(np.zeros_like(G_own_raw[j]))
            else:
                Fkh, Fkl = F_dd_list[k]
                rf_dd = _dd_matmul(R_raw_dd[j][0], R_raw_dd[j][1], Fkh, Fkl)
                pieces_h.append(-rf_dd[0])
                pieces_l.append(-rf_dd[1])
        Gh_j = np.hstack(pieces_h)
        Gl_j = np.hstack(pieces_l)
        G_raw_dd.append((Gh_j, Gl_j))
        G_raw.append(Gh_j + Gl_j)

    g_norms = _common_scaled_sq_norms(G_raw)
    j_order = sorted(range(n_clusters), key=lambda j: (g_norms[j], j))

    Om_h = np.zeros((q, q), dtype=np.float64)
    Om_l = np.zeros((q, q), dtype=np.float64)
    for j in j_order:
        Gh_j, Gl_j = G_raw_dd[j]
        Om_h, Om_l = _dd_add(Om_h, Om_l, *_dd_matmul(Gh_j, Gl_j, Gh_j.T, Gl_j.T))
    Om_h, Om_l = _dd_sym(Om_h, Om_l)
    Omega = 0.5 * ((Om_h + Om_l) + (Om_h + Om_l).T)

    # Structural estimability check: under C_orth, Omega_model == I_q
    if float(np.max(np.abs(Omega - np.eye(q, dtype=np.float64)))) > ESTIMABILITY_REL_TOL:
        return WaldAHZResult(
            C_matrix=C_mat,
            d_vector=d_vec,
            q_num_df=q,
            estimable=False,
            non_estimable_reason="rank_deficient_cluster_subspace",
            Q_wald=float("nan"),
            F_stat=float("nan"),
            wishart_df=float("nan"),
            eta_ahz=float("nan"),
            p_value=float("nan"),
            small_df_warning=None,
        )

    _, rank_omega = sym_inv_sqrt(Omega, rel_tol=1e-11)
    if rank_omega < q:
        return WaldAHZResult(
            C_matrix=C_mat,
            d_vector=d_vec,
            q_num_df=q,
            estimable=False,
            non_estimable_reason="rank_deficient_cluster_subspace",
            Q_wald=float("nan"),
            F_stat=float("nan"),
            wishart_df=float("nan"),
            eta_ahz=float("nan"),
            p_value=float("nan"),
            small_df_warning=None,
        )

    # 106-bit inverse square root of Omega (near I_q) via 3 Newton-Schulz iterations starting from float64 sym_inv_sqrt
    W_om0, _ = sym_inv_sqrt(Omega, rel_tol=1e-11)
    Wom_h, Wom_l = W_om0.copy(), np.zeros_like(W_om0)
    three_I_h = 3.0 * np.eye(q, dtype=np.float64)
    zero_q = np.zeros((q, q), dtype=np.float64)
    for _ in range(3):
        w2_dd = _dd_matmul(Wom_h, Wom_l, Wom_h, Wom_l)
        ow2_dd = _dd_matmul(Om_h, Om_l, w2_dd[0], w2_dd[1])
        rem_dd = _dd_sub(three_I_h, zero_q, ow2_dd[0], ow2_dd[1])
        prod_dd = _dd_matmul(Wom_h, Wom_l, rem_dd[0], rem_dd[1])
        Wom_h, Wom_l = _dd_sym(0.5 * prod_dd[0], 0.5 * prod_dd[1])

    # 106-bit Wishart variance sum so eta_ahz = nu - q + 1 preserves full precision when nu -> (q - 1)^+ (ISS-02)
    G_std_dd = [_dd_matmul(Wom_h, Wom_l, Gh_j, Gl_j) for Gh_j, Gl_j in G_raw_dd]
    All_G_h = np.vstack([Gsj_h for Gsj_h, _ in G_std_dd])
    All_G_l = np.vstack([Gsj_l for _, Gsj_l in G_std_dd])
    BigP_h, BigP_l = _dd_matmul(All_G_h, All_G_l, All_G_h.T, All_G_l.T)
    var_dd_terms: List[Tuple[float, int, int, float, float]] = []
    for j in range(n_clusters):
        rj0, rj1 = j * q, (j + 1) * q
        for l in range(n_clusters):
            cl0, cl1 = l * q, (l + 1) * q
            Pjl_h = BigP_h[rj0:rj1, cl0:cl1]
            Pjl_l = BigP_l[rj0:rj1, cl0:cl1]
            tr_h, tr_l = 0.0, 0.0
            for d_i in range(q):
                tr_h, tr_l = _dd_add(tr_h, tr_l, float(Pjl_h[d_i, d_i]), float(Pjl_l[d_i, d_i]))
            tr_sq_h, tr_sq_l = _dd_mul(tr_h, tr_l, tr_h, tr_l)
            p2_h, p2_l = _dd_mul(Pjl_h, Pjl_l, Pjl_h.T, Pjl_l.T)
            trp2_h, trp2_l = 0.0, 0.0
            for r_i in range(q):
                for c_i in range(q):
                    trp2_h, trp2_l = _dd_add(trp2_h, trp2_l, float(p2_h[r_i, c_i]), float(p2_l[r_i, c_i]))
            term_h, term_l = _dd_add(tr_sq_h, tr_sq_l, trp2_h, trp2_l)
            var_dd_terms.append((abs(term_h + term_l), j, l, term_h, term_l))
    var_dd_terms.sort(key=lambda t: (t[0], t[1], t[2]))
    tvh, tvl = 0.0, 0.0
    for _, _, _, term_h, term_l in var_dd_terms:
        tvh, tvl = _dd_add(tvh, tvl, term_h, term_l)

    if tvh + tvl > 0.0:
        wdf_h, wdf_l = _dd_div(float(q * (q + 1)), 0.0, tvh, tvl)
        eta_h, eta_l = _dd_sub(wdf_h, wdf_l, float(q - 1), 0.0)
        wishart_df = float(wdf_h + wdf_l)
        eta_ahz = float(eta_h + eta_l)
    else:
        wishart_df = float("nan")
        eta_ahz = float("nan")

    # ISS-02: Un-squared 106-bit column-Jacobi score factor rank & fitted-coordinate cancellation check
    L_std_dd = [_dd_matmul(Wom_h, Wom_l, Lh_j, Ll_j) for Lh_j, Ll_j in L_raw_dd]
    S_obs_hi = np.zeros((n_clusters, q), dtype=np.float64)
    S_obs_lo = np.zeros((n_clusters, q), dtype=np.float64)
    for j in range(n_clusters):
        Lsh_j, Lsl_j = L_std_dd[j]
        eh_j, el_j = e_dd_list[j]
        uh, ul = _dd_matmul(Lsh_j, Lsl_j, eh_j[:, None], el_j[:, None])
        S_obs_hi[j, :] = uh[:, 0]
        S_obs_lo[j, :] = ul[:, 0]

    W_obs_h, W_obs_l, sig_obs_h, sig_obs_l = _dd_col_jacobi(S_obs_hi, S_obs_lo)
    W_obs = W_obs_h + W_obs_l
    sig_obs = sig_obs_h + sig_obs_l

    is_zero_score_ahz = bool(np.any(sig_obs <= 0.0))
    if not is_zero_score_ahz:
        for r_idx in range(q):
            wh_dir = W_obs_h[:, r_idx]
            wl_dir = W_obs_l[:, r_idx]
            u_dir_raw: List[float] = []
            noise_dir_raw: List[float] = []
            for j in range(n_clusters):
                Lsh_j, Lsl_j = L_std_dd[j]
                ldir_dd = _dd_matmul(wh_dir[None, :], wl_dir[None, :], Lsh_j, Lsl_j)
                eh_j, el_j = e_dd_list[j]
                uj_dd = _dd_matmul(ldir_dd[0], ldir_dd[1], eh_j[:, None], el_j[:, None])
                u_dir_raw.append(float(uj_dd[0][0, 0] + uj_dd[1][0, 0]))
                ldir_f = (ldir_dd[0] + ldir_dd[1])[0, :]
                yp_j = y_perp_list[j] if y_perp_list is not None else result.e_blocks[j]
                amp_j = float(np.abs(ldir_f) @ (np.abs(result.e_blocks[j]) + np.abs(yp_j) + np.abs(result.y_blocks[j])))
                noise_dir_raw.append(1024.0 * _EPS_106 * amp_j)
            deg_dir, _, _ = _eval_scaled_score_se(u_dir_raw, noise_dir_raw)
            if deg_dir:
                is_zero_score_ahz = True
                break

    Q_wald = float("nan")
    log_Q = float("nan")
    use_log_tail_ahz = False
    if not is_zero_score_ahz:
        diff_std_h, diff_std_l = _dd_matmul(Wom_h, Wom_l, diff_orth_h[:, None], diff_orth_l[:, None])
        proj_diff_h, proj_diff_l = _dd_matmul(W_obs_h.T, W_obs_l.T, diff_std_h, diff_std_l)
        proj_diff = (proj_diff_h + proj_diff_l)[:, 0]
        z_ratios = proj_diff / sig_obs
        z_max = float(np.max(np.abs(z_ratios)))
        if z_max == 0.0:
            Q_wald = 0.0
            log_Q = float("-inf")
        elif diff_scale_exp == 0 and z_max <= 1e140:
            Q_wald = float(np.sum(z_ratios * z_ratios))
            log_Q = math.log(Q_wald) if Q_wald > 0.0 else float("-inf")
            use_log_tail_ahz = Q_wald > 1e70
        else:
            z_scaled = z_ratios / z_max
            ssq_scaled = float(np.sum(z_scaled * z_scaled))
            log_Q = 2.0 * (math.log(z_max) + float(diff_scale_exp) * math.log(2.0)) + math.log(ssq_scaled)
            Q_wald = math.exp(log_Q) if log_Q <= _MAX_FINITE_EXP_LOG else float("inf")
            use_log_tail_ahz = True

    pos_eta_ahz = bool(math.isfinite(eta_ahz) and eta_ahz > 0.0 and wishart_df > 0.0)
    if (not is_zero_score_ahz) and pos_eta_ahz:
        if Q_wald == 0.0:
            F_stat = 0.0
        elif not use_log_tail_ahz and math.isfinite(Q_wald):
            F_stat = (eta_ahz / (wishart_df * float(q))) * Q_wald
        else:
            log_F = math.log(eta_ahz) - math.log(wishart_df * float(q)) + log_Q
            F_stat = math.exp(log_F) if log_F <= _MAX_FINITE_EXP_LOG else float("inf")
    else:
        F_stat = float("nan")

    # ISS-63: Check ridge-allocation invariance BEFORE returning zero_cluster_score_variance or estimable=True
    comp_fits_ahz = (
        result._reparam_cache.get("ridge_companion_fits")
        if isinstance(result._reparam_cache, dict)
        else None
    )
    if comp_fits_ahz:
        rc_cur = result._reparam_cache
        assert rc_cur is not None
        Corth_f = Corth_h + Corth_l
        V_cr2_cur = (Corth_f @ rc_cur["vcov_cr2_tilde_f64"]) @ Corth_f.T
        v_scale_orth = max(1.0, float(np.linalg.norm(V_cr2_cur, ord="fro")))
        gam_cur_h, gam_cur_l = rc_cur["gamma_hat_dd"]
        est_orth_norm = float(np.linalg.norm(Corth_f @ (gam_cur_h + gam_cur_l)))
        for comp_fit in comp_fits_ahz:
            comp_w, comp_log_q = _eval_wald_ahz_core(comp_fit, C_mat, d_vec)
            comp_zero_ahz = comp_w.non_estimable_reason == "zero_cluster_score_variance"
            comp_nonpos_eta = comp_w.non_estimable_reason == "nonpositive_ahz_denominator_df"
            rc_comp = comp_fit._reparam_cache
            assert rc_comp is not None
            gam_ch, gam_cl = rc_comp["gamma_hat_dd"]
            dg_h, dg_l = _dd_sub(gam_ch, gam_cl, gam_cur_h, gam_cur_l)
            cdg_h, cdg_l = _dd_matmul(Corth_h, Corth_l, dg_h[:, None], dg_l[:, None])
            norm_cdg = float(np.linalg.norm(cdg_h + cdg_l))
            V_cr2_comp = (Corth_f @ rc_comp["vcov_cr2_tilde_f64"]) @ Corth_f.T
            V_mod_comp = (Corth_f @ rc_comp["vcov_model_tilde_f64"]) @ Corth_f.T
            vmod_mismatch = float(np.linalg.norm(V_mod_comp - np.eye(q, dtype=np.float64), ord="fro")) > 1e-10 * math.sqrt(float(q))
            eta_mismatch = (not math.isfinite(float(comp_w.eta_ahz))) or (
                math.isfinite(eta_ahz) and abs(float(comp_w.eta_ahz) - eta_ahz) > 1e-9 * max(1.0, abs(eta_ahz))
            )
            if (not is_zero_score_ahz) and pos_eta_ahz:
                if not comp_w.estimable:
                    stat_mismatch = True
                elif math.isfinite(Q_wald) and math.isfinite(F_stat) and math.isfinite(float(comp_w.Q_wald)) and math.isfinite(float(comp_w.F_stat)):
                    stat_mismatch = (
                        abs(float(comp_w.Q_wald) - Q_wald) > 1e-9 * max(1.0, abs(Q_wald))
                        or abs(float(comp_w.F_stat) - F_stat) > 1e-9 * max(1.0, abs(F_stat))
                    )
                else:
                    stat_mismatch = (not math.isfinite(comp_log_q)) or (abs(comp_log_q - log_Q) > 1e-9)
            else:
                stat_mismatch = False
            if (
                (not comp_w.estimable and not comp_zero_ahz and not comp_nonpos_eta)
                or vmod_mismatch
                or (comp_zero_ahz != is_zero_score_ahz)
                or norm_cdg > 1e-10 * max(1.0, math.sqrt(v_scale_orth), est_orth_norm)
                or float(np.linalg.norm(V_cr2_comp - V_cr2_cur, ord="fro")) > 1e-10 * v_scale_orth
                or eta_mismatch
                or stat_mismatch
            ):
                return (
                    WaldAHZResult(
                        C_matrix=C_mat,
                        d_vector=d_vec,
                        q_num_df=q,
                        estimable=False,
                        non_estimable_reason="allocation_dependent_on_heterogeneity_ridge",
                        Q_wald=float("nan"),
                        F_stat=float("nan"),
                        wishart_df=float("nan"),
                        eta_ahz=float("nan"),
                        p_value=float("nan"),
                        small_df_warning=None,
                    ),
                    float("nan"),
                )

    if is_zero_score_ahz:
        return (
            WaldAHZResult(
                C_matrix=C_mat,
                d_vector=d_vec,
                q_num_df=q,
                estimable=False,
                non_estimable_reason="zero_cluster_score_variance",
                Q_wald=float("nan"),
                F_stat=float("nan"),
                wishart_df=wishart_df,
                eta_ahz=eta_ahz,
                p_value=float("nan"),
                small_df_warning=None,
            ),
            float("nan"),
        )

    if pos_eta_ahz:
        if Q_wald == 0.0:
            p_val = 1.0
        elif not use_log_tail_ahz and math.isfinite(F_stat):
            p_val = float(_fisher_f_sf(F_stat, float(q), eta_ahz))
        else:
            p_val = float(_betainc_from_log_ratio(0.5 * eta_ahz, 0.5 * float(q), math.log(wishart_df) - log_Q))
        small_flag: Optional[bool] = bool(eta_ahz < DF_WARNING_THRESHOLD)
        return (
            WaldAHZResult(
                C_matrix=C_mat,
                d_vector=d_vec,
                q_num_df=q,
                estimable=True,
                non_estimable_reason=None,
                Q_wald=Q_wald,
                F_stat=F_stat,
                wishart_df=wishart_df,
                eta_ahz=eta_ahz,
                p_value=p_val,
                small_df_warning=small_flag,
            ),
            log_Q,
        )

    return (
        WaldAHZResult(
            C_matrix=C_mat,
            d_vector=d_vec,
            q_num_df=q,
            estimable=False,
            non_estimable_reason="nonpositive_ahz_denominator_df",
            Q_wald=Q_wald,
            F_stat=float("nan"),
            wishart_df=wishart_df,
            eta_ahz=eta_ahz,
            p_value=float("nan"),
            small_df_warning=True,
        ),
        log_Q,
    )


def prediction_interval(
    result: CR2MetaResult,
    x_new: Optional[Sequence[float]] = None,
    level: float = 0.95,
) -> PredictionIntervalResult:
    """Compute (1 - alpha) cluster-robust prediction interval for a new study's true effect at x_new."""
    level_val = _validate_ci_level(level, "level")

    if x_new is None:
        x_vec = np.zeros(result.n_params, dtype=np.float64)
        x_vec[0] = 1.0
    else:
        x_vec = np.asarray(x_new, dtype=np.float64).reshape(-1)
        if x_vec.size != result.n_params:
            raise ValueError(f"Covariate vector 'x_new' must have length p={result.n_params}.")
        if not np.all(np.isfinite(x_vec)):
            raise ValueError("Covariate vector 'x_new' contains non-finite values.")
        if np.all(x_vec == 0.0):
            raise ValueError("Covariate vector 'x_new' must be non-zero.")

    inf = evaluate_single_contrast_inference(
        c_vec=x_vec,
        rhs=0.0,
        ci_level=level_val,
        beta=result.beta,
        vcov_cr2=result.vcov_cr2,
        vcov_model=result.vcov_model,
        M_bread=result.M_bread,
        K_phi=result.K_phi,
        X_blocks=result.X_blocks,
        y_blocks=result.y_blocks,
        e_blocks=result.e_blocks,
        W_blocks=result.W_blocks,
        Phi_half_blocks=result.Phi_half_blocks,
        A_blocks=result.A_cr2_blocks,
        H_comp_blocks=result.H_comp_blocks,
        y_ref_blocks=result.y_ref_blocks,
        G_score_own_blocks=result.G_score_own_blocks,
        reparam_cache=result._reparam_cache,
    )

    pred_mean = inf["estimate"]
    total_het = float(result.tau2 + result.omega2)

    if not getattr(result, "total_heterogeneity_identifiable", True):
        return PredictionIntervalResult(
            x_new=x_vec,
            estimable=False,
            non_estimable_reason="unidentifiable_heterogeneity_component",
            predicted_mean=pred_mean,
            se_mean_cr2=float(inf["se_cr2"]),
            tau2=float(result.tau2),
            omega2=float(result.omega2),
            se_pred=float("nan"),
            df_satt=float(inf["df_satt"]),
            t_crit=float("nan"),
            pi_lower=float("nan"),
            pi_upper=float("nan"),
            ci_mean_lower=float(inf["ci_lower"]),
            ci_mean_upper=float(inf["ci_upper"]),
            level=level_val,
            small_df_warning=inf["small_df_warning"],
        )

    if not inf["estimable"]:
        return PredictionIntervalResult(
            x_new=x_vec,
            estimable=False,
            non_estimable_reason=inf["non_estimable_reason"],
            predicted_mean=pred_mean,
            se_mean_cr2=inf["se_cr2"],
            tau2=float(result.tau2),
            omega2=float(result.omega2),
            se_pred=float("nan"),
            df_satt=inf["df_satt"],
            t_crit=float("nan"),
            pi_lower=float("nan"),
            pi_upper=float("nan"),
            ci_mean_lower=float("nan"),
            ci_mean_upper=float("nan"),
            level=level_val,
            small_df_warning=None,
        )

    se_mean_cr2 = float(inf["se_cr2"])
    df_satt = float(inf["df_satt"])
    est_unit_p = float(inf["est_unit"])
    se_unit_p = float(inf["se_unit"])
    tot_exp_p = int(inf["tot_exp_c"])

    t_crit = float(_student_t_crit_level(level_val, df_satt))
    if total_het == 0.0:
        se_pred = se_mean_cr2
        pi_low = _ldexp_safe_scalar(est_unit_p - t_crit * se_unit_p, tot_exp_p) if math.isfinite(t_crit) else float("nan")
        pi_high = _ldexp_safe_scalar(est_unit_p + t_crit * se_unit_p, tot_exp_p) if math.isfinite(t_crit) else float("nan")
    elif tot_exp_p == 0 and 1e-290 < total_het < 1e290 and abs(pred_mean) < 1e145 and 1e-145 < se_mean_cr2 < 1e145:
        se_pred = math.sqrt(se_mean_cr2 * se_mean_cr2 + total_het)
        pi_low = pred_mean - t_crit * se_pred
        pi_high = pred_mean + t_crit * se_pred
    else:
        e_h = math.frexp(total_het)[1] // 2
        e_p = max(tot_exp_p, e_h)
        est_p = _ldexp_safe_scalar(est_unit_p, tot_exp_p - e_p)
        se_m_p = _ldexp_safe_scalar(se_unit_p, tot_exp_p - e_p)
        het_sqrt_p = math.sqrt(_ldexp_safe_scalar(total_het, -2 * e_p))
        se_pred_p = math.hypot(se_m_p, het_sqrt_p)
        se_pred = _ldexp_safe_scalar(se_pred_p, e_p)
        pi_low = _ldexp_safe_scalar(est_p - t_crit * se_pred_p, e_p) if math.isfinite(t_crit) else float("nan")
        pi_high = _ldexp_safe_scalar(est_p + t_crit * se_pred_p, e_p) if math.isfinite(t_crit) else float("nan")
    if not (math.isfinite(t_crit) and math.isfinite(pi_low) and math.isfinite(pi_high)):
        return PredictionIntervalResult(
            x_new=x_vec,
            estimable=False,
            non_estimable_reason="numerical_interval_overflow",
            predicted_mean=pred_mean,
            se_mean_cr2=se_mean_cr2,
            tau2=float(result.tau2),
            omega2=float(result.omega2),
            se_pred=se_pred,
            df_satt=df_satt,
            t_crit=float("nan"),
            pi_lower=float("nan"),
            pi_upper=float("nan"),
            ci_mean_lower=float(inf["ci_lower"]),
            ci_mean_upper=float(inf["ci_upper"]),
            level=level_val,
            small_df_warning=inf["small_df_warning"],
        )

    return PredictionIntervalResult(
        x_new=x_vec,
        estimable=True,
        non_estimable_reason=None,
        predicted_mean=pred_mean,
        se_mean_cr2=se_mean_cr2,
        tau2=float(result.tau2),
        omega2=float(result.omega2),
        se_pred=se_pred,
        df_satt=df_satt,
        t_crit=t_crit,
        pi_lower=pi_low,
        pi_upper=pi_high,
        ci_mean_lower=float(inf["ci_lower"]),
        ci_mean_upper=float(inf["ci_upper"]),
        level=level_val,
        small_df_warning=inf["small_df_warning"],
    )


def rho_sensitivity(
    y: Sequence[float],
    v: Optional[Sequence[float]],
    cluster: Sequence[Any],
    X: Optional[np.ndarray] = None,
    rhos: Optional[Sequence[float]] = None,
    model: str = "CHE",
    add_intercept: bool = False,
    coef_names: Optional[Sequence[str]] = None,
    ci_level: float = 0.95,
    x_pred: Optional[Sequence[float]] = None,
    sigma_list: Optional[Union[Sequence[np.ndarray], Mapping[Any, np.ndarray]]] = None,
) -> List[Dict[str, Any]]:
    """Profile parameter estimates, variance components, CR2 inference, and prediction intervals across rho (ISS-43, ISS-47)."""
    if not isinstance(model, str):
        raise ValueError("Working model 'model' must be a string ('CHE', 'CE', or 'HE').")
    model_upper = model.strip().upper()
    if model_upper not in ("CHE", "CE", "HE"):
        raise ValueError(f"Unsupported working model '{model}'; choose from 'CHE', 'CE', or 'HE'.")
    level_val = _validate_ci_level(ci_level, "ci_level")

    rho_grid: List[Optional[float]]
    if sigma_list is not None and model_upper in ("CHE", "CE"):
        if rhos is not None:
            raise ValueError(
                f"Scalar working-correlation grid 'rhos' is inapplicable when explicit 'sigma_list' covariance "
                f"blocks are supplied under model='{model_upper}'; omit 'rhos' to evaluate a single custom-covariance profile row."
            )
        rho_grid = [None]
    elif rhos is None:
        rho_grid = [0.0] if model_upper == "HE" else [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
    else:
        raw_list = list(rhos)
        if len(raw_list) == 0:
            raise ValueError("Correlation grid 'rhos' must contain at least one working correlation.")
        rho_grid = []
        for r_item in raw_list:
            if isinstance(r_item, bool) or not isinstance(r_item, (int, float, np.number)) or not math.isfinite(float(r_item)):
                raise ValueError("All entries in correlation grid 'rhos' must be finite numeric scalars.")
            rv = float(r_item)
            if not (-1.0 < rv < 1.0):
                raise ValueError(f"Invalid correlation {rv} in 'rhos': every working correlation must satisfy -1 < rho < 1.")
            rho_grid.append(rv)
        if model_upper == "HE":
            if any(rv != 0.0 for rv in rho_grid):
                raise ValueError(
                    "Hierarchical Effects ('HE') enforces diagonal conditional sampling covariances (rho = 0.0); "
                    "nonzero working-correlation sensitivity grids are inapplicable to HE "
                    "(pass rhos=[0.0], or profile model='CHE' or 'CE')."
                )
            rho_grid = [0.0]

    records: List[Dict[str, Any]] = []
    for rho_val in rho_grid:
        fit = fit_cr2meta(
            y=y,
            v=v,
            cluster=cluster,
            X=X,
            model=model_upper,
            rho=None if rho_val is None else float(rho_val),
            add_intercept=add_intercept,
            coef_names=coef_names,
            sigma_list=sigma_list,
            ci_level=level_val,
        )
        pi_res = prediction_interval(fit, x_new=x_pred, level=level_val)
        row: Dict[str, Any] = {
            "rho": _json_safe_float(fit.rho),
            "custom_sigma": bool(fit.custom_sigma),
            "model": fit.model,
            "tau2": _json_safe_float(fit.tau2),
            "omega2": _json_safe_float(fit.omega2),
            "total_heterogeneity": _json_safe_float(fit.tau2 + fit.omega2),
            "reml_loglik": _json_safe_float(fit.reml_loglik),
            "pi_estimable": bool(pi_res.estimable),
            "pi_lower": _json_safe_float(pi_res.pi_lower),
            "pi_upper": _json_safe_float(pi_res.pi_upper),
            "coefficients": {},
        }
        for idx, name in enumerate(fit.coef_names):
            row["coefficients"][name] = {
                "estimable": bool(fit.estimable[idx]),
                "non_estimable_reason": fit.non_estimable_reasons[idx],
                "estimate": _json_safe_float(float(fit.beta[idx])),
                "se_cr2": _json_safe_float(float(fit.se_cr2[idx])),
                "t_cr2": _json_safe_float(float(fit.t_cr2[idx])),
                "df_satt": _json_safe_float(float(fit.df_satt[idx])),
                "p_cr2": _json_safe_float(float(fit.p_cr2[idx])),
                "ci_lower_cr2": _json_safe_float(float(fit.ci_lower_cr2[idx])),
                "ci_upper_cr2": _json_safe_float(float(fit.ci_upper_cr2[idx])),
                "small_df_warning": fit.small_df_flags[idx],
            }
        records.append(row)
    return records
