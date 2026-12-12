"""Deterministic generator for Use Case 1 (clinical RCTs) and Use Case 2 (school interventions) datasets."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cr2meta import build_sampling_cov_block, write_csv_rows


def hedges_g_variance(g_true_or_obs: float, n_treat: int, n_ctrl: int) -> float:
    """Standard unbiased Hedges' g sampling variance formula."""
    n_total = n_treat + n_ctrl
    return (float(n_total) / float(n_treat * n_ctrl)) + (g_true_or_obs * g_true_or_obs) / (2.0 * float(n_total))


def build_clinical_rct_dataset(seed: int = 20260101) -> List[Dict[str, Any]]:
    """Build Use Case 1: J = 18 clinical RCTs, N = 54 correlated severity & biomarker SMDs."""
    rng = np.random.default_rng(seed)

    # Cluster sizes summing exactly to N = 54 across J = 18 trials:
    # 3*1 + 4*2 + 5*3 + 4*4 + 2*6 = 3 + 8 + 15 + 16 + 12 = 54
    m_sizes = [3, 2, 4, 1, 3, 6, 2, 4, 3, 1, 4, 2, 3, 6, 2, 3, 4, 1]
    assert len(m_sizes) == 18 and sum(m_sizes) == 54

    # Data-generating parameters (clinical anti-inflammatory biologic trials)
    beta_intercept = 0.44      # 3-month placebo-controlled clinical severity SMD
    beta_biomarker = 0.19      # serum biomarker vs clinical severity contrast
    beta_followup = -0.025     # attenuation per month beyond 3 months
    beta_active_ctrl = -0.21   # active comparator vs placebo arm contrast

    tau_true = math.sqrt(0.055)
    omega_true = math.sqrt(0.028)
    rho_true = 0.68

    followup_pool = [1.5, 3.0, 6.0, 3.0, 6.0, 12.0]
    type_pool = [0, 1, 0, 1, 0, 1]  # 0 = clinical_severity, 1 = biomarker

    rows: List[Dict[str, Any]] = []
    ep_counter = 1

    for j, m_j in enumerate(m_sizes):
        study_id = f"RCT_{j + 1:02d}"
        n_treat = int(rng.integers(24, 135))
        n_ctrl = int(n_treat + rng.integers(-6, 7))
        n_ctrl = max(22, n_ctrl)
        active_ctrl = 1 if j in (2, 5, 10, 13, 16) else 0

        u_study = float(rng.normal(0.0, tau_true))
        u_within = rng.normal(0.0, omega_true, size=m_j)

        is_bio_j = np.array([type_pool[(i + (j % 2)) % len(type_pool)] for i in range(m_j)], dtype=int)
        fup_j = np.array([followup_pool[i % len(followup_pool)] for i in range(m_j)], dtype=float)
        fup_c_j = fup_j - 3.0

        mu_j = (
            beta_intercept
            + beta_biomarker * is_bio_j
            + beta_followup * fup_c_j
            + beta_active_ctrl * active_ctrl
            + u_study
            + u_within
        )

        v_j = np.array([hedges_g_variance(float(mu_j[i]), n_treat, n_ctrl) for i in range(m_j)], dtype=float)
        Sigma_j = build_sampling_cov_block(v_j, rho=rho_true)
        eps_j = rng.multivariate_normal(np.zeros(m_j), Sigma_j)
        y_j = mu_j + eps_j

        # Recompute observed-sample Hedges' g sampling variance cleanly rounded to 6 decimals
        for i in range(m_j):
            yi_val = round(float(y_j[i]), 6)
            vi_val = round(hedges_g_variance(yi_val, n_treat, n_ctrl), 6)
            rows.append(
                {
                    "study_id": study_id,
                    "endpoint_id": f"EP_{ep_counter:02d}",
                    "endpoint_type": "biomarker" if is_bio_j[i] == 1 else "clinical_severity",
                    "is_biomarker": int(is_bio_j[i]),
                    "followup_months": round(float(fup_j[i]), 1),
                    "followup_months_c": round(float(fup_c_j[i]), 1),
                    "active_control": int(active_ctrl),
                    "n_treat": int(n_treat),
                    "n_ctrl": int(n_ctrl),
                    "yi": yi_val,
                    "vi": vi_val,
                }
            )
            ep_counter += 1

    assert len(rows) == 54
    return rows


def build_school_intervention_dataset(seed: int = 20260202) -> List[Dict[str, Any]]:
    """Build Use Case 2: J = 24 studies, N = 76 dependent assessment subscale effects."""
    rng = np.random.default_rng(seed)

    # Cluster sizes summing exactly to N = 76 across J = 24 studies:
    # sum = 4+3+2+1+5+3+2+4+3+1+6+2+3+4+2+5+3+1+4+3+2+6+4+3 = 76
    m_sizes = [4, 3, 2, 1, 5, 3, 2, 4, 3, 1, 6, 2, 3, 4, 2, 5, 3, 1, 4, 3, 2, 6, 4, 3]
    assert len(m_sizes) == 24 and sum(m_sizes) == 76

    subscales = ["reading_comp", "fluency", "vocabulary", "self_regulation"]

    # High-leverage binary study-level moderator: intensive 1-on-1 teacher coaching in ONLY 3 of 24 studies
    coaching_clusters = {0, 8, 17}

    # 3-level categorical delivery format: whole_class (ref), small_group, digital_adaptive
    formats = [
        "whole_class", "small_group", "whole_class", "digital_adaptive",
        "small_group", "whole_class", "digital_adaptive", "small_group",
        "whole_class", "whole_class", "small_group", "digital_adaptive",
        "whole_class", "small_group", "digital_adaptive", "whole_class",
        "small_group", "digital_adaptive", "whole_class", "small_group",
        "digital_adaptive", "small_group", "whole_class", "digital_adaptive",
    ]
    assert len(formats) == 24

    dosage_hours = [
        18.0, 26.0, 15.0, 12.0, 30.0, 20.0, 14.0, 28.0,
        36.0, 16.0, 24.0, 15.0, 20.0, 25.0, 12.0, 22.0,
        27.0, 34.0, 18.0, 24.0, 16.0, 32.0, 20.0, 14.0,
    ]

    beta_intercept = 0.24
    beta_coaching = 0.34
    beta_small_group = 0.16
    beta_digital = -0.07
    beta_dosage = 0.08

    tau_true = math.sqrt(0.045)
    omega_true = math.sqrt(0.032)
    rho_true = 0.62

    rows: List[Dict[str, Any]] = []
    es_counter = 1

    for j, m_j in enumerate(m_sizes):
        study_id = f"EDU_{j + 1:02d}"
        n_treat = int(rng.integers(28, 180))
        n_ctrl = int(max(26, n_treat + rng.integers(-10, 11)))
        coaching = 1 if j in coaching_clusters else 0
        fmt = formats[j]
        fmt_sg = 1 if fmt == "small_group" else 0
        fmt_dig = 1 if fmt == "digital_adaptive" else 0
        dos_10h = round((dosage_hours[j] - 20.0) / 10.0, 3)

        u_study = float(rng.normal(0.0, tau_true))
        u_within = rng.normal(0.0, omega_true, size=m_j)

        mu_j = np.full(
            m_j,
            beta_intercept
            + beta_coaching * coaching
            + beta_small_group * fmt_sg
            + beta_digital * fmt_dig
            + beta_dosage * dos_10h
            + u_study,
            dtype=float,
        ) + u_within

        v_j = np.array([hedges_g_variance(float(mu_j[i]), n_treat, n_ctrl) for i in range(m_j)], dtype=float)
        Sigma_j = build_sampling_cov_block(v_j, rho=rho_true)
        eps_j = rng.multivariate_normal(np.zeros(m_j), Sigma_j)
        y_j = mu_j + eps_j

        for i in range(m_j):
            yi_val = round(float(y_j[i]), 6)
            vi_val = round(hedges_g_variance(yi_val, n_treat, n_ctrl), 6)
            rows.append(
                {
                    "study_id": study_id,
                    "effect_id": f"ES_{es_counter:02d}",
                    "subscale": subscales[i % len(subscales)],
                    "intensive_coaching": int(coaching),
                    "delivery_format": fmt,
                    "format_small_group": int(fmt_sg),
                    "format_digital": int(fmt_dig),
                    "dosage_hours": round(float(dosage_hours[j]), 1),
                    "dosage_10h": dos_10h,
                    "n_total": int(n_treat + n_ctrl),
                    "yi": yi_val,
                    "vi": vi_val,
                }
            )
            es_counter += 1

    assert len(rows) == 76
    return rows


def main() -> int:
    data_dir = REPO_ROOT / "data"
    uc1_rows = build_clinical_rct_dataset()
    uc2_rows = build_school_intervention_dataset()

    uc1_path = data_dir / "clinical_rct_multiendpoint.csv"
    uc2_path = data_dir / "school_intervention_subscales.csv"
    write_csv_rows(uc1_rows, uc1_path)
    write_csv_rows(uc2_rows, uc2_path)
    print(f"Wrote {len(uc1_rows)} rows (J=18) -> {uc1_path}")
    print(f"Wrote {len(uc2_rows)} rows (J=24) -> {uc2_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
