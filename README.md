# cr2meta

**Small-sample CR2 bias-reduced linearization, Satterthwaite degrees of freedom, and correlated-and-hierarchical effects meta-regression in Python and Base R**

- **Version:** `1.0.0`
- **Author:** Alexander Kuznetsov ([ORCID: 0009-0002-6652-3544](https://orcid.org/0009-0002-6652-3544))
- **Affiliation:** Center for Educational and Psychological Assessment (CEPA), 5 Steps Academy Private Limited, 143 East Coast Road, Singapore, 428833, Singapore ([https://5steps.edu.sg/](https://5steps.edu.sg/))
- **Correspondence:** `alex@5steps.edu.sg`
- **Source Repository (planned public release tag `v1.0.0`):** [https://github.com/5-Steps-Learning-Hub/cr2meta](https://github.com/5-Steps-Learning-Hub/cr2meta)
- **Reserved Zenodo Version DOI (`cr2meta_v1.0.0.zip`):** `10.5281/zenodo.25071665` ([https://doi.org/10.5281/zenodo.25071665](https://doi.org/10.5281/zenodo.25071665))
- **Licenses:** Software under `MIT` (`LICENSE`); simulated benchmark datasets and Monte Carlo outputs under `CC-BY 4.0` (`DATA_LICENSE.txt`).

---

## Overview

`cr2meta` implements small-sample cluster-robust variance estimation and working-model meta-regression for dependent effect sizes nested within independent study clusters ($i = 1, \dots, m_j$ effects within $j = 1, \dots, J$ studies, $N = \sum_{j=1}^J m_j$). Matching numerical algorithms are provided in:

1. **Python (`src/cr2meta/`)** — requiring `Python >= 3.9`, `numpy >= 1.22`, and `scipy >= 1.8` (standard pre-built scientific Python wheels), exposing both a programmatic API and a `cr2meta` command-line entry point.
2. **Standalone Base R (`r/cr2meta.R`)** — requiring only standard R distribution packages (`base`, `stats`, and `utils` for CSV loading), with zero external CRAN packages.

Across the released 156-test verification and cross-language parity suite (covering balanced and unbalanced clusters, multimodal and extreme-variance-contrast CHE-REML likelihoods, near-unit within-study correlations up to $\rho = 1 - 2^{-53}$, $10^{17}$-contrast weighted design bases, near-saturated and saturated study fixed-effect designs, collinear residual heterogeneity designs including $c \to 1$ ridge-allocation invariance across coefficients, contrasts, joint `AHZ` tests, and prediction intervals, dominant-weight non-inverse-variance weights $\mathbf{W}_j \ne \boldsymbol{\Phi}_j^{-1}$, near-constant predictors without an intercept, moderator and outcome origin translations, ill-conditioned moderator encodings, unit-rescaled REML fits, all four fixed/free conditional heterogeneity regimes, mixed-unit and heterogeneous custom covariance blocks, saturated singletons, zero-score-variance designs, near-null test statistics, subnormal ($2^{-1074}$) and extreme-scale ($1.5 \times 10^{308}$) constraint row scalings and contrast confidence limits, scalar and multi-constraint extreme $|t|, \sqrt{F} > \sqrt{\mathrm{DBL\_MAX}}$ and subnormal upper-tail probabilities, extreme interval levels, textual leading-zero CSV identifiers, single linear contrasts, and multiscale basis-transformed multi-parameter omnibus $F$-tests), Python and Base R agree identically on estimability flags, match within `< 1e-11` absolute tolerance across all 2,359 named scalar outputs of the two released benchmark use cases and bounded-scale outputs, and match within `< 1e-11` relative tolerance on extreme-scale variance-component stress fixtures (natively verified on Windows x86_64 and Linux x86_64).

## Core Statistical Capabilities

- **Working Covariance Models:**
  - **Correlated-and-Hierarchical Effects (`CHE-REML`):** $\mathbf{V}_j(\tau^2, \omega^2, \rho) = \tau^2 \mathbf{1}_{m_j}\mathbf{1}_{m_j}^\top + \omega^2 \mathbf{I}_{m_j} + \mathbf{S}_j^{1/2}\mathbf{R}_j(\rho)\mathbf{S}_j^{1/2}$ (or user-supplied symmetric positive definite $\boldsymbol{\Sigma}_j$ with `custom_sigma = True` and `rho = None` / `NA`), detecting unidentifiable or $c\tau^2 + \omega^2$ collinear heterogeneity subspaces on $\mathrm{col}(\mathbf{X})^\perp$ in 106-bit precision (`tau2_identifiable`, `omega2_identifiable`, `total_heterogeneity_identifiable` via $|c - 1| \le 10^{-24}\max(1, N - p)$), decomposing built-in compound-symmetry correlations via exact $1 - \rho$ diagonal-plus-rank-one projections, evaluating restricted likelihood via un-squared one-sided column-Jacobi SVD of the whitened design and Woodbury/Sylvester cluster-mean updates, and maximizing restricted likelihood globally via multi-decade one-dimensional score-bracket root isolation, explicit boundary-face ($\omega^2 = 0$, $\tau^2 = 0$) and interior log-grid evaluation, active-set Fisher-scoring / observed-information Newton-Raphson polishing, and scale-invariant Fisher-normalized Karush-Kuhn-Tucker stationarity verification.
  - **Correlated Effects (`CE`):** Closed-form method-of-moments $\hat{\tau}_{\mathrm{CE}}^2$ with diagonal study-level weights $w_{ji} = [m_j(\bar{v}_j + \hat{\tau}_{\mathrm{CE}}^2)]^{-1}$ (Hedges, Tipton, & Johnson, 2010).
  - **Hierarchical Effects (`HE`):** Precision-projected closed-form two-component method-of-moments $(\hat{\tau}_{\mathrm{HE}}^2, \hat{\omega}_{\mathrm{HE}}^2)$ for diagonal conditional sampling variances ($\rho = 0$, reported consistently whether inputs are supplied as variance vector `v` or explicit diagonal `sigma_list`) with inverse working-covariance weights $\mathbf{W}_j = (\mathbf{V}_j^{\mathrm{HE}})^{-1}$.
- **Working-Model-Aligned `CR2` Bias-Reduced Linearization:**
  - Reparameterizes $\mathbf{X} \mathbf{P}_X = \mathbf{Q}_X \mathbf{R}_{\mathrm{tri}}$ via canonically column-pivoted 106-bit Dekker double-double Modified Gram-Schmidt QR orthogonalization, constructs $\mathbf{B}_j = \mathbb{E}_{\boldsymbol{\Phi}}[\mathbf{e}_j \mathbf{e}_j^\top]$, retains the $r_j \le r_{\mathrm{struct}, j} = \max(0, m_j - (p - \mathrm{rank}(\mathbf{X}_{-j})))$ eigenmodes of $\tilde{\mathbf{B}}_j = \boldsymbol{\Phi}_j^{-1/2}\mathbf{B}_j\boldsymbol{\Phi}_j^{-1/2}$ satisfying $\lambda_a > 0$ and $\sqrt{\lambda_a} > 10^{-28}\max(10^{-120}, \sqrt{\max(0, \lambda_1)})$ in $\tilde{\mathbf{F}}_j = \mathbf{U}_{\tilde{B},j,r_j}\mathrm{diag}(\sqrt{\lambda_1},\dots,\sqrt{\lambda_{r_j}})$, and forms the symmetric Pustejovsky-Tipton adjustment matrix $\mathbf{A}_j = \boldsymbol{\Phi}_j^{1/2}(\hat{\mathbf{C}}_{j,r_j}^{+})^{1/2}\boldsymbol{\Phi}_j^{1/2}$ for the retained whitened covariance $\hat{\mathbf{C}}_{j,r_j} = \mathbf{Z}_j \mathbf{Z}_j^\top$ ($\mathbf{Z}_j = \boldsymbol{\Phi}_j \tilde{\mathbf{F}}_j$; equal to $\mathbf{C}_j = \boldsymbol{\Phi}_j^{1/2}\mathbf{B}_j\boldsymbol{\Phi}_j^{1/2}$ whenever omitted eigenvalues are zero) via underflow-safe scaled-norm 106-bit column-Jacobi SVD and deterministic symmetric 1-ULP binary64 polish on full-rank blocks. Across all passing full-rank cluster blocks ($r_j = m_j$) in the verified benchmark and regression suites—including `CHE`, `CE`, `HE`, high-contrast within-study variances ($v_{ji} = 2^{-54}$ with $\tau^2 = 1$), dominant-weight singletons up to $W_1 = 10^{11}$, and noncommuting multivariate blocks up to $10^5$ weight contrast (`1`, `4,000`, `48,000`, and `100,000`)—the measured elementwise maximum residual $\max_{r,s}|(\mathbf{A}_j \mathbf{B}_j \mathbf{A}_j^\top - \boldsymbol{\Phi}_j)_{rs}|$ is below $10^{-12}$, whereas a deliberate out-of-tolerance $10^8$-multiplier negative-control stress case ($6.51 \times 10^{-10}$ residual in `tests/test_r04_audit_regressions.py` and `tests/test_r06_audit_regressions.py`) verifies that `cr2_identity_diagnostics()` sets `tolerance_met = False` alongside the condition-based error scale `condition_error_scale_max` and `skipped_blocks` (`structural_cluster_saturation` versus `unresolved_numerical_rank`). Also reports `CR0`, `CR1`, `CR1p` (marked unavailable when $J \le p$), `CR1S`, and working-model covariance matrices.
- **Small-Sample Hypothesis Testing and Prediction Intervals:**
  - **Tipton Satterthwaite Degrees of Freedom ($df_{\mathrm{Satt}}$):** Cancellation-free $\Theta(J^2 N + J N p)$ score-map Gram-matrix evaluation for arbitrary linear contrasts $\mathbf{c}^\top \hat{\boldsymbol{\beta}}$, with diagnostic flagging whenever $df_{\mathrm{Satt}} < 4.0$.
  - **AHZ Multi-Parameter Omnibus Wald $F$-Test:** Basis- and scale-invariant approximate Hotelling $T^2$ test with Zhang's Wishart degrees-of-freedom moment matching, un-squared 106-bit score-factor SVD, and cancellation- and overflow-free log-ratio regularized incomplete-beta tail evaluation down to `binary64` subnormals for $q \ge 1$ joint constraints $H_0: \mathbf{C}\boldsymbol{\beta} = \mathbf{d}$ with denominator degrees of freedom $\eta_{\mathrm{AHZ}}$.
  - **$\rho$-Sensitivity Profiling & Prediction Intervals:** Validates $\rho \in (-1, 1)$, profiles $\rho \in \{0.0, 0.2, 0.4, 0.6, 0.8, 0.95\}$ by default under `CHE` and `CE` (or a single $\rho = 0$ row under diagonal `HE`, rejecting inapplicable nonzero `HE` grids), and computes cluster-robust meta-analytic prediction intervals for a new independent study's true effect incorporating $\hat{\tau}^2 + \hat{\omega}^2$ and central/tail Halley-polished $t_{(1 + \mathrm{level})/2,\, df_{\mathrm{Satt}}}$ critical values (withholding unconditional tests and intervals with `allocation_dependent_on_heterogeneity_ridge` across regression coefficients, contrasts, joint `AHZ` hypotheses, and prediction intervals whenever quantities vary along an unfixed flat heterogeneity ridge, or with `unidentifiable_heterogeneity_component` on prediction intervals when $\hat{\tau}^2 + \hat{\omega}^2$ is unidentifiable).

---

## Bundled Simulated Benchmark Datasets (`data/`)

Both bundled CSV datasets in `data/` (packed under `cr2meta_v1.0.0/data/` in the Zenodo release archive) are deterministically simulated benchmark datasets generated by `benchmarks/generate_datasets.py`:

- `data/clinical_rct_multiendpoint.csv` (seed `20260101`): Simulated multi-endpoint clinical trial synthesis ($J = 18$ clusters, $N = 54$ correlated clinical severity and biomarker standardized mean differences across follow-up windows).
- `data/school_intervention_subscales.csv` (seed `20260202`): Simulated school assessment synthesis ($J = 24$ clusters, $N = 76$ dependent subscale effect sizes with a sparse high-leverage binary coaching indicator, 3-level delivery format factor, and continuous dosage covariate).

---

## Installation

### Python

```bash
# Minimal runtime installation (requires only numpy >= 1.22 and scipy >= 1.8):
pip install -e .

# Full-checkout test environment (adds python-docx >= 0.8.11 for manuscript DOCX packaging tests):
pip install -e ".[test]"

# Complete publication and verification environment (adds python-docx, matplotlib, and Pillow):
pip install -e ".[publication]"

# Or run the CLI directly from a source checkout without building a wheel:
PYTHONPATH=src python -m cr2meta --version
```

### Base R

No external CRAN installation is required. Source the standalone script directly in any standard R (>= 4.0) session:

```r
source("r/cr2meta.R")
```

---

## Quick Start

### Python API

```python
import numpy as np
from cr2meta import (
    fit_cr2meta,
    wald_test_ahz,
    prediction_interval,
    load_csv_dataset,
)

y, v, cluster, X, names, _ = load_csv_dataset(
    "data/school_intervention_subscales.csv",
    covariate_cols=["intensive_coaching", "format_small_group", "format_digital", "dosage_10h"],
)

fit = fit_cr2meta(y=y, v=v, cluster=cluster, X=X, model="CHE", rho=0.6, coef_names=names)
print(fit.summary_table())

C_format = np.array([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]])
ahz = wald_test_ahz(fit, C=C_format)
print(f"F({ahz.q_num_df}, {ahz.eta_ahz:.2f}) = {ahz.F_stat:.4f}, p = {ahz.p_value:.4g}")

pred_int = prediction_interval(fit, level=0.95)
print(f"95% PI: [{pred_int.pi_lower:.4f}, {pred_int.pi_upper:.4f}]")
```

### Command-Line Interface (`cr2meta`)

```bash
PYTHONPATH=src python -m cr2meta fit data/clinical_rct_multiendpoint.csv \
    --covariates is_biomarker,followup_months_c,active_control \
    --model CHE --rho 0.6 --json-out clinical_fit.json

PYTHONPATH=src python -m cr2meta sensitivity data/school_intervention_subscales.csv \
    --covariates intensive_coaching,format_small_group,format_digital,dosage_10h \
    --model CHE --rhos 0.0,0.2,0.4,0.6,0.8,0.95 --csv-out rho_profile.csv
```

### Base R

```r
source("r/cr2meta.R")

fit <- cr2meta_from_csv(
  "data/school_intervention_subscales.csv",
  covariate_cols = c("intensive_coaching", "format_small_group", "format_digital", "dosage_10h"),
  model = "CHE",
  rho = 0.6
)
print(fit)

C_format <- matrix(c(0, 0, 1, 0, 0,
                     0, 0, 0, 1, 0), nrow = 2, byrow = TRUE)
ahz      <- cr2meta_wald_ahz(fit, C_format)
pred_int <- cr2meta_predict(fit, level = 0.95)
```

---

## Reproducing Tests, Simulated Use Cases, and Monte Carlo Benchmarks

Cross-language parity tests locate an executable `Rscript` binary automatically via `CR2META_RSCRIPT` (if set and executable) followed by `PATH` and standard system installation directories (natively verified on Windows x86_64 with R 4.6.2 and Linux x86_64 with R 4.5.0):

Running the complete full-checkout test suite (156 unit, Base R parity, and outer manuscript/DOI packaging tests) requires installing the `test` optional extra (`pip install -e ".[test]"`) so `python-docx` is available for live DOCX regeneration tests; statistical, CLI, and Base R parity functionality requires only the minimal runtime install (`pip install -e .`):

```bash
# From inside repo/, install the [test] extra before running the complete 156-test suite:
pip install -e ".[test]"
python -W error -m unittest -v
# Equivalent explicit discovery command:
python -W error -m unittest discover -s tests -v

# Regenerate simulated datasets and Use Case 1 & Use Case 2 outputs:
python benchmarks/generate_datasets.py
python benchmarks/run_use_cases.py

# Run 2,000-replication Monte Carlo simulation across J in {10, 15, 25, 40}:
python benchmarks/run_monte_carlo.py
```

---

## Citation

Kuznetsov A. `cr2meta`: Small-sample CR2 bias-reduced linearization, Satterthwaite degrees of freedom, and correlated-and-hierarchical effects meta-regression in Python and Base R (v1.0.0). Zenodo (reserved DOI); 2026. [https://doi.org/10.5281/zenodo.25071665](https://doi.org/10.5281/zenodo.25071665) (DOI: `10.5281/zenodo.25071665`).
