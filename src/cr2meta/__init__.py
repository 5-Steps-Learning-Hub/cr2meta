"""cr2meta: Small-sample CR2 bias-reduced linearization and CHE meta-regression."""

from .core import (
    CR2MetaResult,
    DF_WARNING_THRESHOLD,
    ESTIMABILITY_REL_TOL,
    WHITENED_RANK_TOL,
    ZERO_SCORE_VAR_REL_TOL,
    build_sampling_cov_block,
    estimate_ce_mom,
    estimate_che_reml,
    estimate_he_mom,
    fit_cr2meta,
    sym_inv_sqrt,
    sym_solve_spd,
    sym_spd_roots,
    sym_sqrt,
)
from .inference import (
    ContrastResult,
    PredictionIntervalResult,
    WaldAHZResult,
    compute_p_matrix_single,
    compute_satterthwaite_df_single,
    contrast_test,
    evaluate_single_contrast_inference,
    prediction_interval,
    rho_sensitivity,
    wald_test_ahz,
)
from .io_utils import (
    flatten_sensitivity_rows,
    load_csv_dataset,
    resolve_rscript,
    write_csv_rows,
    write_json,
)

__version__ = "1.0.0"
__author__ = "Alexander Kuznetsov"

__all__ = [
    "__version__",
    "__author__",
    "DF_WARNING_THRESHOLD",
    "WHITENED_RANK_TOL",
    "ESTIMABILITY_REL_TOL",
    "ZERO_SCORE_VAR_REL_TOL",
    "CR2MetaResult",
    "ContrastResult",
    "WaldAHZResult",
    "PredictionIntervalResult",
    "fit_cr2meta",
    "contrast_test",
    "evaluate_single_contrast_inference",
    "wald_test_ahz",
    "prediction_interval",
    "rho_sensitivity",
    "build_sampling_cov_block",
    "estimate_che_reml",
    "estimate_ce_mom",
    "estimate_he_mom",
    "compute_p_matrix_single",
    "compute_satterthwaite_df_single",
    "sym_sqrt",
    "sym_spd_roots",
    "sym_inv_sqrt",
    "sym_solve_spd",
    "load_csv_dataset",
    "resolve_rscript",
    "flatten_sensitivity_rows",
    "write_csv_rows",
    "write_json",
]
