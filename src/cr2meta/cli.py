"""Command-line interface for cr2meta."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

import numpy as np

from . import __version__
from .core import fit_cr2meta
from .inference import prediction_interval, rho_sensitivity, wald_test_ahz
from .io_utils import flatten_sensitivity_rows, load_csv_dataset, write_csv_rows, write_json


def _parse_covs(cov_arg: Optional[str]) -> List[str]:
    if not cov_arg:
        return []
    return [c.strip() for c in cov_arg.split(",") if c.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cr2meta",
        description=(
            "cr2meta: Small-sample CR2 bias-reduced linearization, Satterthwaite degrees of freedom, "
            "and correlated-and-hierarchical effects meta-regression."
        ),
    )
    parser.add_argument("--version", action="version", version=f"cr2meta {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # fit subcommand
    p_fit = sub.add_parser("fit", help="Fit CHE, CE, or HE cluster-robust meta-regression on a CSV dataset.")
    p_fit.add_argument("csv", help="Path to input CSV file.")
    p_fit.add_argument("--y-col", default="yi", help="Effect size column name (default: yi).")
    p_fit.add_argument("--v-col", default="vi", help="Sampling variance column name (default: vi).")
    p_fit.add_argument("--cluster-col", default="study_id", help="Study cluster ID column name (default: study_id).")
    p_fit.add_argument("--covariates", default="", help="Comma-separated moderator column names.")
    p_fit.add_argument("--no-intercept", action="store_true", help="Omit intercept column.")
    p_fit.add_argument("--model", default="CHE", choices=["CHE", "CE", "HE"], help="Working covariance model.")
    p_fit.add_argument("--rho", type=float, default=0.6, help="Working within-study sampling correlation rho.")
    p_fit.add_argument("--ci-level", type=float, default=0.95, help="Confidence/prediction interval level.")
    p_fit.add_argument(
        "--wald-indices",
        default="",
        help="Optional comma-separated 0-based parameter indices for joint AHZ Wald F-test.",
    )
    p_fit.add_argument("--json-out", default="", help="Optional output JSON file path.")

    # sensitivity subcommand
    p_sens = sub.add_parser("sensitivity", help="Run rho-sensitivity profile across working correlations.")
    p_sens.add_argument("csv", help="Path to input CSV file.")
    p_sens.add_argument("--y-col", default="yi", help="Effect size column name (default: yi).")
    p_sens.add_argument("--v-col", default="vi", help="Sampling variance column name (default: vi).")
    p_sens.add_argument("--cluster-col", default="study_id", help="Study cluster ID column name (default: study_id).")
    p_sens.add_argument("--covariates", default="", help="Comma-separated moderator column names.")
    p_sens.add_argument("--no-intercept", action="store_true", help="Omit intercept column.")
    p_sens.add_argument("--model", default="CHE", choices=["CHE", "CE", "HE"], help="Working covariance model.")
    p_sens.add_argument(
        "--rhos",
        default=None,
        help="Comma-separated grid of working rho values (default: 0.0,0.2,0.4,0.6,0.8,0.95 for CHE/CE; 0.0 for HE).",
    )
    p_sens.add_argument("--ci-level", type=float, default=0.95, help="Confidence/prediction interval level.")
    p_sens.add_argument("--csv-out", default="", help="Optional output CSV file path.")
    p_sens.add_argument("--json-out", default="", help="Optional output JSON file path.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "fit":
        covs = _parse_covs(args.covariates)
        y, v, cluster, X, names, _ = load_csv_dataset(
            csv_path=args.csv,
            y_col=args.y_col,
            v_col=args.v_col,
            cluster_col=args.cluster_col,
            covariate_cols=covs,
            include_intercept=not args.no_intercept,
        )
        res = fit_cr2meta(
            y=y,
            v=v,
            cluster=cluster,
            X=X,
            model=args.model,
            rho=args.rho,
            add_intercept=False,
            coef_names=names,
            ci_level=args.ci_level,
        )
        pi = prediction_interval(res, level=args.ci_level)
        print(res.summary_table())
        pct = int(round(100 * args.ci_level))
        if pi.estimable:
            print(
                f"{pct}% Prediction Interval (at reference x={pi.x_new.tolist()}): "
                f"[{pi.pi_lower:.4f}, {pi.pi_upper:.4f}] (df_Satt={pi.df_satt:.2f})"
            )
        else:
            print(
                f"{pct}% Prediction Interval (at reference x={pi.x_new.tolist()}): "
                f"NA ({pi.non_estimable_reason})"
            )

        payload = res.to_dict()
        payload["prediction_interval"] = pi.to_dict()

        if args.wald_indices:
            idxs = [int(tok.strip()) for tok in args.wald_indices.split(",") if tok.strip()]
            C_mat = np.zeros((len(idxs), res.n_params), dtype=np.float64)
            for r_i, col_i in enumerate(idxs):
                if col_i < 0 or col_i >= res.n_params:
                    raise ValueError(f"Invalid parameter index {col_i} for p={res.n_params}.")
                C_mat[r_i, col_i] = 1.0
            ahz = wald_test_ahz(res, C=C_mat)
            payload["wald_ahz"] = ahz.to_dict()
            print(
                f"AHZ Omnibus Wald F({ahz.q_num_df}, {ahz.eta_ahz:.2f}) = {ahz.F_stat:.4f}, "
                f"p = {ahz.p_value:.4g} (Q = {ahz.Q_wald:.4f})"
            )

        if args.json_out:
            write_json(payload, args.json_out)
        return 0

    if args.command == "sensitivity":
        covs = _parse_covs(args.covariates)
        if args.rhos is None:
            rhos: Optional[List[float]] = None
        else:
            rhos = [float(tok.strip()) for tok in args.rhos.split(",") if tok.strip()]
            if not rhos:
                raise ValueError("Argument '--rhos' must provide at least one numeric correlation value.")
        y, v, cluster, X, names, _ = load_csv_dataset(
            csv_path=args.csv,
            y_col=args.y_col,
            v_col=args.v_col,
            cluster_col=args.cluster_col,
            covariate_cols=covs,
            include_intercept=not args.no_intercept,
        )
        prof = rho_sensitivity(
            y=y,
            v=v,
            cluster=cluster,
            X=X,
            rhos=rhos,
            model=args.model,
            add_intercept=False,
            coef_names=names,
            ci_level=args.ci_level,
        )
        flat = flatten_sensitivity_rows(prof)
        if args.csv_out:
            write_csv_rows(flat, args.csv_out)
        if args.json_out:
            write_json(prof, args.json_out)
        if not args.csv_out and not args.json_out:
            print(json.dumps(prof, indent=2))
        else:
            unit_lbl = "working correlation" if len(prof) == 1 else "working correlations"
            print(f"Completed rho-sensitivity profile across {len(prof)} {unit_lbl}.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
