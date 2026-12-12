"""Unit tests for CLI subcommands, CSV/JSON utilities, and input validation edge cases."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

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
    rho_sensitivity,
    wald_test_ahz,
    write_csv_rows,
    write_json,
)
from cr2meta.cli import main as cli_main


class TestCLIAndEdgeCases(unittest.TestCase):
    def test_01_invalid_y_raises(self) -> None:
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1], v=[0.05], cluster=["S1"])
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, float("nan")], v=[0.05, 0.05], cluster=["S1", "S2"])

    def test_02_single_cluster_raises(self) -> None:
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2, 0.3], v=[0.05, 0.05, 0.05], cluster=["S1", "S1", "S1"])

    def test_03_mismatched_cluster_or_v_length_raises(self) -> None:
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2, 0.3], v=[0.05, 0.05, 0.05], cluster=["S1", "S2"])
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2, 0.3], v=[0.05, 0.05], cluster=["S1", "S2", "S3"])

    def test_04_nonpositive_sampling_variance_raises(self) -> None:
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2], v=[0.05, 0.0], cluster=["S1", "S2"])
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2], v=[0.05, -0.01], cluster=["S1", "S2"])

    def test_05_rank_deficient_design_matrix_raises(self) -> None:
        X_collinear = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2, 0.3, 0.4], v=[0.05] * 4, cluster=["A", "B", "C", "D"], X=X_collinear)

    def test_06_unsupported_model_and_ci_level_raises(self) -> None:
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2, 0.3], v=[0.05] * 3, cluster=["A", "B", "C"], model="FE")
        with self.assertRaises(ValueError):
            fit_cr2meta(y=[0.1, 0.2, 0.3], v=[0.05] * 3, cluster=["A", "B", "C"], ci_level=1.05)

    def test_07_invalid_custom_sigma_raises(self) -> None:
        # Non-symmetric Sigma_j
        with self.assertRaises(ValueError):
            fit_cr2meta(
                y=[0.1, 0.2, 0.3],
                v=None,
                cluster=["A", "A", "B"],
                sigma_list=[np.array([[0.05, 0.02], [0.01, 0.05]]), np.array([[0.05]])],
            )
        # Non-positive-definite Sigma_j
        with self.assertRaises(ValueError):
            fit_cr2meta(
                y=[0.1, 0.2, 0.3],
                v=None,
                cluster=["A", "A", "B"],
                sigma_list=[np.array([[0.05, 0.09], [0.09, 0.05]]), np.array([[0.05]])],
            )

    def test_08_invalid_contrast_and_wald_constraints_raise(self) -> None:
        fit = fit_cr2meta(
            y=[0.1, 0.25, 0.3, -0.1, 0.4, 0.2],
            v=[0.05] * 6,
            cluster=["S1", "S1", "S2", "S3", "S4", "S5"],
            X=np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
            add_intercept=True,
        )
        with self.assertRaises(ValueError):
            contrast_test(fit, c=[0.0, 0.0])
        with self.assertRaises(ValueError):
            contrast_test(fit, c=[1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            wald_test_ahz(fit, C=np.array([[0.0, 1.0], [0.0, 2.0]]))
        with self.assertRaises(ValueError):
            prediction_interval(fit, x_new=[1.0, 2.0, 3.0])

    def test_09_result_to_dict_and_summary_table_serialization(self) -> None:
        fit = fit_cr2meta(
            y=[0.15, 0.32, 0.28, -0.05, 0.41, 0.22, 0.19, 0.37],
            v=[0.04, 0.05, 0.06, 0.05, 0.04, 0.07, 0.05, 0.04],
            cluster=["C1", "C1", "C2", "C3", "C4", "C4", "C5", "C6"],
            X=np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float),
            add_intercept=True,
            coef_names=["intercept", "biomarker"],
        )
        d = fit.to_dict()
        self.assertEqual(d["model"], "CHE")
        self.assertEqual(d["n_clusters"], 6)
        self.assertEqual(d["n_obs"], 8)
        self.assertEqual(len(d["coefficients"]), 2)
        s = json.dumps(d)
        self.assertIn("biomarker", s)
        tbl = fit.summary_table(digits=3)
        self.assertIn("cr2meta (CHE)", tbl)
        self.assertIn("biomarker", tbl)

    def test_10_load_csv_dataset_on_bundled_use_case_1(self) -> None:
        uc1_csv = REPO_ROOT / "data" / "clinical_rct_multiendpoint.csv"
        y, v, cl, X, names, rows = load_csv_dataset(
            uc1_csv, covariate_cols=["is_biomarker", "followup_months_c", "active_control"]
        )
        self.assertEqual(y.size, 54)
        self.assertEqual(v.size, 54)
        self.assertEqual(len(set(cl)), 18)
        self.assertEqual(X.shape, (54, 4))
        self.assertEqual(names, ["intercept", "is_biomarker", "followup_months_c", "active_control"])
        self.assertEqual(len(rows), 54)

    def test_11_load_csv_dataset_on_bundled_use_case_2(self) -> None:
        uc2_csv = REPO_ROOT / "data" / "school_intervention_subscales.csv"
        y, v, cl, X, names, _ = load_csv_dataset(
            uc2_csv,
            covariate_cols=["intensive_coaching", "format_small_group", "format_digital", "dosage_10h"],
        )
        self.assertEqual(y.size, 76)
        self.assertEqual(len(set(cl)), 24)
        self.assertEqual(X.shape, (76, 5))
        self.assertEqual(len(names), 5)

    def test_12_cli_fit_subcommand_with_wald_and_json_export(self) -> None:
        uc2_csv = REPO_ROOT / "data" / "school_intervention_subscales.csv"
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "fit_out.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "fit",
                        str(uc2_csv),
                        "--covariates",
                        "intensive_coaching,format_small_group,format_digital,dosage_10h",
                        "--model",
                        "CHE",
                        "--rho",
                        "0.6",
                        "--wald-indices",
                        "2,3",
                        "--json-out",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            stdout_txt = buf.getvalue()
            self.assertIn("AHZ Omnibus Wald F", stdout_txt)
            self.assertIn("Prediction Interval", stdout_txt)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("wald_ahz", payload)
            self.assertIn("prediction_interval", payload)
            self.assertEqual(payload["n_clusters"], 24)

    def test_13_cli_sensitivity_subcommand_csv_and_json(self) -> None:
        uc1_csv = REPO_ROOT / "data" / "clinical_rct_multiendpoint.csv"
        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "sens.csv"
            out_json = Path(td) / "sens.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "sensitivity",
                        str(uc1_csv),
                        "--covariates",
                        "is_biomarker,followup_months_c",
                        "--model",
                        "CHE",
                        "--rhos",
                        "0.2,0.6,0.8",
                        "--csv-out",
                        str(out_csv),
                        "--json-out",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.exists())
            prof = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(prof), 3)

    def test_14_flatten_and_write_helpers_error_on_empty_csv(self) -> None:
        with self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as td:
                write_csv_rows([], Path(td) / "empty.csv")
        prof = rho_sensitivity(
            y=[0.1, 0.2, 0.3, 0.4, 0.25, 0.35],
            v=[0.05] * 6,
            cluster=["A", "A", "B", "C", "D", "D"],
            rhos=[0.0, 0.5],
        )
        flat = flatten_sensitivity_rows(prof)
        self.assertEqual(len(flat), 2)
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "p.json"
            write_json(flat, jp)
            self.assertEqual(len(json.loads(jp.read_text(encoding="utf-8"))), 2)


if __name__ == "__main__":
    unittest.main()
