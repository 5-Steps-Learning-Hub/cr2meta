"""CSV reading, cross-platform Rscript discovery, and strict JSON/CSV utilities for cr2meta."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

MISSING_ID_SENTINELS = {"na", "nan", "null", "none"}


def _is_usable_rscript(path: Path) -> Tuple[bool, str]:
    """Verify that a candidate Rscript path exists, is a regular file, and has executable permission."""
    if not path.exists():
        return False, "does not exist"
    if not path.is_file():
        return False, "not a regular file"
    if os.name == "nt":
        if path.suffix.lower() not in {".exe", ".cmd", ".bat", ".com"}:
            return False, "missing Windows executable extension (.exe/.cmd/.bat)"
        try:
            if path.stat().st_size <= 0:
                return False, "empty file"
        except OSError:
            return False, "unreadable file"
        return True, "ok"
    if not os.access(path, os.X_OK):
        return False, "not executable (missing POSIX execute permission)"
    return True, "ok"


def resolve_rscript(explicit_path: Optional[str] = None) -> str:
    """Locate an executable Base R 'Rscript' binary across POSIX and Windows environments."""
    labeled_candidates: List[Tuple[str, str, bool]] = []
    if explicit_path is not None and str(explicit_path).strip() != "":
        labeled_candidates.append(("explicit_path", str(explicit_path).strip(), True))
    for env_key in ("CR2META_RSCRIPT", "RSCRIPT"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            labeled_candidates.append((env_key, env_val, True))

    which_r = shutil.which("Rscript")
    if which_r:
        labeled_candidates.append(("PATH", which_r, False))

    if os.name == "nt":
        prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "R"
        if prog_files.is_dir():
            for r_dir in sorted(prog_files.glob("R-*"), reverse=True):
                exe = r_dir / "bin" / "Rscript.exe"
                labeled_candidates.append(("ProgramFiles", str(exe), False))
    else:
        for sys_cand in ("/usr/bin/Rscript", "/usr/local/bin/Rscript", "/opt/homebrew/bin/Rscript"):
            labeled_candidates.append(("system", sys_cand, False))

    skipped_overrides: List[str] = []
    for source_label, cand_str, is_override in labeled_candidates:
        p = Path(cand_str)
        usable, reason = _is_usable_rscript(p)
        if usable:
            return str(p)
        if is_override:
            skipped_overrides.append(f"{source_label}={cand_str!r} ({reason})")

    override_note = (
        f" Skipped unusable override(s): {'; '.join(skipped_overrides)}."
        if skipped_overrides
        else ""
    )
    raise RuntimeError(
        "Unable to locate an executable 'Rscript' binary."
        + override_note
        + " Install Base R (>= 4.0) and add 'Rscript' to PATH, "
        "or set CR2META_RSCRIPT to a valid executable Rscript path."
    )


def _sanitize_json_tree(obj: Any) -> Any:
    """Recursively convert any non-finite float values to None so strict RFC 8259 JSON is emitted."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_tree(v) for v in obj]
    return obj


def _parse_csv_cluster_id(raw_val: Optional[str], row_idx: int, col_name: str) -> str:
    """Preserve exact character cluster IDs (including leading zeros) while rejecting missing tokens."""
    if raw_val is None:
        raise ValueError(f"Missing cluster identifier in column '{col_name}' at CSV row {row_idx + 1}.")
    trimmed = raw_val.strip()
    if trimmed == "" or trimmed.lower() in MISSING_ID_SENTINELS:
        raise ValueError(
            f"Missing or sentinel cluster identifier {raw_val!r} in column '{col_name}' at CSV row {row_idx + 1}."
        )
    return raw_val


def _parse_csv_float(raw_val: Optional[str], row_idx: int, col_name: str) -> float:
    if raw_val is None or raw_val.strip() == "" or raw_val.strip().lower() in MISSING_ID_SENTINELS:
        raise ValueError(f"Missing numeric value in column '{col_name}' at CSV row {row_idx + 1}.")
    try:
        val = float(raw_val)
    except ValueError as exc:
        raise ValueError(f"Non-numeric value {raw_val!r} in column '{col_name}' at CSV row {row_idx + 1}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value {raw_val!r} in column '{col_name}' at CSV row {row_idx + 1}.")
    return val


def load_csv_dataset(
    csv_path: Union[str, Path],
    y_col: str = "yi",
    v_col: str = "vi",
    cluster_col: str = "study_id",
    covariate_cols: Optional[Sequence[str]] = None,
    include_intercept: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, List[str], List[Dict[str, str]]]:
    """Load an effect-size CSV table and build (y, v, cluster, X, coef_names, raw_rows)."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{path}' has no header row.")
        fields = list(reader.fieldnames)
        for req in (y_col, v_col, cluster_col):
            if req not in fields:
                raise ValueError(f"Required column '{req}' not found in '{path}' (columns: {fields}).")
        covs = list(covariate_cols) if covariate_cols is not None else []
        seen_covs: Dict[str, int] = {}
        for idx_c, c in enumerate(covs):
            if c not in fields:
                raise ValueError(f"Covariate column '{c}' not found in '{path}' (columns: {fields}).")
            if c in seen_covs:
                raise ValueError(
                    f"Duplicate covariate column '{c}' specified in 'covariate_cols' "
                    f"at positions {seen_covs[c]} and {idx_c}."
                )
            seen_covs[c] = idx_c
            if include_intercept and c == "intercept":
                raise ValueError(
                    "Covariate column 'intercept' collides with the automatically generated 'intercept' term; "
                    "rename the CSV column or pass include_intercept=False (--no-intercept)."
                )
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError(f"CSV file '{path}' must contain at least 2 effect-size rows.")

    y = np.array([_parse_csv_float(r.get(y_col), i, y_col) for i, r in enumerate(rows)], dtype=np.float64)
    v = np.array([_parse_csv_float(r.get(v_col), i, v_col) for i, r in enumerate(rows)], dtype=np.float64)
    cluster = [_parse_csv_cluster_id(r.get(cluster_col), i, cluster_col) for i, r in enumerate(rows)]

    cols: List[np.ndarray] = []
    names: List[str] = []
    if include_intercept:
        cols.append(np.ones(len(rows), dtype=np.float64))
        names.append("intercept")
    for c in covs:
        cols.append(np.array([_parse_csv_float(r.get(c), i, c) for i, r in enumerate(rows)], dtype=np.float64))
        names.append(c)

    if not cols:
        raise ValueError("Design matrix must include an intercept or at least one covariate column.")

    X = np.column_stack(cols)
    return y, v, cluster, X, names, rows


def write_json(data: Any, out_path: Union[str, Path]) -> None:
    """Write structured dictionary/list output as strict RFC 8259 UTF-8 JSON (no NaN/Infinity tokens)."""
    clean_data = _sanitize_json_tree(data)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(clean_data, f, indent=2, allow_nan=False)
        f.write("\n")


def flatten_sensitivity_rows(profile: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten rho-sensitivity profile records into flat tabular rows for CSV export."""
    flat_rows: List[Dict[str, Any]] = []
    for rec in profile:
        base = {
            "rho": "custom" if rec["rho"] is None else rec["rho"],
            "model": rec["model"],
            "tau2": rec["tau2"],
            "omega2": rec["omega2"],
            "total_heterogeneity": rec["total_heterogeneity"],
            "reml_loglik": "" if rec["reml_loglik"] is None else rec["reml_loglik"],
            "pi_lower": "" if rec["pi_lower"] is None else rec["pi_lower"],
            "pi_upper": "" if rec["pi_upper"] is None else rec["pi_upper"],
        }
        for pname, pvals in rec["coefficients"].items():
            row = dict(base)
            row["parameter"] = pname
            for pk, pv in pvals.items():
                row[pk] = "" if pv is None else pv
            flat_rows.append(row)
    return flat_rows


def write_csv_rows(rows: Sequence[Dict[str, Any]], out_path: Union[str, Path]) -> None:
    """Write a sequence of uniform dictionaries to a UTF-8 CSV file."""
    if not rows:
        raise ValueError("Cannot write empty row sequence to CSV.")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
