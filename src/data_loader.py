from __future__ import annotations

import io
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read supported uploads with delimiter and encoding detection."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(raw))
    elif name.endswith((".csv", ".tsv", ".txt")):
        df = _read_delimited(raw, tab=name.endswith(".tsv"))
    else:
        raise ValueError("Please upload a CSV, TSV or Excel file.")
    return _prepare_columns(df)


def _read_delimited(raw: bytes, tab: bool = False) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            sample = raw.decode(encoding)[:50000]
            break
        except UnicodeDecodeError:
            continue
    if tab:
        delimiter = "\t"
    else:
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    return pd.read_csv(io.BytesIO(raw), sep=delimiter, encoding=encoding, low_memory=False)


def _prepare_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Give every column a usable, unique name for the UI and pipelines."""
    out = df.copy()
    seen = set()
    names = []
    for i, col in enumerate(out.columns):
        base = str(col).strip() or f"column_{i + 1}"
        name, suffix = base, 2
        while name in seen:
            name = f"{base}_{suffix}"
            suffix += 1
        names.append(name)
        seen.add(name)
    out.columns = names
    if out.shape[1] == 0 or out.empty:
        raise ValueError("The dataset must contain columns and at least one record.")
    return out


def load_local_csv(path: str | Path) -> pd.DataFrame:
    return _prepare_columns(_read_delimited(Path(path).read_bytes(), str(path).lower().endswith(".tsv")))


def analysis_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric measures, excluding columns identified as IDs."""
    return infer_column_roles(df)["numeric"]


def infer_column_roles(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Classify columns dynamically into id, text, numeric, categorical, and datetime roles
    without relying on hardcoded dataset column names.
    """
    roles: Dict[str, List[str]] = {
        "id": [],
        "text": [],
        "numeric": [],
        "categorical": [],
        "datetime": [],
    }

    n_rows = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            roles["datetime"].append(col)
            continue

        if pd.api.types.is_numeric_dtype(s):
            is_id_name = col.lower() in {"id", "index"} or col.lower().endswith("_id")
            if is_id_name:
                roles["id"].append(col)
            else:
                roles["numeric"].append(col)
            continue

        non_null = s.dropna().astype(str).str.strip()
        if len(non_null) == 0:
            roles["categorical"].append(col)
            continue

        uniq_ratio = non_null.nunique() / max(len(non_null), 1)
        avg_words = non_null.str.split().str.len().mean()
        avg_len = non_null.str.len().mean()
        is_id_name = col.lower() in {"id", "index"} or col.lower().endswith("_id")

        if is_id_name and uniq_ratio > 0.85:
            roles["id"].append(col)
        elif avg_words >= 4.0 or (avg_len >= 35 and uniq_ratio > 0.35):
            roles["text"].append(col)
        else:
            roles["categorical"].append(col)

    return roles


def compute_data_quality_score(df: pd.DataFrame) -> Tuple[float, Dict[str, float]]:
    """Compute a 0-100 data quality score from completeness, uniqueness, and consistency."""
    if df.empty:
        return 0.0, {"completeness": 0.0, "uniqueness": 0.0, "consistency": 0.0}

    total_cells = df.shape[0] * df.shape[1]
    missing_cells = int(df.isna().sum().sum())
    completeness = 100.0 * (1.0 - missing_cells / max(total_cells, 1))

    dup_count = int(df.duplicated().sum())
    uniqueness = 100.0 * (1.0 - dup_count / max(len(df), 1))

    # Check whitespace/placeholder anomalies in string columns
    bad_tokens = {"missing", "unknown", "unknown_category", "n/a", "na", "null", "none", ""}
    str_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    bad_hits = 0
    str_cells = 0
    for c in str_cols[:15]:
        vals = df[c].dropna().astype(str).str.strip().str.lower()
        str_cells += len(vals)
        bad_hits += int(vals.isin(bad_tokens).sum())
    consistency = 100.0 if str_cells == 0 else 100.0 * (1.0 - bad_hits / str_cells)

    score = round(0.45 * completeness + 0.30 * uniqueness + 0.25 * consistency, 1)
    return score, {
        "completeness": round(completeness, 2),
        "uniqueness": round(uniqueness, 2),
        "consistency": round(consistency, 2),
    }
