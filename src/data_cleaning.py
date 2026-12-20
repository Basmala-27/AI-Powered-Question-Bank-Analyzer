from __future__ import annotations

import difflib
import hashlib
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PLACEHOLDER_TOKENS = {"missing", "unknown", "unknown_category", "n/a", "na", "null", "none", "?"}


def _stable_hash_int(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def inspect_missing_and_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column data quality audit table."""
    rows = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        placeholders = 0
        if not pd.api.types.is_numeric_dtype(s):
            vals = s.dropna().astype(str).str.strip().str.lower()
            placeholders = int(vals.isin(PLACEHOLDER_TOKENS).sum())
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "null_count": nulls,
                "null_pct": round(nulls / n * 100, 2),
                "placeholder_count": placeholders,
                "unique_values": int(s.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def normalize_placeholders_and_text(
    df: pd.DataFrame, columns: List[str] | None = None
) -> Tuple[pd.DataFrame, List[str]]:
    """Trim whitespace and convert placeholder tokens to NaN across string columns."""
    out = df.copy()
    logs: List[str] = []
    target_cols = columns if columns is not None else [
        c for c in out.columns if not pd.api.types.is_numeric_dtype(out[c])
    ]

    converted = 0
    for col in target_cols:
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        s = out[col].astype("string").str.strip()
        mask = s.str.lower().isin(PLACEHOLDER_TOKENS)
        hits = int(mask.sum())
        if hits > 0:
            s = s.mask(mask, pd.NA)
            converted += hits
        out[col] = s

    if converted > 0:
        logs.append(f"Converted {converted} placeholder/blank tokens to missing (NaN).")
    else:
        logs.append("Trimmed whitespace across string columns (no placeholder tokens found).")
    return out, logs


def drop_duplicate_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    before = len(df)
    out = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(out)
    return out, f"Removed {removed} duplicate rows ({before} -> {len(out)})."


def impute_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
    constant_value: str = "Unknown",
    columns: List[str] | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Impute missing values dynamically using mean, median, mode, constant, or row drop."""
    out = df.copy()
    logs: List[str] = []
    cols = columns if columns is not None else list(out.columns)

    drop_cols = [c for c in cols if (numeric_strategy == "drop" if pd.api.types.is_numeric_dtype(out[c])
                                    else categorical_strategy == "drop")]
    if drop_cols:
        before = len(out)
        out = out.dropna(subset=drop_cols).reset_index(drop=True)
        logs.append(f"Dropped {before - len(out)} rows missing values in {drop_cols}.")

    for col in cols:
        n_miss = int(out[col].isna().sum())
        if n_miss == 0:
            continue

        if pd.api.types.is_numeric_dtype(out[col]):
            if out[col].notna().sum() == 0:
                logs.append(f"Skipped '{col}' because it has no numeric values to estimate from.")
                continue
            if numeric_strategy == "mean":
                val = float(out[col].mean())
            elif numeric_strategy == "mode":
                m = out[col].mode()
                val = float(m.iloc[0]) if len(m) > 0 else 0.0
            else:
                val = float(out[col].median())
            try:
                out[col] = out[col].fillna(val)
            except (TypeError, ValueError):
                out[col] = out[col].astype("Float64").fillna(val)
            logs.append(f"Imputed {n_miss} missing values in '{col}' using {numeric_strategy} ({val:.3f}).")
        else:
            if categorical_strategy == "constant":
                val = constant_value
            else:
                m = out[col].mode(dropna=True)
                val = str(m.iloc[0]) if len(m) > 0 else constant_value
            out[col] = out[col].astype("string").fillna(val)
            logs.append(f"Imputed {n_miss} missing values in '{col}' using {categorical_strategy} ('{val}').")

    if not logs:
        logs.append("No missing values required imputation.")
    return out, logs


def handle_outliers(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "iqr",
    action: str = "clip",
    z_thresh: float = 3.0,
) -> Tuple[pd.DataFrame, List[str]]:
    """Detect and clip or remove numeric outliers using IQR or Z-score."""
    out = df.copy()
    logs: List[str] = []
    if not columns:
        return out, ["No numeric columns selected for outlier handling."]

    keep_mask = pd.Series(True, index=out.index)
    for col in columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        s = out[col].dropna()
        if len(s) < 4:
            continue

        if method == "zscore":
            mean, std = float(s.mean()), float(s.std())
            if std == 0:
                continue
            low, high = mean - z_thresh * std, mean + z_thresh * std
        else:
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        outlier_mask = ((out[col] < low) | (out[col] > high)).fillna(False)
        count = int(outlier_mask.sum())
        if count == 0:
            continue

        if action == "remove":
            keep_mask &= ~outlier_mask
            logs.append(f"Marked {count} outliers in '{col}' outside [{low:.2f}, {high:.2f}] for removal.")
        else:
            out[col] = out[col].astype("Float64").clip(lower=low, upper=high)
            logs.append(f"Clipped {count} outliers in '{col}' to [{low:.2f}, {high:.2f}] ({method.upper()}).")

    if action == "remove":
        before = len(out)
        out = out.loc[keep_mask].reset_index(drop=True)
        logs.append(f"Removed {before - len(out)} outlier rows total.")

    if not logs:
        logs.append("No outliers detected under the selected thresholds.")
    return out, logs


def convert_column_to_numeric(df: pd.DataFrame, col: str) -> Tuple[pd.DataFrame, str]:
    """Extract numeric values from mixed text/number strings (e.g. '8 hours', '80%')."""
    out = df.copy()
    extracted = out[col].astype(str).str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    converted = pd.to_numeric(extracted, errors="coerce")
    valid = int(converted.notna().sum())
    out[col] = converted
    return out, f"Converted '{col}' to numeric ({valid}/{len(out)} valid values parsed)."


def enrich_missing_question_labels(df: pd.DataFrame, text_col: str = "question") -> Tuple[pd.DataFrame, List[str]]:
    """
    Add structural text features without inventing observed usage labels.
    """
    out = df.copy()
    logs: List[str] = []

    if text_col in out.columns:
        txt = out[text_col].fillna("").astype(str)
        if "word_count" not in out.columns:
            out["word_count"] = txt.str.split().str.len()
            logs.append("Added engineered feature 'word_count'.")
        if "char_count" not in out.columns:
            out["char_count"] = txt.str.len()
            logs.append("Added engineered feature 'char_count'.")

    return out, logs


def _normalize_category_key(value: str) -> str:
    """Lowercase, strip punctuation/extra spaces so case/spacing variants match."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def _format_category_label(value: str, case_format: str) -> str:
    text = re.sub(r"\s+", " ", str(value).strip())
    if case_format == "Title Case":
        return text.title()
    if case_format == "UPPERCASE":
        return text.upper()
    if case_format == "lowercase":
        return text.lower()
    return text


def suggest_category_merges(
    df: pd.DataFrame,
    col: str,
    similarity_threshold: float = 0.78,
    case_format: str = "Title Case",
) -> pd.DataFrame:
    """
    Group inconsistent categorical spellings (case, whitespace, punctuation, typos
    like 'hard', 'Hard', 'Haard') and suggest a canonical label per group.
    Returns a DataFrame with columns: original_value, count, suggested_value, match_reason.
    """
    vc = df[col].dropna().astype(str).value_counts()
    if vc.empty:
        return pd.DataFrame(columns=["original_value", "count", "suggested_value", "match_reason"])

    # Cluster values in descending frequency order so the most common spelling anchors each group
    clusters: List[Dict[str, object]] = []
    rows = []

    for val, cnt in vc.items():
        norm_key = _normalize_category_key(val)
        matched_cluster = None
        match_reason = "Anchor (Unchanged)"

        for cl in clusters:
            anchor_key = str(cl["norm_key"])
            if norm_key == anchor_key:
                matched_cluster = cl
                match_reason = "Case / Spacing / Punctuation"
                break
            ratio = difflib.SequenceMatcher(None, norm_key, anchor_key).ratio()
            if ratio >= similarity_threshold:
                matched_cluster = cl
                match_reason = f"Fuzzy Typo ({ratio:.0%})"
                break

        if matched_cluster is None:
            canonical = _format_category_label(val, case_format)
            clusters.append({"norm_key": norm_key, "canonical": canonical})
            target = canonical
            if target != val:
                match_reason = f"Reformatted ({case_format})"
        else:
            target = str(matched_cluster["canonical"])

        rows.append(
            {
                "original_value": str(val),
                "count": int(cnt),
                "new_value": target,
                "match_reason": match_reason,
            }
        )

    return pd.DataFrame(rows)


def apply_category_mapping(
    df: pd.DataFrame,
    col: str,
    mapping: Dict[str, str],
) -> Tuple[pd.DataFrame, str]:
    """
    Apply a {original_value: new_value} mapping to a column and return the cleaned
    DataFrame plus a concise audit message showing unique-count reduction (e.g. 19 -> 3).
    """
    out = df.copy()
    before_unique = int(out[col].dropna().astype(str).nunique())

    clean_map = {str(k): str(v).strip() for k, v in mapping.items() if str(v).strip() != ""}
    series = out[col].astype("string")
    non_null_mask = series.notna()
    original_vals = series.loc[non_null_mask].astype(str)
    mapped_vals = original_vals.map(lambda x: clean_map.get(x, x))
    changed_rows = int((original_vals != mapped_vals).sum())

    out.loc[non_null_mask, col] = mapped_vals
    after_unique = int(out[col].dropna().astype(str).nunique())

    msg = (
        f"Merged categories in '{col}': {before_unique} → {after_unique} unique values "
        f"({changed_rows:,} rows updated)."
    )
    return out, msg


def remove_selected_values(
    df: pd.DataFrame,
    col: str,
    values_to_remove: List[str],
    mode: str = "to_nan",
    case_insensitive: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """
    Remove selected unique values (or custom text such as 'null', 'N/A', 'none')
    from a column by either converting them to real NaN or dropping matching rows.
    """
    out = df.copy()
    targets = [str(v).strip() for v in values_to_remove if str(v).strip() != ""]
    if not targets:
        return out, "No values specified for removal."

    s_str = out[col].astype("string").str.strip()
    if case_insensitive:
        target_set = {t.lower() for t in targets}
        mask = s_str.notna() & s_str.str.lower().isin(target_set)
    else:
        target_set = set(targets)
        mask = s_str.notna() & s_str.isin(target_set)

    matched = int(mask.sum())
    if matched == 0:
        return out, f"No matching values found in '{col}' for {targets}."

    if mode == "drop_rows":
        before = len(out)
        out = out.loc[~mask].reset_index(drop=True)
        return out, f"Dropped {before - len(out):,} rows from '{col}' matching {targets}."

    out.loc[mask, col] = pd.NA
    return out, f"Converted {matched:,} values in '{col}' matching {targets} to missing (NaN)."


NUMERIC_METHODS = ("median", "mean", "constant", "drop rows", "leave as is")
CATEGORICAL_METHODS = ("mode", "constant", "drop rows", "leave as is")


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of columns that contain missing values."""
    n = max(len(df), 1)
    rows = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        if miss > 0:
            rows.append(
                {
                    "Column": col,
                    "Type": "Numeric" if pd.api.types.is_numeric_dtype(df[col]) else "Categorical",
                    "Missing": miss,
                    "Missing %": round(miss / n * 100, 2),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["Column", "Type", "Missing", "Missing %"])
    return pd.DataFrame(rows).sort_values("Missing", ascending=False).reset_index(drop=True)


def describe_plan(series: pd.Series, method: str, constant=None) -> str:
    """Return a human-readable preview of what a missing-value method will do."""
    n_miss = int(series.isna().sum())
    if method == "leave as is":
        return f"Keep {n_miss:,} missing values unchanged."
    if method == "drop rows":
        return f"Drop {n_miss:,} rows where '{series.name}' is missing."
    if method == "constant":
        val = "Unknown" if constant is None else constant
        return f"Fill {n_miss:,} missing values with {val!r}."
    if method == "median":
        med = series.median()
        return f"Fill {n_miss:,} missing values with median ({med:.4g})." if pd.notna(med) else f"Fill {n_miss:,} missing values with 0."
    if method == "mean":
        avg = series.mean()
        return f"Fill {n_miss:,} missing values with mean ({avg:.4g})." if pd.notna(avg) else f"Fill {n_miss:,} missing values with 0."
    if method == "mode":
        modes = series.dropna().mode()
        fill = modes.iloc[0] if not modes.empty else "Unknown"
        return f"Fill {n_miss:,} missing values with mode ({fill!r})."
    return f"Apply '{method}' to {n_miss:,} missing values."


def apply_missing_plan(df: pd.DataFrame, plan: Dict[str, Tuple[str, object]]) -> Tuple[pd.DataFrame, List[str]]:
    """Apply per-column missing-value handling methods and return (cleaned_df, logs)."""
    out = df.copy()
    logs: List[str] = []
    for col, (method, constant) in plan.items():
        if col not in out.columns:
            continue
        n_miss = int(out[col].isna().sum())
        if n_miss == 0 or method == "leave as is":
            continue
        if method == "drop rows":
            before = len(out)
            out = out.dropna(subset=[col]).reset_index(drop=True)
            logs.append(f"Dropped {before - len(out):,} rows with missing '{col}'.")
        elif method == "constant":
            fill_val = ("Unknown" if not pd.api.types.is_numeric_dtype(out[col]) else 0) if constant is None else constant
            out[col] = out[col].fillna(fill_val)
            logs.append(f"Filled {n_miss:,} missing '{col}' values with {fill_val!r}.")
        elif method == "median":
            med = out[col].median()
            fill_val = med if pd.notna(med) else 0
            out[col] = out[col].fillna(fill_val)
            logs.append(f"Filled {n_miss:,} missing '{col}' values with median ({fill_val}).")
        elif method == "mean":
            avg = out[col].mean()
            fill_val = avg if pd.notna(avg) else 0
            out[col] = out[col].fillna(fill_val)
            logs.append(f"Filled {n_miss:,} missing '{col}' values with mean ({fill_val:.4g}).")
        elif method == "mode":
            modes = out[col].dropna().mode()
            fill_val = modes.iloc[0] if not modes.empty else "Unknown"
            out[col] = out[col].fillna(fill_val)
            logs.append(f"Filled {n_miss:,} missing '{col}' values with mode ({fill_val!r}).")
    return out, logs
