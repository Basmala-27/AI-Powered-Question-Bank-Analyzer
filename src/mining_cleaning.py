"""Cleaning functions and the data quality report."""
import re
from pathlib import Path

import pandas as pd

from .data_loader import analysis_numeric_columns

# strings that really mean "no value"
MISSING_TOKENS = ["", "na", "n/a", "nan", "none", "null", "-", "--", "?", "unknown"]

# reason for each cleaning step (printed in the notebook and the report)
JUSTIFICATIONS = {
    "column_names": "Column names are converted to lower snake_case so they are easy to use in code and have no hidden spaces.",
    "missing_tokens": "Values like 'N/A', 'null' or an empty string are the same thing as a missing value, so they are converted to NaN first. Otherwise they would be counted as real categories.",
    "whitespace": "Extra spaces make identical values look different ('Easy' vs 'Easy ').",
    "categories": "Different spellings of the same label (easy / EASY / Easy, or 'Evolution and Biodiversity' / 'Evolution Biodiversity') would split one class into several and hurt both the analysis and the classifier. Labels are also written in one style (Title Case).",
    "duplicates": "Repeated rows give those questions extra weight and can leak between the train and test sets later.",
    "missing_drop": "Rows without question text are useless for the text models, so they are dropped.",
    "missing_fill": "Remaining gaps are filled with the median (numeric) or the most frequent value (categorical) so we keep as many rows as possible.",
    "dtypes": "Columns stored as text but containing numbers or dates are converted so that statistics and charts work on them.",
    "short_text": "Questions with only a few words (for example 'Select all that apply.') depend on a missing passage or options, so they carry no information for the text models and are removed.",
    "outliers": "Outliers are only flagged by default. They can be clipped or removed when the user decides they are errors, not real values.",
}


def standardize_column_names(df):
    out = df.copy()
    out.columns = [re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip()).strip("_").lower() for c in out.columns]
    return out


def replace_missing_tokens(df):
    out = df.copy()
    for col in out.select_dtypes(["object", "string"]).columns:
        s = out[col].astype("string").str.strip()
        out[col] = s.mask(s.str.lower().isin(MISSING_TOKENS))
    return out


def strip_text(df):
    out = df.copy()
    for col in out.select_dtypes(["object", "string"]).columns:
        out[col] = out[col].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    return out


_SMALL_WORDS = {"and", "of", "the", "in", "for", "to", "a", "an", "on", "at", "or"}


def label_key(series):
    """Key to decide if two labels are the same (ignores case, spaces, _ - & and the words and/of/the)."""
    key = series.astype("string").str.lower().str.replace("&", " ", regex=False)
    key = key.str.replace(r"[_\-,\s]+", " ", regex=True)
    return key.str.replace(r"\s+", " ", regex=True).str.strip()


def smart_title(text):
    words = str(text).split(" ")
    out = []
    for i, word in enumerate(words):
        if word.isupper() and len(word) > 1:      # MCQ, AI, L1 stay as they are
            out.append(word)
        elif i > 0 and word.lower() in _SMALL_WORDS:
            out.append(word.lower())
        else:
            out.append(word[:1].upper() + word[1:].lower())
    return " ".join(out)


def fix_categories(df, columns, case=None):
    """Make different spellings of the same label the same. Keeps the most common one,
    and writes it in Title Case if case="title"."""
    out = df.copy()
    for col in columns:
        s = out[col].astype("string").str.strip()
        key = label_key(s)
        counts = pd.DataFrame({"key": key, "value": s}).dropna().value_counts().reset_index(name="n")
        counts["has_upper"] = counts["value"].str.contains("[A-Z]")
        best = counts.sort_values(["key", "n", "has_upper"], ascending=[True, False, False])
        best = best.drop_duplicates("key").set_index("key")["value"]
        if case == "title":
            best = best.map(smart_title)
        out[col] = key.map(best).astype("string")
    return out


def group_rare_categories(df, column, min_count=30, other="Other"):
    """New column where categories with fewer than min_count rows become `other`. The original stays."""
    counts = df[column].value_counts()
    rare = set(counts[counts < min_count].index)
    new_name = f"{column}_grouped"
    out = df.copy()
    out[new_name] = out[column].where(~out[column].isin(rare), other)
    return out, new_name, len(rare)


def remove_duplicates(df, text_col=None):
    """Drop duplicate rows and rows with the same question text (ignores case and punctuation)."""
    before = len(df)
    out = df.drop_duplicates()
    if text_col in out.columns:
        key = out[text_col].astype("string").str.lower()
        key = key.str.replace(r"[^\w\s]", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
        out = out[~key.duplicated() | key.isna()]
    return out.reset_index(drop=True), before - len(out)


def handle_missing(df, required=None, strategy="fill", max_missing=0.6):
    """strategy: 'fill' (median / mode), 'drop' (drop rows with any gap) or 'none'."""
    out = df.copy()
    required = [c for c in (required or []) if c in out.columns]
    info = {"dropped_columns": [], "dropped_rows": 0, "filled": {}}
    if strategy == "none":
        return out, info

    # columns that are mostly empty are not worth keeping
    for col in out.columns:
        if col not in required and out[col].isna().mean() > max_missing:
            out = out.drop(columns=col)
            info["dropped_columns"].append(col)

    rows_before = len(out)
    if strategy == "drop":
        out = out.dropna()
    else:
        if required:
            out = out.dropna(subset=required)
        for col in out.columns:
            n_missing = int(out[col].isna().sum())
            if n_missing == 0:
                continue
            if pd.api.types.is_numeric_dtype(out[col]):
                value = out[col].median()
                if (out[col].dropna() % 1 == 0).all():
                    value = round(value)  # counts stay whole numbers
            else:
                mode = out[col].mode()
                value = mode.iloc[0] if len(mode) else "Unknown"
            out[col] = out[col].fillna(value)
            info["filled"][col] = {"count": n_missing, "value": str(value)}
    info["dropped_rows"] = rows_before - len(out)
    return out.reset_index(drop=True), info


def convert_types(df):
    """Convert text columns that are really numbers or dates."""
    out = df.copy()
    for col in out.select_dtypes(["object", "string"]).columns:
        values = out[col].dropna()
        if values.empty:
            continue
        as_number = pd.to_numeric(values, errors="coerce")
        if as_number.notna().mean() > 0.95:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        elif re.search("date|time", col):
            as_date = pd.to_datetime(values, errors="coerce")
            if as_date.notna().mean() > 0.95:
                out[col] = pd.to_datetime(out[col], errors="coerce")
    # float columns that only hold whole numbers (e.g. a usage count) become integers
    for col in out.select_dtypes("float").columns:
        values = out[col]
        if values.notna().all() and (values % 1 == 0).all():
            out[col] = values.astype("int64")
    return out


# outliers

def find_outliers(df, columns=None, method="iqr", threshold=None):
    """True/False table, True = outlier."""
    columns = columns or analysis_numeric_columns(df)
    flags = pd.DataFrame(False, index=df.index, columns=columns)
    for col in columns:
        s = df[col]
        if method == "zscore":
            z = (s - s.mean()) / s.std()
            flags[col] = z.abs() > (threshold or 3)
        else:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            k = threshold or 1.5
            flags[col] = (s < q1 - k * iqr) | (s > q3 + k * iqr)
    return flags


def outlier_summary(df, method="iqr", threshold=None):
    flags = find_outliers(df, method=method, threshold=threshold)
    summary = pd.DataFrame({
        "outliers": flags.sum(),
        "outliers_%": (flags.mean() * 100).round(2),
    })
    return summary.rename_axis("column").reset_index()


def treat_outliers(df, action="clip", method="iqr", threshold=None):
    """action: 'clip' (cap at the bounds), 'remove' (drop the rows) or 'none'."""
    if action == "none":
        return df.copy(), 0
    cols = analysis_numeric_columns(df)
    flags = find_outliers(df, cols, method, threshold)
    if action == "remove":
        keep = ~flags.any(axis=1)
        return df[keep].reset_index(drop=True), int((~keep).sum())

    out = df.copy()
    for col in cols:
        s = df[col]
        if method == "zscore":
            limit = (threshold or 3) * s.std()
            low, high = s.mean() - limit, s.mean() + limit
        else:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            k = threshold or 1.5
            low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        out[col] = s.clip(low, high)
    return out, int(flags.values.sum())


def short_text_mask(df, text_col, min_words=4):
    """True for rows whose question has fewer than min_words words."""
    if text_col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[text_col].astype("string").str.split().str.len().fillna(0) < min_words


def _template_keys(df, text_col, mask_cols=None):
    mask_cols = [c for c in (mask_cols or []) if c in df.columns]
    texts = df[text_col].astype("string").fillna("").str.lower().tolist()
    masks = [df[c].astype("string").fillna("").str.lower().tolist() for c in mask_cols]
    keys = []
    for i, t in enumerate(texts):
        for m in masks:
            if m[i]:
                t = t.replace(m[i], "<X>")
        keys.append(re.sub(r"\d+", "#", re.sub(r"\s+", " ", t)).strip())
    return pd.Series(keys, index=df.index)


def template_duplicates(df, text_col, mask_cols=None):
    """Questions that are the same sentence with only the topic / numbers changed.

    Text is lowercased, the mask_cols values (e.g. topic) become <X> and digits become #.
    Same result = template copy. Returns (extra copies, top repeated templates). Only reported.
    """
    if text_col not in df.columns:
        return 0, pd.DataFrame(columns=["template", "copies"])
    counts = _template_keys(df, text_col, mask_cols).value_counts()
    table = counts[counts > 1].head(10).rename_axis("template").reset_index(name="copies")
    return int((counts - 1).sum()), table


def add_template_id(df, text_col, mask_cols=None, column="template_id"):
    """Same number for all questions of one template (for GroupKFold / GroupShuffleSplit)."""
    out = df.copy()
    keys = _template_keys(out, text_col, mask_cols)
    out[column] = pd.factorize(keys)[0]
    return out


# quality report

def inconsistent_values(df):
    """Columns where one label is written in different ways."""
    found = {}
    for col in df.select_dtypes(["object", "string", "category"]).columns:
        s = df[col].dropna().astype(str)
        if s.nunique() > 50:
            continue
        key = label_key(s)
        spellings = s.groupby(key).unique()
        spellings = spellings[spellings.apply(len) > 1]
        if len(spellings):
            found[col] = {k: list(v) for k, v in spellings.items()}
    return found


def mostly_constant_columns(df, threshold=0.9):
    """Columns where one value fills at least `threshold` of the rows (e.g. 'not_recorded'). Returns (column, value, %)."""
    found = []
    for col in df.columns:
        shares = df[col].astype("string").value_counts(normalize=True)
        if len(shares) and shares.iloc[0] >= threshold:
            found.append((col, str(shares.index[0]), round(float(shares.iloc[0]) * 100, 1)))
    return found


def data_quality_report(df, text_col=None, mask_cols=None, min_words=4):
    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    exact_dups = int(df.duplicated().sum())

    text_dups = 0
    if text_col in df.columns:
        key = df[text_col].astype("string").str.lower().str.replace(r"[^\w\s]", "", regex=True).str.strip()
        text_dups = max(int(key.dropna().duplicated().sum()) - exact_dups, 0)

    short_texts = int(short_text_mask(df, text_col, min_words).sum())
    template_copies, _ = template_duplicates(df, text_col, mask_cols)

    inconsistent = inconsistent_values(df)
    n_cat = max(len(df.select_dtypes(["object", "string", "category"]).columns), 1)

    completeness = 100 * (1 - missing / max(rows * cols, 1))
    uniqueness = 100 * (1 - (exact_dups + text_dups) / max(rows, 1))
    consistency = 100 * (1 - len(inconsistent) / n_cat)

    per_column = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(),
    }).rename_axis("column").reset_index()

    return {
        "rows": rows,
        "columns": cols,
        "missing_cells": missing,
        "duplicate_rows": exact_dups,
        "duplicate_texts": text_dups,
        "short_texts": short_texts,
        "template_copies": template_copies,
        "distinct_templates": rows - template_copies,
        "mostly_constant": mostly_constant_columns(df),
        "inconsistent": inconsistent,
        "outliers": outlier_summary(df),
        "per_column": per_column,
        "completeness": round(completeness, 2),
        "uniqueness": round(uniqueness, 2),
        "consistency": round(consistency, 2),
        "score": round(0.5 * completeness + 0.3 * uniqueness + 0.2 * consistency, 2),
    }


def validation_checks(df, text_col=None):
    """List of (check, passed) to confirm the data is clean."""
    report = data_quality_report(df, text_col)
    return [
        ("No missing values", report["missing_cells"] == 0),
        ("No duplicate rows", report["duplicate_rows"] == 0),
        ("No duplicate question texts", report["duplicate_texts"] == 0),
        ("No inconsistent spellings in categorical columns", not report["inconsistent"]),
        ("No empty column names", all(str(c).strip() for c in df.columns)),
        ("No text columns that are really numbers", not any(
            pd.to_numeric(df[c].dropna(), errors="coerce").notna().mean() > 0.95
            for c in df.select_dtypes(["object", "string"]).columns if df[c].notna().any()
        )),
    ]


def report_to_text(report, log=None, title="Data Quality Report", notes=None):
    lines = [title, "=" * len(title), ""]
    lines += [
        f"Rows: {report['rows']}",
        f"Columns: {report['columns']}",
        f"Missing cells: {report['missing_cells']}",
        f"Exact duplicate rows: {report['duplicate_rows']}",
        f"Duplicate question texts: {report['duplicate_texts']}",
        f"Very short questions (under 4 words): {report.get('short_texts', 0)}",
        f"Template copies (same sentence, only topic / numbers changed): {report.get('template_copies', 0)}",
        f"Distinct templates: {report.get('distinct_templates', 0)} of {report['rows']} rows",
        f"Completeness: {report['completeness']}%",
        f"Uniqueness (exact text only): {report['uniqueness']}%",
        f"Consistency: {report['consistency']}%",
        f"Quality score: {report['score']} / 100 (only counts missing values, exact duplicates and label spelling, not template copies)",
        "",
        "Per column",
        report["per_column"].to_string(index=False),
        "",
    ]
    if report["inconsistent"]:
        lines.append("Inconsistent values")
        for col, groups in report["inconsistent"].items():
            for key, variants in groups.items():
                lines.append(f"  {col}: {variants}")
        lines.append("")
    if report.get("mostly_constant"):
        lines.append("Columns where one value fills 90% or more of the rows")
        for col, value, share in report["mostly_constant"]:
            lines.append(f"  {col}: '{value}' in {share}% of the rows")
        lines.append("")
    outliers = report["outliers"]
    if not outliers.empty:
        lines += ["Outliers (IQR rule)", outliers.to_string(index=False), ""]
    if log:
        lines.append("Cleaning steps and why")
        for key in log.get("steps", []):
            lines.append(f"  - {JUSTIFICATIONS[key]}")
    if notes:
        lines += ["", "Notes"] + [f"  - {n}" for n in notes]
    return "\n".join(lines)


def clean_dataset(df, text_col=None, category_cols=None, required_cols=None,
                  missing_strategy="fill", remove_dups=True, outlier_action="none",
                  outlier_method="iqr", outlier_threshold=None, min_words=None, label_case=None):
    """Run all the cleaning steps. Returns the clean data and a log."""
    log = {"rows_before": len(df), "steps": []}

    out = standardize_column_names(df)
    rename = dict(zip(df.columns, out.columns))
    log["steps"].append("column_names")
    log["renamed"] = {a: b for a, b in rename.items() if a != b}
    text_col = rename.get(text_col, text_col)
    category_cols = [rename.get(c, c) for c in (category_cols or [])]
    required_cols = [rename.get(c, c) for c in (required_cols or [])] or ([text_col] if text_col else [])

    out = replace_missing_tokens(out)
    log["steps"].append("missing_tokens")
    out = strip_text(out)
    log["steps"].append("whitespace")

    if min_words and text_col in out.columns:
        short = short_text_mask(out, text_col, min_words)
        log["short_removed"] = int(short.sum())
        out = out[~short].reset_index(drop=True)
        log["steps"].append("short_text")

    if category_cols:
        out = fix_categories(out, category_cols, label_case)
        log["steps"].append("categories")

    if remove_dups:
        out, n = remove_duplicates(out, text_col)
        log["duplicates_removed"] = n
        log["steps"].append("duplicates")

    out, info = handle_missing(out, required_cols, missing_strategy)
    log["missing"] = info
    if info["dropped_rows"]:
        log["steps"].append("missing_drop")
    if info["filled"]:
        log["steps"].append("missing_fill")

    out = convert_types(out)
    log["steps"].append("dtypes")

    out, n = treat_outliers(out, outlier_action, outlier_method, outlier_threshold)
    log["outliers_treated"] = n
    log["steps"].append("outliers")

    log["rows_after"] = len(out)
    return out, log


def save_report(text, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
