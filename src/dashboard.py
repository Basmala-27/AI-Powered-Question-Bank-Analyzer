"""Helpers for the Overview Dashboard (app.py). Plain pandas, no fixed column names."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column guessing
# ---------------------------------------------------------------------------
ROLE_KEYWORDS: Dict[str, List[str]] = {
    "difficulty": ["difficulty", "hardness", "complexity", "level"],
    "topic": ["topic", "chapter", "concept", "unit"],
    "subject": ["subject", "course", "domain", "category"],
    "bloom": ["bloom", "cognitive", "taxonomy"],
    "qtype": ["question_type", "qtype", "type", "format"],
    "usage_freq": ["usage_frequency", "frequency", "freq"],
    "usage_count": ["usage_count", "times_used", "exposure", "usage", "used"],
    "text": ["question_text", "question", "text", "prompt", "stem", "content"],
}


def guess_column(df: pd.DataFrame, role: str, numeric: bool = False) -> Optional[str]:
    """Most likely column for a role (exact name first, then partial match)."""
    cands = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) == numeric]
    low = {c: str(c).lower() for c in cands}
    for key in ROLE_KEYWORDS.get(role, []):
        for c in cands:
            if low[c] == key:
                return c
    for key in ROLE_KEYWORDS.get(role, []):
        for c in cands:
            if key in low[c]:
                return c
    return None


# ---------------------------------------------------------------------------
# Ordinal ordering and distributions
# ---------------------------------------------------------------------------
ORDINAL_RANK = {
    "very easy": 0, "beginner": 1, "easy": 1, "low": 1,
    "medium": 2, "moderate": 2, "intermediate": 2,
    "hard": 3, "difficult": 3, "advanced": 3, "high": 3,
    "very hard": 4, "expert": 4,
    "remember": 1, "understand": 2, "apply": 3, "analyze": 4, "analyse": 4, "evaluate": 5, "create": 6,
}
MISSING_LABEL = "(missing)"


def order_levels(values) -> Optional[List[str]]:
    """Natural order for ordinal labels (Easy < Medium < Hard, L1 < L2 ...) or None."""
    vals = [str(v) for v in values]
    if not vals:
        return None
    low = {v: v.strip().lower() for v in vals}
    if all(re.fullmatch(r"l?\d+", low[v]) for v in vals):
        return sorted(vals, key=lambda v: int(re.sub(r"\D", "", low[v])))
    if all(low[v] in ORDINAL_RANK for v in vals):
        return sorted(vals, key=lambda v: ORDINAL_RANK[low[v]])
    return None


def distribution_frame(df: pd.DataFrame, col: str, include_missing: bool = True) -> pd.DataFrame:
    """Value / Count / Percent for one column, ordinal labels in natural order."""
    s = df[col].astype("string")
    n_missing = int(s.isna().sum())
    counts = s.dropna().str.strip().value_counts()
    order = order_levels(counts.index)
    if order:
        counts = counts.reindex(order)
    out = pd.DataFrame({"Value": counts.index.astype(str), "Count": counts.to_numpy(dtype=int)})
    if include_missing and n_missing:
        out = pd.concat([out, pd.DataFrame({"Value": [MISSING_LABEL], "Count": [n_missing]})], ignore_index=True)
    out["Percent"] = (out["Count"] / max(int(out["Count"].sum()), 1) * 100).round(2)
    return out


def crosstab_frame(df: pd.DataFrame, row: str, col: str, max_rows: int = 25, max_cols: int = 15) -> pd.DataFrame:
    data = df[[row, col]].dropna()
    if data.empty or row == col:
        return pd.DataFrame()
    tab = pd.crosstab(data[row].astype(str), data[col].astype(str))
    r_order = order_levels(tab.index) or tab.sum(axis=1).sort_values(ascending=False).index.tolist()
    c_order = order_levels(tab.columns) or tab.sum(axis=0).sort_values(ascending=False).index.tolist()
    return tab.reindex(index=r_order[:max_rows], columns=c_order[:max_cols]).fillna(0).astype(int)


def weak_topics(df: pd.DataFrame, topic_col: str, ratio: float = 0.5) -> pd.DataFrame:
    """Topics with fewer questions than `ratio` x the average topic size."""
    counts = df[topic_col].dropna().astype(str).value_counts()
    if counts.empty:
        return pd.DataFrame(columns=["Topic", "Questions", "% of average"])
    t = pd.DataFrame({"Topic": counts.index, "Questions": counts.to_numpy()})
    t["% of average"] = (t["Questions"] / counts.mean() * 100).round(1)
    return t[t["Questions"] < ratio * counts.mean()].sort_values("Questions").reset_index(drop=True)


def topic_gaps(df: pd.DataFrame, topic_col: str, level_col: str) -> pd.DataFrame:
    """Topics with no question at one or more levels (e.g. no Hard question)."""
    data = df[[topic_col, level_col]].dropna().astype(str)
    cols = ["Topic", "Questions", "Missing levels"]
    if data.empty:
        return pd.DataFrame(columns=cols)
    tab = pd.crosstab(data[topic_col], data[level_col])
    order = order_levels(tab.columns)
    if order:
        tab = tab[order]
    rows = [{"Topic": t, "Questions": int(r.sum()), "Missing levels": ", ".join(str(c) for c, v in r.items() if v == 0)}
            for t, r in tab.iterrows() if (r == 0).any()]
    return pd.DataFrame(rows, columns=cols).sort_values("Questions")


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
STOP_WORDS = set("""a an the of and or to in on for with is are was were be been by as at from that this these those
it its what which who how why when where do does did can could should would will not no if then than into about
between using use given following describe explain define state write list name identify may might must their
there such each other more most some any both under over through during per via your you we they them""".split())


def word_counts(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.split().str.len().fillna(0).astype(int)


def top_words(series: pd.Series, n: int = 15) -> pd.DataFrame:
    words = series.astype("string").fillna("").str.lower().str.findall(r"[a-z][a-z'\-]{2,}").explode().dropna()
    words = words[~words.isin(STOP_WORDS)]
    return words.value_counts().head(n).rename_axis("Word").reset_index(name="Count")


def text_duplicates(df: pd.DataFrame, text_col: str, max_groups: int = 200) -> Tuple[dict, pd.DataFrame]:
    """Exact repeats after ignoring case, punctuation and extra spaces."""
    key = (df[text_col].astype("string").str.lower().str.replace(r"[^a-z0-9\s]", " ", regex=True)
           .str.replace(r"\s+", " ", regex=True).str.strip())
    valid = key.notna() & (key != "")
    total = int(valid.sum())
    dup = valid & key.duplicated(keep=False)
    empty = pd.DataFrame(columns=["Copies", "Question", "Example rows"])
    if not dup.any():
        return {"groups": 0, "extra_copies": 0, "pct": 0.0, "total": total}, empty
    sub = pd.DataFrame({"key": key[dup], "text": df.loc[dup, text_col].astype(str)})
    table = sub.groupby("key", sort=False).agg(Copies=("text", "size"), Question=("text", "first"))
    table["Example rows"] = sub.index.to_series().groupby(sub["key"], sort=False).agg(
        lambda x: ", ".join(map(str, list(x)[:5])))
    table = table.sort_values("Copies", ascending=False).reset_index(drop=True)
    extra = int((table["Copies"] - 1).sum())
    return ({"groups": len(table), "extra_copies": extra, "pct": round(extra / max(total, 1) * 100, 2),
             "total": total}, table.head(max_groups))
