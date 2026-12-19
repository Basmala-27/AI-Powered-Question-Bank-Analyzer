from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def numeric_summary(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """Compute mean, median, mode, std, min, quartiles, and max for numeric columns."""
    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        m = s.mode()
        rows.append(
            {
                "column": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 3),
                "median": round(float(s.median()), 3),
                "mode": round(float(m.iloc[0]), 3) if len(m) > 0 else np.nan,
                "std": round(float(s.std()), 3),
                "min": round(float(s.min()), 3),
                "q25": round(float(s.quantile(0.25)), 3),
                "q75": round(float(s.quantile(0.75)), 3),
                "max": round(float(s.max()), 3),
            }
        )
    return pd.DataFrame(rows)


def categorical_summary(df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
    """Compute unique counts, top category, mode frequency, and share %."""
    rows = []
    for col in cat_cols:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        vc = s.value_counts()
        top_val = vc.index[0]
        top_cnt = int(vc.iloc[0])
        rows.append(
            {
                "column": col,
                "count": int(len(s)),
                "unique": int(s.nunique()),
                "mode": top_val,
                "mode_count": top_cnt,
                "mode_pct": round(top_cnt / len(s) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def grouped_aggregation(
    df: pd.DataFrame, group_col: str, value_col: str, agg_func: str = "mean"
) -> pd.DataFrame:
    if pd.api.types.is_numeric_dtype(df[value_col]):
        res = df.groupby(group_col, dropna=False)[value_col].agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
        return res.sort_values(by=agg_func if agg_func in res.columns else "count", ascending=False)
    res = df.groupby(group_col, dropna=False)[value_col].agg(["count", "nunique"]).reset_index()
    return res.sort_values(by="count", ascending=False)


def analyze_topic_coverage(
    df: pd.DataFrame, topic_col: str, difficulty_col: str | None = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Identify topic counts, share %, and weakly covered topics (bottom quartile)."""
    vc = df[topic_col].dropna().astype(str).value_counts().reset_index()
    vc.columns = [topic_col, "question_count"]
    total = max(int(vc["question_count"].sum()), 1)
    vc["share_pct"] = (vc["question_count"] / total * 100).round(2)

    q25 = vc["question_count"].quantile(0.25) if len(vc) > 0 else 0
    weak_topics = vc[vc["question_count"] <= q25].sort_values("question_count", ascending=True)

    if difficulty_col and difficulty_col in df.columns:
        piv = pd.crosstab(df[topic_col], df[difficulty_col]).reset_index()
        vc = vc.merge(piv, on=topic_col, how="left")

    return vc, weak_topics
