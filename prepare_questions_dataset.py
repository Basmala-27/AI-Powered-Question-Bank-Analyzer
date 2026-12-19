"""Clean the raw questions_.csv and write the dataset used by the app and the models.

Usage:
    python prepare_questions_dataset.py --raw data/questions_.csv

Outputs:
    data/questions_enriched.csv   clean dataset (default dataset of the app)
    reports/data_cleaning_log.json  what each step changed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_local_csv
from src.mining_cleaning import add_template_id, clean_dataset

ROOT = Path(__file__).resolve().parent
CATEGORY_COLS = ["subject", "topic", "bloom_level", "question_type", "difficulty", "usage_frequency"]
VALID_BLOOM = {f"L{i}" for i in range(1, 7)}


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict = {"rows_raw": len(raw)}
    # 1. generic cleaning from the project (tokens, whitespace, label spelling, duplicates).
    #    missing_strategy="none": label columns must NOT be filled with the mode,
    #    because that would invent labels and inflate one class.
    df, info = clean_dataset(raw, text_col="question", category_cols=CATEGORY_COLS,
                             required_cols=["question"], missing_strategy="none")
    df = df.dropna(subset=["question"]).reset_index(drop=True)
    log["generic_cleaning"] = {k: v for k, v in info.items() if k in ("duplicates_removed", "renamed")}
    log["rows_after_generic"] = len(df)

    # 2. Bloom level: "6" -> "L6"; L0, L7 and "LL" are not valid levels -> missing.
    df["bloom_level"] = df["bloom_level"].replace({"6": "L6"})
    bad = ~df["bloom_level"].isin(VALID_BLOOM) & df["bloom_level"].notna()
    log["invalid_bloom_set_missing"] = int(bad.sum())
    df.loc[bad, "bloom_level"] = pd.NA

    # 3. subject is a function of topic: fill missing subject from the topic (and vice versa never).
    pairs = df.dropna(subset=["subject", "topic"]).groupby("topic")["subject"].agg(lambda s: s.mode().iloc[0])
    purity = (df.dropna(subset=["subject", "topic"]).groupby("topic")["subject"]
              .agg(lambda s: s.value_counts(normalize=True).iloc[0]))
    pairs = pairs[purity >= 0.9]
    fill = df["subject"].isna() & df["topic"].map(pairs).notna()
    df.loc[fill, "subject"] = df.loc[fill, "topic"].map(pairs)
    log["subject_filled_from_topic"] = int(fill.sum())

    # 4. text statistics are recomputed from the question (the stored values had gaps/errors)
    df["word_count"] = df["question"].str.split().str.len().astype("Int64")
    df["char_count"] = df["question"].str.len().astype("Int64")

    # 5. usage_count: numeric; the 999 placeholder is removed, then median fill (generated field, kept for EDA only)
    df["usage_count"] = pd.to_numeric(df["usage_count"], errors="coerce")
    sentinel = df["usage_count"] >= 900          # 999 is a placeholder code, not a real count
    log["usage_count_999_sentinels"] = int(sentinel.sum())
    df.loc[sentinel, "usage_count"] = np.nan
    log["usage_count_missing"] = int(df["usage_count"].isna().sum())
    df["usage_count"] = df["usage_count"].fillna(df["usage_count"].median()).round().astype("Int64")

    # 6. template id: questions made from the same sentence template differ only by the topic words.
    #    Used to split train/test so that near-identical questions never sit on both sides.
    df = add_template_id(df, "question", ["topic"], column="template_id")
    log["templates"] = int(df["template_id"].nunique())

    # remaining gaps in the target columns are kept as missing; a model is trained only on rows with a label
    log["remaining_missing"] = {c: int(v) for c, v in df.isna().sum().items() if v}
    log["rows_final"] = len(df)
    return df, log


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "questions_.csv")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "questions_enriched.csv")
    a = p.parse_args()
    df, log = prepare(load_local_csv(a.raw))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "data_cleaning_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    print(f"Saved {len(df):,} rows to {a.out}")


if __name__ == "__main__":
    main()
