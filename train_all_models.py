"""Train and compare the models for the Smart Question Bank on data/questions_enriched.csv.

Run one experiment:   python train_all_models.py --only difficulty
Run all experiments:  python train_all_models.py

Every experiment trains 8 models (Logistic Regression, Linear SVM, Naive Bayes, KNN, Decision Tree,
Random Forest, Gradient Boosting, Voting Ensemble), picks the best one on a validation split and reports
it once on a held-out test split. Splits are grouped by sentence template so near-identical questions
never appear in both train and test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.classification import serialize_model_bundle
from src.data_loader import infer_column_roles, load_local_csv
from src.ensemble import train_and_compare_supervised

ROOT = Path(__file__).resolve().parent

# name -> (target, features, text columns, note)
EXPERIMENTS = {
    "difficulty": ("difficulty", ["question", "subject", "topic"], ["question"],
                   "Main model. Uses only the question text, subject and topic."),
    "bloom_level": ("bloom_level", ["question", "subject", "topic"], ["question"],
                    "Cognitive level (L1-L6) from the question text."),
    "question_type": ("question_type", ["question", "subject", "topic"], ["question"],
                      "Question type (Recall, Analytical, ...) from the question text."),
    "subject": ("subject", ["question"], ["question"],
                "Subject from the question text only (topic is excluded because it determines the subject)."),
    "usage_frequency": ("usage_frequency", ["question", "subject", "topic"], ["question"],
                        "Usage level. usage_count is excluded (the label is built from it). Generated field."),
    "difficulty_with_labels": ("difficulty", ["question", "subject", "topic", "bloom_level", "question_type"], ["question"],
                               "LEAKAGE DEMO: bloom_level and question_type are added; difficulty is a rule over them."),
}


def run(name: str, df: pd.DataFrame, max_rows: int, out: Path) -> dict:
    target, features, text, note = EXPERIMENTS[name]
    roles = infer_column_roles(df)
    numeric = [c for c in features if c in roles["numeric"] and c not in text]
    categorical = [c for c in features if c not in text and c not in numeric]
    # question_id is an identifier and template_id only groups the split: neither is a feature
    result = train_and_compare_supervised(df, target, features, text, numeric, categorical,
                                          max_rows=max_rows, group_col="template_id", max_tfidf_features=3000)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_model.joblib").write_bytes(serialize_model_bundle(result))
    result.metrics_df.to_csv(out / f"{name}_validation_metrics.csv", index=False)
    summary = {
        "experiment": name, "target": target, "features": features, "note": note,
        "model": result.best_model_name, "split": result.split_description,
        "split_sizes": result.split_sizes, "max_rows": max_rows,
        "test_metrics": {k: float(v) for k, v in result.test_metrics.items()},
        "classes": result.class_names,
        "confusion_matrix": result.confusion_mat.tolist() if result.confusion_mat is not None else None,
        "warnings": result.training_warnings,
    }
    (out / f"{name}_test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{name}] best={result.best_model_name}  test={summary['test_metrics']}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "questions_enriched.csv")
    p.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), help="Experiments to run (default: all)")
    p.add_argument("--max-rows", type=int, default=15000, help="Rows sampled per experiment (speed/memory limit)")
    p.add_argument("--output", type=Path, default=ROOT / "models" / "trained")
    a = p.parse_args()
    df = load_local_csv(a.data)
    for name in a.only or EXPERIMENTS:
        run(name, df, a.max_rows, a.output)


if __name__ == "__main__":
    main()
