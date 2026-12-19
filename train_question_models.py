"""Train and export a model for a chosen dataset and target."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.classification import serialize_model_bundle
from src.data_loader import infer_column_roles, load_local_csv
from src.ensemble import train_and_compare_supervised

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "questions_enriched.csv")
    parser.add_argument("--target", default="difficulty")
    parser.add_argument("--features", nargs="+", help="Explicit feature columns")
    parser.add_argument("--text", nargs="*", help="Columns to treat as text")
    parser.add_argument("--group", default=None, help="Column grouping related records")
    parser.add_argument("--problem", choices=["auto", "classification", "regression"], default="auto")
    parser.add_argument("--max-rows", type=int, default=12000)
    parser.add_argument("--balance-sources", action="store_true", help="Weight sources and select by mean source F1")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "trained")
    args = parser.parse_args()
    df = load_local_csv(args.data)
    if args.target not in df:
        parser.error(f"Target {args.target!r} is missing.")
    roles = infer_column_roles(df)
    excluded = {args.target, "template_id", "source", "label_source", "usage_source", "usage_count", "usage_frequency"}
    if args.target == "difficulty":
        excluded.update({"bloom_level", "question_type"})
    features = args.features or [c for c in df if c not in excluded and c not in roles["id"]]
    if any(c not in df for c in features):
        parser.error("A requested feature is missing.")
    texts = args.text if args.text is not None else [c for c in features if c in roles["text"]]
    if any(c not in features for c in texts):
        parser.error("Text columns must be selected as features.")
    group = args.group or ("template_id" if "template_id" in df else None)
    result = train_and_compare_supervised(
        df, args.target, features, texts, [c for c in features if c in roles["numeric"] and c not in texts],
        [c for c in features if c not in texts and c not in roles["numeric"]],
        max_rows=args.max_rows, problem_type=args.problem, group_col=group, balance_sources=args.balance_sources,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model.joblib").write_bytes(serialize_model_bundle(result))
    result.metrics_df.to_csv(args.output / "validation_metrics.csv", index=False)
    import json
    (args.output / "test_metrics.json").write_text(
        json.dumps({"model": result.best_model_name, "split": result.split_description,
                    "split_sizes": result.split_sizes,
                    "test_metrics": {k: float(v) for k, v in result.test_metrics.items()},
                    "test_by_source": result.test_by_source}, indent=2), encoding="utf-8"
    )
    print(f"Selected {result.best_model_name}. Results saved to {args.output}")


if __name__ == "__main__":
    main()
