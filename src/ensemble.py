from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
    VotingClassifier, VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.classification import (
    SupervisedResult, build_feature_preprocessor, evaluate_model_specs,
    get_individual_classification_specs, get_individual_regression_specs,
    infer_problem_type, prepare_feature_frame,
)


def get_ensemble_classification_specs(n_classes: int, random_state: int = 42):
    specs = [
        ("Random Forest", "Ensemble (Bagging)",
         RandomForestClassifier(n_estimators=80, max_depth=24, min_samples_leaf=2,
                                n_jobs=-1, random_state=random_state), False),
        ("Voting Ensemble", "Ensemble (Voting)",
         VotingClassifier(estimators=[
             ("lr", LogisticRegression(max_iter=600, random_state=random_state)),
             ("rf", RandomForestClassifier(n_estimators=60, max_depth=22,
                                            n_jobs=-1, random_state=random_state)),
         ], voting="soft"), False),
    ]
    if n_classes <= 15:
        specs.append(("Gradient Boosting", "Ensemble (Boosting)",
                      GradientBoostingClassifier(n_estimators=60, max_depth=4,
                                                 random_state=random_state), True))
    return specs


def get_ensemble_regression_specs(random_state: int = 42):
    return [
        ("Random Forest Regressor", "Ensemble (Bagging)",
         RandomForestRegressor(n_estimators=80, max_depth=18, min_samples_leaf=3,
                               n_jobs=-1, random_state=random_state), False),
        ("Gradient Boosting Regressor", "Ensemble (Boosting)",
         GradientBoostingRegressor(n_estimators=80, max_depth=4, random_state=random_state), True),
        ("Voting Regressor", "Ensemble (Voting)",
         VotingRegressor([("ridge", Ridge()),
                          ("rf", RandomForestRegressor(n_estimators=60, max_depth=16,
                                                       n_jobs=-1, random_state=random_state))]), False),
    ]


def _split_indices(y, groups, test_size, classification, seed):
    """Reserve a test set, then split the remaining rows for model selection."""
    indices = np.arange(len(y))
    if len(indices) < 12:
        raise ValueError("At least 12 usable rows are needed for training, validation and testing.")
    if groups is not None:
        for attempt in range(30):
            split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + attempt)
            trainval, test = next(split.split(indices, y, groups))
            inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + attempt)
            try:
                a, b = next(inner.split(trainval, y[trainval], groups[trainval]))
            except ValueError:
                continue
            train, val = trainval[a], trainval[b]
            if len(train) >= 2 and (not classification or set(y[train]) == set(y)):
                return train, val, test, "Grouped by template or text"
        raise ValueError("Too few independent groups per class. Select another target or grouping.")
    try:
        trainval, test = train_test_split(indices, test_size=test_size, random_state=seed,
                                         stratify=y if classification else None)
        train, val = train_test_split(trainval, test_size=0.25, random_state=seed,
                                      stratify=y[trainval] if classification else None)
    except ValueError as exc:
        raise ValueError("There are too few examples per class for a stratified split.") from exc
    return train, val, test, "Random split"


def train_and_compare_supervised(
    df: pd.DataFrame, target_col: str, feature_cols: list[str], text_cols: list[str],
    numeric_cols: list[str], categorical_cols: list[str], test_size: float = 0.2,
    scaler_name: str = "standard", max_tfidf_features: int = 2500,
    max_rows: int | None = 15000, random_state: int = 42,
    problem_type: str = "auto", group_col: str | None = None,
    balance_sources: bool = False,
    preprocessing: dict | None = None, balance_classes: bool = False,
) -> SupervisedResult:
    """Compare models on validation data and evaluate the winner on held out data."""
    if target_col in feature_cols or not feature_cols:
        raise ValueError("Select at least one feature and exclude the target.")
    if group_col and group_col in feature_cols:
        raise ValueError("Exclude the grouping column from model features.")
    work = df.dropna(subset=[target_col]).copy()
    kind = infer_problem_type(work[target_col]) if problem_type == "auto" else problem_type
    if kind == "regression":
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
        work = work.dropna(subset=[target_col])
    if max_rows is not None and len(work) > max_rows:
        work = work.sample(n=max_rows, random_state=random_state)
    work = work.reset_index(drop=True)
    txt = [c for c in feature_cols if c in text_cols]
    num = [c for c in feature_cols if c in numeric_cols and c not in txt]
    cat = [c for c in feature_cols if c in categorical_cols and c not in txt]
    if len(txt) + len(num) + len(cat) != len(feature_cols):
        raise ValueError("Every feature must have a text, numeric or categorical role.")
    X = prepare_feature_frame(work, feature_cols, txt, num, cat)
    prep = build_feature_preprocessor(num, cat, txt, scaler_name, max_tfidf_features, preprocessing)
    le = None
    names = None
    if kind == "classification":
        le = LabelEncoder()
        y = le.fit_transform(work[target_col].astype(str))
        names = list(le.classes_)
        if len(names) < 2:
            raise ValueError("Classification requires at least two target classes.")
        if pd.Series(y).value_counts().min() < 3:
            raise ValueError("Each class needs at least three examples for evaluation.")
        specs = get_individual_classification_specs(scaler_name, bool(num), random_state)
        if preprocessing and preprocessing.get("categorical_encoding") == "ordinal":
            specs = [spec for spec in specs if spec[0] != "Naive Bayes"]
        specs += get_ensemble_classification_specs(len(names), random_state)
    elif kind == "regression":
        y = work[target_col].to_numpy(dtype=float)
        specs = get_individual_regression_specs(random_state) + get_ensemble_regression_specs(random_state)
    else:
        raise ValueError("Choose classification or regression.")
    groups = None
    if group_col and group_col in work:
        groups = work[group_col].astype("string").fillna("").to_numpy(dtype=str)
    elif txt and txt[0].lower() in {"question", "question_text"} and "topic" in work:
        from src.mining_cleaning import add_template_id
        groups = add_template_id(work, txt[0], ["topic"], column="__split_group__")["__split_group__"].to_numpy()
    elif txt:
        groups = work[txt[0]].fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip().to_numpy()
    train, val, test, split_name = _split_indices(y, groups, test_size, kind == "classification", random_state)
    svd_dim = min(40, max(2, len(num) + len(cat) + (25 if txt else 0)))
    weights = None
    source_balanced = balance_sources and "source" in work and work["source"].nunique() > 1
    if source_balanced:
        source_train = work.iloc[train]["source"].astype(str)
        counts = source_train.value_counts()
        weights = source_train.map(lambda s: min(4.0, np.sqrt(counts.max() / counts[s]))).to_numpy(dtype=float)
        weights = weights / weights.mean()
    if balance_classes and kind == "classification":
        class_weights = compute_sample_weight("balanced", y[train])
        weights = class_weights if weights is None else weights * class_weights
        weights = weights / weights.mean()
    rows, fitted, predictions = evaluate_model_specs(
        specs, prep, X.iloc[train], X.iloc[val], y[train], y[val], kind, names, svd_dim, random_state, weights
    )
    metrics = pd.DataFrame(rows)
    warnings = [f"{r['Model']}: {r['Error']}" for r in rows if "Error" in r]
    metrics = metrics[metrics["Model"].isin(fitted)]
    if metrics.empty:
        raise ValueError("No model could be trained with these features. Check the data and feature types.")
    metric = "F1_Score" if kind == "classification" else "R2_Score"
    ascending = False
    if source_balanced and kind == "classification":
        val_sources = work.iloc[val]["source"].astype(str).to_numpy()
        source_scores = {}
        for model_name, prediction in predictions.items():
            scores = []
            for source in np.unique(val_sources):
                mask = val_sources == source
                scores.append(f1_score(y[val][mask], prediction[mask], average="weighted", zero_division=0))
            source_scores[model_name] = float(np.mean(scores))
        metrics["Source_Macro_F1"] = metrics["Model"].map(source_scores)
        metric = "Source_Macro_F1"
    elif source_balanced and kind == "regression":
        val_sources = work.iloc[val]["source"].astype(str).to_numpy()
        source_scores = {}
        for model_name, prediction in predictions.items():
            scores = []
            for source in np.unique(val_sources):
                mask = val_sources == source
                scores.append(np.sqrt(mean_squared_error(y[val][mask], prediction[mask])))
            source_scores[model_name] = float(np.mean(scores))
        metrics["Source_Macro_RMSE"] = metrics["Model"].map(source_scores)
        metric, ascending = "Source_Macro_RMSE", True
    metrics = metrics.sort_values(metric, ascending=ascending).reset_index(drop=True)
    best = str(metrics.loc[0, "Model"])
    pred = fitted[best].predict(X.iloc[test])
    if kind == "classification":
        test_metrics = {
            "Accuracy": accuracy_score(y[test], pred),
            "Precision": precision_score(y[test], pred, average="weighted", zero_division=0),
            "Recall": recall_score(y[test], pred, average="weighted", zero_division=0),
            "F1_Score": f1_score(y[test], pred, average="weighted", zero_division=0),
        }
        cm = confusion_matrix(y[test], pred, labels=np.arange(len(names)))
    else:
        mse = mean_squared_error(y[test], pred)
        test_metrics = {"MAE": mean_absolute_error(y[test], pred), "MSE": mse,
                        "RMSE": float(np.sqrt(mse)), "R2_Score": r2_score(y[test], pred)}
        cm = None
    by_source = {}
    if "source" in work and work["source"].nunique() <= 20:
        sources = work.iloc[test]["source"].astype(str).to_numpy()
        for source in np.unique(sources):
            mask = sources == source
            actual, predicted = y[test][mask], pred[mask]
            if kind == "classification":
                by_source[str(source)] = {"rows": int(mask.sum()),
                    "accuracy": float(accuracy_score(actual, predicted)),
                    "weighted_f1": float(f1_score(actual, predicted, average="weighted", zero_division=0))}
            else:
                by_source[str(source)] = {"rows": int(mask.sum()),
                    "mae": float(mean_absolute_error(actual, predicted))}
    return SupervisedResult(
        problem_type=kind, metrics_df=metrics, best_model_name=best, best_pipeline=fitted[best],
        label_encoder=le, feature_columns=feature_cols, text_columns=txt, numeric_columns=num,
        categorical_columns=cat, confusion_mat=cm, class_names=names,
        y_test_sample=y[test], y_pred_sample=pred, target_col=target_col,
        test_metrics=test_metrics, split_description=split_name,
        training_warnings=warnings,
        split_sizes={"train": len(train), "validation": len(val), "test": len(test)},
        test_by_source=by_source,
    )
