from __future__ import annotations

import io
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from scipy.sparse import csr_matrix


class SafeTfidf(TransformerMixin, BaseEstimator):
    """Keep a text column usable when a training split contains no tokens."""

    def __init__(self, max_features=2500):
        self.max_features = max_features

    def fit(self, X, y=None):
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features, ngram_range=(1, 2),
            sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
        )
        try:
            self.vectorizer_.fit(X)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            self.vectorizer_ = None
        return self

    def transform(self, X):
        if self.vectorizer_ is None:
            return csr_matrix((len(X), 1), dtype=float)
        return self.vectorizer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        if self.vectorizer_ is None:
            return np.array(["empty_text"], dtype=object)
        return self.vectorizer_.get_feature_names_out()


@dataclass
class SupervisedResult:
    problem_type: str
    metrics_df: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline
    label_encoder: LabelEncoder | None
    feature_columns: List[str]
    text_columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    confusion_mat: np.ndarray | None
    class_names: List[str] | None
    y_test_sample: np.ndarray
    y_pred_sample: np.ndarray
    target_col: str = ""
    test_metrics: Dict[str, float] = field(default_factory=dict)
    split_description: str = ""
    training_warnings: List[str] = field(default_factory=list)
    split_sizes: Dict[str, int] = field(default_factory=dict)
    test_by_source: Dict[str, dict] = field(default_factory=dict)


def build_feature_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    text_cols: List[str],
    scaler_name: str = "standard",
    max_tfidf_features: int = 2500,
    settings: dict | None = None,
) -> ColumnTransformer:
    settings = settings or {}
    transformers = []

    if numeric_cols:
        if scaler_name == "minmax":
            scaler = MinMaxScaler()
        elif scaler_name == "standard":
            scaler = StandardScaler(with_mean=False)
        else:
            scaler = "passthrough"
        strategy = settings.get("numeric_strategy", "median")
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy=strategy, fill_value=0, keep_empty_features=True)), ("scaler", scaler)])
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        encoder = (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                   if settings.get("categorical_encoding") == "ordinal" else
                   OneHotEncoder(handle_unknown="ignore", max_categories=40))
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy=settings.get("categorical_strategy", "most_frequent"),
                                      fill_value="Missing", keep_empty_features=True)),
            ("encoder", encoder),
        ])
        transformers.append(("cat", cat_pipe, categorical_cols))

    for idx, tcol in enumerate(text_cols):
        transformers.append(
            (
                f"txt_{idx}",
                SafeTfidf(max_features=max_tfidf_features),
                tcol,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_feature_frame(
    df: pd.DataFrame,
    feature_cols: List[str],
    text_cols: List[str],
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> pd.DataFrame:
    out = df[feature_cols].copy()
    for tc in text_cols:
        out[tc] = out[tc].fillna("").astype(str)
    for nc in numeric_cols:
        out[nc] = pd.to_numeric(out[nc], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for cc in categorical_cols:
        values = out[cc].astype("string").astype(object)
        out[cc] = values.where(pd.notna(values), np.nan)
    return out


def infer_problem_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y) and y.nunique(dropna=True) > 15:
        return "regression"
    return "classification"


def get_individual_classification_specs(
    scaler_name: str, has_numeric: bool, random_state: int = 42
) -> List[Tuple[str, str, Any, bool]]:
    specs: List[Tuple[str, str, Any, bool]] = [
        ("Logistic Regression", "Individual", LogisticRegression(max_iter=600, random_state=random_state), False),
        ("Linear SVM", "Individual", LinearSVC(C=0.5, dual="auto", max_iter=10000, random_state=random_state), False),
        ("Decision Tree", "Individual", DecisionTreeClassifier(max_depth=18, min_samples_leaf=3, random_state=random_state), False),
        ("KNN", "Individual", KNeighborsClassifier(n_neighbors=7), False),
    ]
    if not has_numeric:
        specs.insert(1, ("Naive Bayes", "Individual", MultinomialNB(), False))
    return specs


def get_individual_regression_specs(random_state: int = 42) -> List[Tuple[str, str, Any, bool]]:
    return [
        ("Ridge Regression", "Individual", Ridge(random_state=random_state), False),
        ("Decision Tree Regressor", "Individual", DecisionTreeRegressor(max_depth=16, min_samples_leaf=3, random_state=random_state), False),
        ("KNN Regressor", "Individual", KNeighborsRegressor(n_neighbors=7), False),
    ]


def evaluate_model_specs(
    specs: List[Tuple[str, str, Any, bool]],
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    problem_type: str,
    class_names: List[str] | None,
    svd_dim: int,
    random_state: int = 42,
    sample_weight: np.ndarray | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Pipeline], Dict[str, np.ndarray]]:
    rows: List[Dict[str, Any]] = []
    fitted: Dict[str, Pipeline] = {}
    preds: Dict[str, np.ndarray] = {}

    for name, family, estimator, needs_dense in specs:
        t0 = time.perf_counter()
        steps = [("prep", clone(preprocessor))]
        if needs_dense:
            steps.append(("svd", TruncatedSVD(n_components=svd_dim, random_state=random_state)))
        steps.append(("model", estimator))
        pipe = Pipeline(steps)
        if hasattr(estimator, "n_neighbors"):
            estimator.set_params(n_neighbors=min(estimator.n_neighbors, len(X_train)))
        try:
            fit_args = {}
            supports_weight = ("sample_weight" in inspect.signature(estimator.fit).parameters
                               or isinstance(estimator, (VotingClassifier, VotingRegressor)))
            if sample_weight is not None and supports_weight:
                fit_args["model__sample_weight"] = sample_weight
            pipe.fit(X_train, y_train, **fit_args)
            y_pred = pipe.predict(X_test)
        except (ValueError, TypeError, ArithmeticError) as exc:
            rows.append({"Model": name, "Family": family, "Error": str(exc)})
            continue
        elapsed = time.perf_counter() - t0

        if problem_type == "classification":
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
            auc_val = np.nan
            if hasattr(pipe, "predict_proba") and class_names is not None:
                try:
                    probs = pipe.predict_proba(X_test)
                    if len(class_names) == 2:
                        auc_val = roc_auc_score(y_test, probs[:, 1])
                    else:
                        auc_val = roc_auc_score(y_test, probs, multi_class="ovr", average="weighted")
                except Exception:
                    auc_val = np.nan
            rows.append(
                {
                    "Model": name,
                    "Family": family,
                    "Accuracy": round(float(acc), 4),
                    "Precision": round(float(prec), 4),
                    "Recall": round(float(rec), 4),
                    "F1_Score": round(float(f1), 4),
                    "ROC_AUC": round(float(auc_val), 4) if not np.isnan(auc_val) else np.nan,
                    "Train_Time_s": round(elapsed, 2),
                    "Weighted_Training": bool(fit_args),
                }
            )
        else:
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = float(np.sqrt(mse))
            r2 = r2_score(y_test, y_pred)
            rows.append(
                {
                    "Model": name,
                    "Family": family,
                    "MAE": round(float(mae), 4),
                    "MSE": round(float(mse), 4),
                    "RMSE": round(rmse, 4),
                    "R2_Score": round(float(r2), 4),
                    "Train_Time_s": round(elapsed, 2),
                    "Weighted_Training": bool(fit_args),
                }
            )
        fitted[name] = pipe
        preds[name] = y_pred

    return rows, fitted, preds


def compute_cross_validation(pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, cv: int = 3, scoring: str = "f1_weighted") -> Dict[str, float]:
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return {"mean_score": round(float(scores.mean()), 4), "std_score": round(float(scores.std()), 4)}


def serialize_model_bundle(result: SupervisedResult) -> bytes:
    buf = io.BytesIO()
    bundle = {
        "best_model_name": result.best_model_name,
        "problem_type": result.problem_type,
        "pipeline": result.best_pipeline,
        "label_encoder": result.label_encoder,
        "feature_columns": result.feature_columns,
        "text_columns": result.text_columns,
        "numeric_columns": result.numeric_columns,
        "categorical_columns": result.categorical_columns,
        "target_col": result.target_col,
        "test_metrics": result.test_metrics,
        "split_description": result.split_description,
        "split_sizes": result.split_sizes,
        "test_by_source": result.test_by_source,
    }
    joblib.dump(bundle, buf)
    buf.seek(0)
    return buf.getvalue()
