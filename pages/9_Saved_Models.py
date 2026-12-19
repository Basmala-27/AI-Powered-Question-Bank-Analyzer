from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.app_state import ensure_state_and_sidebar
from src.ui import need_data, setup_page
from src.classification import prepare_feature_frame
from src.report_generator import dataframe_to_csv_bytes

df, _ = setup_page('Saved Model Predictions', ':material/memory:', 'Predict difficulty, Bloom level, question type, subject and usage with the bundled trained models.')
folder = Path(__file__).resolve().parent.parent / "models" / "trained"
models = {
    "Difficulty (question text, subject, topic)": ("difficulty_model.joblib", "difficulty_test_metrics.json"),
    "Bloom level": ("bloom_level_model.joblib", "bloom_level_test_metrics.json"),
    "Question type": ("question_type_model.joblib", "question_type_test_metrics.json"),
    "Subject": ("subject_model.joblib", "subject_test_metrics.json"),
    "Usage frequency (generated field)": ("usage_frequency_model.joblib", "usage_frequency_test_metrics.json"),
    "Difficulty with Bloom and type (leakage demo)": ("difficulty_with_labels_model.joblib", "difficulty_with_labels_test_metrics.json"),
    "Merged dataset difficulty (earlier experiment)": ("merged_difficulty_model.joblib", "merged_test_metrics.json"),
}
available = {name: files for name, files in models.items() if (folder / files[0]).exists()}
if not available:
    st.info("No bundled model is available. Train a model on the Machine Learning page.")
    st.stop()

name = st.selectbox("Bundled model", list(available))
model_file, metrics_file = available[name]
try:
    bundle = joblib.load(folder / model_file)
except Exception as exc:
    st.error(f"Could not load this model: {exc}. Retrain it with the installed dependencies.")
    st.stop()

features = bundle["feature_columns"]
text_cols = bundle["text_columns"]
numeric_cols = bundle["numeric_columns"]
categorical_cols = bundle["categorical_columns"]
target = bundle.get("target_col", "prediction")
st.caption(f"Target: {target} | Features: {', '.join(features)}")
if (folder / metrics_file).exists():
    with st.expander("Training and evaluation details"):
        st.json(json.loads((folder / metrics_file).read_text(encoding="utf-8")))
        st.caption("Scores describe the recorded split. Question labels and writing patterns may be synthetic.")


def predict(frame):
    prepared = prepare_feature_frame(frame, features, text_cols, numeric_cols, categorical_cols)
    values = bundle["pipeline"].predict(prepared)
    encoder = bundle.get("label_encoder")
    return encoder.inverse_transform(values.astype(int)) if encoder is not None else values


with st.form("saved_prediction"):
    values = {}
    for col in features:
        if col in text_cols:
            values[col] = st.text_area(col)
        elif col in numeric_cols:
            values[col] = st.number_input(col, value=0.0)
        else:
            values[col] = st.text_input(col)
    submitted = st.form_submit_button("Predict")
if submitted:
    try:
        st.success(f"{target}: {predict(pd.DataFrame([values]))[0]}")
    except (ValueError, TypeError) as exc:
        st.error(str(exc))

if df is not None:
    missing = [c for c in features if c not in df.columns]
    if missing:
        st.info(f"Batch prediction requires these missing columns: {', '.join(missing)}")
    elif st.button("Predict active dataset"):
        try:
            result = df.copy()
            result[f"predicted_{target}"] = predict(result)
            st.dataframe(result.head(100), hide_index=True)
            st.download_button("Download predictions", dataframe_to_csv_bytes(result),
                               "predictions.csv", "text/csv")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
