from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.app_state import ensure_state_and_sidebar
from src.classification import prepare_feature_frame
from src.clustering import run_clustering_comparison
from src.ensemble import train_and_compare_supervised
from src.feature_extraction import build_balanced_exam, find_similar_questions
from src.report_generator import dataframe_to_csv_bytes
from src.visualization import plot_clusters, plot_confusion_matrix, plot_model_comparison

st.set_page_config(page_title="Machine Learning", layout="wide")
df, roles = ensure_state_and_sidebar()
st.header("Machine Learning, Clustering & Similarity")
if df is None:
    st.info("Upload a dataset from the sidebar.")
    st.stop()

sup, cluster, similarity = st.tabs(["Supervised models", "Clustering", "Similarity & exam builder"])
with sup:
    saved_prep = st.session_state.get("preprocessing_config")
    use_prep = st.checkbox("Use saved preprocessing settings", value=bool(saved_prep),
                           disabled=not bool(saved_prep))
    prep_config = saved_prep if use_prep else {}
    if not saved_prep:
        st.caption("Configure imputation, encoding and class balancing on the Data Preprocessing page.")
    targets = [c for c in df.columns if c not in roles["id"]]
    if not targets:
        st.info("No target columns are available.")
    else:
        preferred_target = prep_config.get("target") or "difficulty"
        target = st.selectbox("Target", targets, index=targets.index(preferred_target) if preferred_target in targets else 0)
        group_options = [None] + [c for c in df.columns if c != target]
        group = st.selectbox("Group column for splitting (optional)", group_options,
                             index=group_options.index("template_id") if "template_id" in group_options else 0)
        available = [c for c in df.columns if c != target and c != group and c not in roles["id"]]
        excluded = {"template_id", "source", "label_source", "usage_source", "usage_count", "usage_frequency"}
        if target == "difficulty":
            excluded.update({"bloom_level", "question_type"})
        if target in {"bloom_level", "question_type"}:
            excluded.update({"bloom_level", "question_type", "difficulty"})
        defaults = [c for c in available if c not in excluded]
        if "features" in prep_config:
            defaults = [c for c in prep_config["features"] if c in available]
        features = st.multiselect("Features", available, default=defaults)
        text_candidates = [c for c in features if c not in roles["numeric"]]
        texts = st.multiselect("Treat these features as text", text_candidates,
                               default=[c for c in prep_config.get("texts", roles["text"]) if c in text_candidates])
        kind = st.selectbox("Problem type", ["auto", "classification", "regression"])
        balance = st.checkbox("Balance training and validation across sources",
                              value="source" in df, disabled="source" not in df)
        st.caption("Use a group column for related records. Text questions are also grouped automatically.")
        scalers = ["standard", "minmax", "none"]
        saved_scaler = prep_config.get("scaler", "standard")
        scaler = st.selectbox("Numeric scaling", scalers,
                              index=scalers.index(saved_scaler) if saved_scaler in scalers else 0)
        balance_classes = st.checkbox("Balance classes during classification training",
                                      value=bool(prep_config.get("balance_classes", False)))
        cap = int(st.number_input("Maximum rows", min_value=12, max_value=50000,
                                  value=min(12000, max(12, len(df))), step=1000))
        if st.button("Train and compare models", type="primary", disabled=len(df) < 12):
            try:
                with st.spinner("Training models..."):
                    res = train_and_compare_supervised(
                        df, target, features, texts,
                        [c for c in features if c in roles["numeric"] and c not in texts],
                        [c for c in features if c not in texts and c not in roles["numeric"]],
                        scaler_name=scaler, max_rows=cap, problem_type=kind, group_col=group,
                        balance_sources=balance, preprocessing=prep_config,
                        balance_classes=balance_classes, max_tfidf_features=prep_config.get("max_text", 2500),
                    )
                st.session_state["ml_result"] = res
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
        res = st.session_state.get("ml_result")
        if res is not None:
            st.success(f"Best validation model for {res.target_col}: {res.best_model_name}")
            st.caption(f"Split: {res.split_description}. Models are compared on validation data.")
            st.dataframe(res.metrics_df, hide_index=True)
            metric = ("Source_Macro_RMSE" if "Source_Macro_RMSE" in res.metrics_df else
                      "Source_Macro_F1" if "Source_Macro_F1" in res.metrics_df else
                      "F1_Score" if res.problem_type == "classification" else "R2_Score")
            st.plotly_chart(plot_model_comparison(res.metrics_df, metric), use_container_width=True)
            st.subheader("Held out test results for selected model")
            st.json({k: round(float(v), 4) for k, v in res.test_metrics.items()})
            if res.test_by_source:
                st.subheader("Test results by source")
                st.json(res.test_by_source)
            if res.training_warnings:
                with st.expander("Models that could not be trained"):
                    for warning in res.training_warnings:
                        st.write(warning)
            if res.confusion_mat is not None and res.class_names and len(res.class_names) <= 20:
                st.plotly_chart(plot_confusion_matrix(res.confusion_mat, res.class_names, res.best_model_name),
                                use_container_width=True)
            st.subheader("Prediction")
            with st.form("predict"):
                inputs = {}
                for col in res.feature_columns:
                    if col in res.text_columns:
                        inputs[col] = st.text_area(col)
                    elif col in res.numeric_columns:
                        median = pd.to_numeric(df[col], errors="coerce").median()
                        inputs[col] = st.number_input(col, value=float(median) if pd.notna(median) and np.isfinite(median) else 0.0)
                    else:
                        opts = df[col].dropna().astype(str).value_counts().head(40).index.tolist()
                        inputs[col] = st.selectbox(col, opts or ["Missing"])
                predict = st.form_submit_button("Predict")
            if predict:
                prepared = prepare_feature_frame(pd.DataFrame([inputs]), res.feature_columns,
                                                 res.text_columns, res.numeric_columns, res.categorical_columns)
                value = res.best_pipeline.predict(prepared)[0]
                if res.label_encoder is not None:
                    value = res.label_encoder.inverse_transform([int(value)])[0]
                st.success(f"{res.target_col}: {value}")

with cluster:
    options = [c for c in df.columns if c not in roles["id"]]
    defaults = (roles["text"][:1] + roles["numeric"][:3] + roles["categorical"][:2])[:4]
    feats = st.multiselect("Clustering features", options, default=defaults)
    k = st.slider("Clusters", 2, 12, 5)
    if st.button("Compare clustering"):
        try:
            if not feats or len(df) <= k:
                raise ValueError("Choose features and more rows than clusters.")
            with st.spinner("Clustering..."):
                st.session_state["cluster_result"] = run_clustering_comparison(
                    df, feats, [c for c in feats if c in roles["text"]],
                    [c for c in feats if c in roles["numeric"]],
                    [c for c in feats if c in roles["categorical"]], n_clusters=k)
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    if st.session_state.get("cluster_result") is not None:
        metrics, projection = st.session_state["cluster_result"]
        st.dataframe(metrics, hide_index=True)
        st.plotly_chart(plot_clusters(projection), use_container_width=True)

with similarity:
    if not roles["text"]:
        st.info("Similarity detection requires a text column.")
    else:
        text = st.selectbox("Text column", roles["text"])
        threshold = st.slider("Similarity threshold", 0.5, 0.98, 0.78, step=0.02)
        if st.button("Find similar records"):
            try:
                pairs = find_similar_questions(df, text, threshold=threshold)
                st.dataframe(pairs, hide_index=True)
            except ValueError as exc:
                st.warning(str(exc))
    st.subheader("Balanced exam builder")
    cats = roles["categorical"]
    difficulty = st.selectbox("Difficulty column", [None] + cats,
                              index=cats.index("difficulty") + 1 if "difficulty" in cats else 0)
    topic = st.selectbox("Topic column", [None] + cats, index=cats.index("topic") + 1 if "topic" in cats else 0)
    subject = st.selectbox("Subject column", [None] + cats,
                           index=cats.index("subject") + 1 if "subject" in cats else 0)
    count = int(st.number_input("Number of questions", min_value=1, max_value=100, value=20))
    subjects = st.multiselect("Subjects (blank means all)", sorted(df[subject].dropna().astype(str).unique()) if subject else [])
    if st.button("Generate exam"):
        exam = build_balanced_exam(df, count, difficulty, topic, subject, subjects or None)
        st.dataframe(exam, hide_index=True)
        st.download_button("Download exam", dataframe_to_csv_bytes(exam), "exam.csv", "text/csv")
