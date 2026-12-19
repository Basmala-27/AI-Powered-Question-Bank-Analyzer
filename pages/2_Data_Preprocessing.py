from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse

from src.app_state import ensure_state_and_sidebar
from src.classification import build_feature_preprocessor, prepare_feature_frame
from src.report_generator import dataframe_to_csv_bytes

st.set_page_config(page_title="Data Preprocessing", layout="wide")
df, roles = ensure_state_and_sidebar()
st.header("Data Preprocessing")
if df is None:
    st.info("Upload a dataset from the sidebar.")
    st.stop()

st.caption("Configure transformations for the current dataset. Training fits them on training rows only.")
saved = st.session_state.get("preprocessing_config") or {}
columns = list(df.columns)
target_options = [None] + columns
old_target = saved.get("target")
target = st.selectbox("Target column (optional for preview)", target_options,
                      index=target_options.index(old_target) if old_target in target_options else 0)
available = [c for c in columns if c != target and c not in roles["id"]]
default_features = ([c for c in saved["features"] if c in available]
                    if "features" in saved else available)
features = st.multiselect("Features to transform", available, default=default_features)
text_options = [c for c in features if c not in roles["numeric"]]
texts = st.multiselect("Text features (TF-IDF)", text_options,
                      default=[c for c in saved.get("texts", roles["text"]) if c in text_options])
numeric = [c for c in features if c in roles["numeric"] and c not in texts]
categorical = [c for c in features if c not in numeric and c not in texts]
st.write("Numeric", numeric)
st.write("Categorical", categorical)

def select_setting(label, options, key):
    value = saved.get(key, options[0])
    return st.selectbox(label, options, index=options.index(value) if value in options else 0)

numeric_strategy = select_setting("Numeric missing values", ["median", "mean", "most_frequent", "constant"], "numeric_strategy")
scaler = select_setting("Numeric scaling", ["standard", "minmax", "none"], "scaler")
categorical_strategy = select_setting("Categorical missing values", ["most_frequent", "constant"], "categorical_strategy")
encoding = select_setting("Categorical encoding", ["onehot", "ordinal"], "categorical_encoding")
max_text = int(st.number_input("Maximum TF-IDF features per text column", min_value=100,
                               max_value=10000, value=int(saved.get("max_text", 2500)), step=100))
balance_classes = st.checkbox("Balance classes during classification training",
                             value=bool(saved.get("balance_classes", False)))
st.caption("Class balancing uses training sample weights where the estimator supports them.")
config = dict(target=target, features=features, texts=texts, numeric_strategy=numeric_strategy,
              scaler=scaler, categorical_strategy=categorical_strategy, categorical_encoding=encoding,
              max_text=max_text, balance_classes=balance_classes)

if st.button("Save preprocessing settings", type="primary", disabled=not features):
    st.session_state["preprocessing_config"] = config
    st.success("Settings saved for the Machine Learning page.")

st.subheader("Before and after")
if st.button("Preview transformations", disabled=not features):
    try:
        sample = df[features].head(300).copy()
        prepared = prepare_feature_frame(sample, features, texts, numeric, categorical)
        prep = build_feature_preprocessor(numeric, categorical, texts, scaler, max_text, config)
        matrix = prep.fit_transform(prepared)
        try:
            names = list(prep.get_feature_names_out())
        except (AttributeError, ValueError):
            names = [f"feature_{i}" for i in range(matrix.shape[1])]
        width = min(40, matrix.shape[1])
        small = matrix[:10, :width]
        if sparse.issparse(small):
            small = small.toarray()
        after = pd.DataFrame(np.asarray(small), columns=names[:width])
        st.caption(f"Preview fitted on {len(sample)} rows. Output has {matrix.shape[1]} features. Showing up to 40.")
        left, right = st.columns(2)
        left.write("Original")
        left.dataframe(sample.head(10))
        right.write("Transformed")
        right.dataframe(after)
        st.download_button("Download transformed preview", dataframe_to_csv_bytes(after),
                           "preprocessing_preview.csv", "text/csv")
    except (ValueError, TypeError) as exc:
        st.error(f"Preview failed: {exc}")
