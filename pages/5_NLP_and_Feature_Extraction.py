from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.app_state import ensure_state_and_sidebar, log_cleaning_action
from src.feature_extraction import extract_linguistic_features, extract_tfidf_keywords, extract_top_ngrams
from src.text_preprocessing import preprocess_series

st.set_page_config(page_title="NLP & Feature Extraction", layout="wide")
df, roles = ensure_state_and_sidebar()

st.header("NLP Text Processing & Feature Extraction")
if df is None:
    st.info("Upload a dataset from the sidebar.")
    st.stop()

text_options = roles["text"] + roles["categorical"]
if not text_options:
    st.info("No text columns are available.")
    st.stop()

text_col = st.selectbox("Select Text Column", text_options)
use_stem = st.checkbox("Apply English oriented lightweight stemming", value=False)

if st.button("Extract Linguistic Features & Normalized Text Column", type="primary"):
    out = extract_linguistic_features(df, text_col=text_col)
    out[f"{text_col}_clean"] = preprocess_series(out[text_col], use_stemming=use_stem)
    st.session_state["df"] = out
    log_cleaning_action(f"Extracted linguistic features and '{text_col}_clean' from '{text_col}'.")
    st.success("NLP preprocessing and linguistic feature extraction completed.")
    st.rerun()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Top Unigrams & Bigrams")
    ngram_df = extract_top_ngrams(df[text_col], ngram_range=(1, 2), top_k=20)
    st.dataframe(ngram_df, width="stretch", hide_index=True)
    if not ngram_df.empty:
        st.plotly_chart(px.bar(ngram_df.head(12), x="frequency", y="ngram", orientation="h", title="Top N-grams"), width="stretch")

with c2:
    st.subheader("Top TF-IDF Weighted Keywords")
    kw_df = extract_tfidf_keywords(df[text_col], top_k=20)
    st.dataframe(kw_df, width="stretch", hide_index=True)
    if not kw_df.empty:
        st.plotly_chart(px.bar(kw_df.head(12), x="mean_tfidf", y="keyword", orientation="h", title="Top TF-IDF Keywords"), width="stretch")
