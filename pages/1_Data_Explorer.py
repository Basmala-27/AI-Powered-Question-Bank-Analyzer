from __future__ import annotations

import streamlit as st

from src.app_state import ensure_state_and_sidebar
from src.data_cleaning import inspect_missing_and_anomalies
from src.eda import categorical_summary, numeric_summary

st.set_page_config(page_title="Data Explorer", layout="wide")
df, roles = ensure_state_and_sidebar()

st.header("Data Explorer")
if df is None:
    st.info("Upload a dataset from the sidebar to explore it.")
    st.stop()

c1, c2 = st.columns(2)
c1.info(f"Dimensions: **{df.shape[0]:,} rows** x **{df.shape[1]} columns**")
c2.info(
    f"Numeric: **{len(roles['numeric'])}** | Categorical: **{len(roles['categorical'])}** | "
    f"Text: **{len(roles['text'])}** | ID: **{len(roles['id'])}**"
)

tab_prev, tab_schema, tab_stats = st.tabs(["First & Last Records", "Column Types & Audit", "Descriptive Statistics"])
with tab_prev:
    n_preview = st.slider("Rows to display", 5, 50, 10)
    st.subheader("First Records")
    st.dataframe(df.head(n_preview), width="stretch")
    st.subheader("Last Records")
    st.dataframe(df.tail(n_preview), width="stretch")

with tab_schema:
    st.dataframe(inspect_missing_and_anomalies(df), width="stretch", hide_index=True)

with tab_stats:
    if roles["numeric"]:
        st.subheader("Numeric Columns")
        st.dataframe(numeric_summary(df, roles["numeric"]), width="stretch", hide_index=True)
    if roles["categorical"]:
        st.subheader("Categorical Columns")
        st.dataframe(categorical_summary(df, roles["categorical"]), width="stretch", hide_index=True)
