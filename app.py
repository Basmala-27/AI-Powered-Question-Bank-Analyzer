from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_state import ensure_state_and_sidebar

st.set_page_config(
    page_title="Smart Question Bank & Data Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

df, roles = ensure_state_and_sidebar()

st.header("Overview Dashboard")
if df is None:
    st.info("Upload a CSV or Excel dataset from the sidebar to begin.")
    st.stop()

st.markdown(
    '<div class="section-note">Structural summary, missing/duplicate counts, and automatically detected column roles for the active dataset.</div>',
    unsafe_allow_html=True,
)

missing_total = int(df.isna().sum().sum())
dup_total = int(df.duplicated().sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{df.shape[1]}")
c3.metric("Missing Cells", f"{missing_total:,}")
c4.metric("Duplicate Rows", f"{dup_total:,}")

st.subheader("Detected Column Roles")
role_rows = [
    {"Role": role_name.title(), "Count": len(cols), "Columns": ", ".join(cols)}
    for role_name, cols in roles.items()
    if cols
]
st.dataframe(pd.DataFrame(role_rows), width="stretch", hide_index=True)

st.subheader("Sample Records")
st.dataframe(df.head(10), width="stretch")
