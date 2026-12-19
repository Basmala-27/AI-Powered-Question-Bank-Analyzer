from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_state import ensure_state_and_sidebar
from src.classification import serialize_model_bundle
from src.data_loader import compute_data_quality_score
from src.eda import numeric_summary
from src.report_generator import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_html_report,
    generate_markdown_report,
    generate_pdf_report,
)

st.set_page_config(page_title="Export & Reports", layout="wide")
df, roles = ensure_state_and_sidebar()

st.header("Export Data, Models & Analysis Reports")
if df is None:
    st.info("Upload a dataset from the sidebar.")
    st.stop()

raw_df = st.session_state.get("raw_df", df)
q_score, _ = compute_data_quality_score(df)
num_stats = numeric_summary(df, roles["numeric"]) if roles["numeric"] else pd.DataFrame()
ml_res = st.session_state.get("ml_result")

c1, c2 = st.columns(2)
c1.download_button(
    "Download Cleaned Dataset (CSV)",
    data=dataframe_to_csv_bytes(df),
    file_name="cleaned_dataset.csv",
    mime="text/csv",
    width="stretch",
)
if len(df) <= 100000:
    c2.download_button(
        "Download Cleaned Dataset (Excel)",
        data=dataframe_to_excel_bytes(df),
        file_name="cleaned_dataset.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )

md_rep = generate_markdown_report(
    dataset_name=st.session_state.get("dataset_name", "Dataset"),
    raw_shape=raw_df.shape,
    clean_shape=df.shape,
    quality_score=q_score,
    cleaning_logs=st.session_state.get("cleaning_logs", []),
    numeric_stats=num_stats,
    ml_metrics=ml_res.metrics_df if ml_res else None,
    best_model_name=ml_res.best_model_name if ml_res else None,
)
html_rep = generate_html_report(
    dataset_name=st.session_state.get("dataset_name", "Dataset"),
    raw_shape=raw_df.shape,
    clean_shape=df.shape,
    quality_score=q_score,
    cleaning_logs=st.session_state.get("cleaning_logs", []),
    numeric_stats=num_stats,
    ml_metrics=ml_res.metrics_df if ml_res else None,
    best_model_name=ml_res.best_model_name if ml_res else None,
)

r1, r2 = st.columns(2)
r1.download_button("Download Report (Markdown)", data=md_rep.encode("utf-8"), file_name="analysis_report.md", mime="text/markdown", width="stretch")
r2.download_button("Download Printable Report (HTML / Print to PDF)", data=html_rep, file_name="analysis_report.html", mime="text/html", width="stretch")
try:
    st.download_button("Download PDF report", data=generate_pdf_report(md_rep),
                       file_name="analysis_report.pdf", mime="application/pdf")
except ImportError:
    st.info("Install the dependencies in requirements.txt to enable PDF export.")

if ml_res is not None:
    m1, m2 = st.columns(2)
    m1.download_button(
        "Download Model Metrics (CSV)",
        data=dataframe_to_csv_bytes(ml_res.metrics_df),
        file_name="model_evaluation_metrics.csv",
        mime="text/csv",
        width="stretch",
    )
    m2.download_button(
        f"Download Best Model ({ml_res.best_model_name}.joblib)",
        data=serialize_model_bundle(ml_res),
        file_name="best_trained_model.joblib",
        mime="application/octet-stream",
        width="stretch",
    )
