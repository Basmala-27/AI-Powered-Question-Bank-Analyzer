from __future__ import annotations

from pathlib import Path
import hashlib
import pandas as pd
import streamlit as st

from src.data_loader import infer_column_roles, load_local_csv, load_uploaded_file

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENRICHED = BASE_DIR / "data" / "questions_enriched.csv"
DEFAULT_COMBINED = BASE_DIR / "data" / "combined_dataset.csv"


def apply_page_style() -> None:
    st.markdown(
        """
<style>
  .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1400px; }
  h1, h2, h3 { letter-spacing: -0.01em; }
  div[data-testid="stMetric"] {
    background: var(--secondary-background-color, rgba(148,163,184,.12));
    border: 1px solid rgba(148,163,184,.28);
    border-left: 4px solid #2563eb;
    padding: 14px 16px; border-radius: 10px;
  }
  div[data-testid="stMetricLabel"] { opacity: .82; font-weight: 600; }
  div[data-testid="stMetricValue"] { font-weight: 700; }
  .section-note { opacity: .78; font-size: .94rem; margin-bottom: .85rem; }
  .hero {
    background: linear-gradient(135deg, #1d4ed8 0%, #7c3aed 100%);
    color: #fff; padding: 22px 26px; border-radius: 14px; margin-bottom: 1.1rem;
  }
  .hero h1 { color: #fff; margin: 0 0 .25rem 0; font-size: 1.9rem; }
  .hero p { margin: 0; opacity: .92; font-size: 1rem; }
  .pill {
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
    font-weight: 600; background: rgba(37,99,235,.12); color: #2563eb; margin-right: 6px;
  }
  .page-sub { opacity: .78; margin-top: -0.4rem; margin-bottom: 1rem; }
  button[kind="primary"] { font-weight: 600; }
</style>
""",
        unsafe_allow_html=True,
    )


def init_dataset_state(df: pd.DataFrame, name: str) -> None:
    st.session_state["raw_df"] = df.copy()
    st.session_state["df"] = df.copy()
    st.session_state["dataset_name"] = name
    st.session_state["cleaning_logs"] = []
    st.session_state["ml_result"] = None
    st.session_state["cluster_result"] = None
    st.session_state["model_target"] = None
    st.session_state["preprocessing_config"] = None


def load_default_dataset() -> None:
    if DEFAULT_ENRICHED.exists():
        init_dataset_state(load_local_csv(DEFAULT_ENRICHED), DEFAULT_ENRICHED.name)
    elif DEFAULT_COMBINED.exists():
        init_dataset_state(load_local_csv(DEFAULT_COMBINED), DEFAULT_COMBINED.name)


def ensure_state_and_sidebar() -> tuple[pd.DataFrame | None, dict]:
    apply_page_style()
    if "df" not in st.session_state:
        load_default_dataset()

    st.sidebar.markdown("### :material/quiz: Question Bank Studio")
    st.sidebar.caption("Classify · Cluster · De-duplicate · Build balanced exams")

    uploaded = st.sidebar.file_uploader(
        "Upload CSV, TSV or Excel", type=["csv", "tsv", "txt", "xlsx", "xls"],
        key=f"dataset_upload_{st.session_state.get('upload_version', 0)}",
    )
    if uploaded is not None:
        sig = (uploaded.name, hashlib.sha256(uploaded.getvalue()).hexdigest())
        if st.session_state.get("upload_sig") != sig:
            try:
                loaded = load_uploaded_file(uploaded)
                init_dataset_state(loaded, uploaded.name)
                st.session_state["upload_sig"] = sig
                st.sidebar.success(f"Loaded {uploaded.name}")
            except Exception as exc:
                st.sidebar.error(f"Load failed: {exc}")

    col_a, col_b = st.sidebar.columns(2)
    if col_a.button("Load Question Bank", width="stretch"):
        load_default_dataset()
        st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1
        st.session_state["upload_sig"] = None
        st.rerun()
    if col_b.button("Reset to Raw", width="stretch"):
        if "raw_df" in st.session_state:
            st.session_state["df"] = st.session_state["raw_df"].copy()
            st.session_state["cleaning_logs"] = []
            st.session_state["ml_result"] = None
            st.session_state["cluster_result"] = None
            st.session_state["model_target"] = None
            st.session_state["preprocessing_config"] = None
            st.rerun()
    if DEFAULT_COMBINED.exists() and st.sidebar.button("Load merged mining dataset"):
        try:
            init_dataset_state(load_local_csv(DEFAULT_COMBINED), DEFAULT_COMBINED.name)
            st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1
            st.session_state["upload_sig"] = None
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Load failed: {exc}")

    if "df" not in st.session_state:
        return None, {}

    df = st.session_state["df"]
    roles = infer_column_roles(df)
    st.sidebar.divider()
    st.sidebar.markdown(f"**Active:** `{st.session_state.get('dataset_name', 'Dataset')}`")
    st.sidebar.caption(
        f"Rows: {len(df):,} | Cols: {df.shape[1]}\n\n"
        f"Numeric: {len(roles['numeric'])} | Categorical: {len(roles['categorical'])} | Text: {len(roles['text'])}"
    )
    return df, roles


def log_cleaning_action(msg: str) -> None:
    st.session_state.setdefault("cleaning_logs", []).append(msg)
    st.session_state["ml_result"] = None
    st.session_state["cluster_result"] = None
    st.session_state["model_target"] = None
