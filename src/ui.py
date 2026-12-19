"""Shared UI helpers: consistent page setup, styling and small widgets."""
from __future__ import annotations

import streamlit as st

from src.app_state import ensure_state_and_sidebar

def setup_page(title: str, icon: str = ":material/analytics:", subtitle: str | None = None):
    """Configure the page, load shared state/sidebar, draw the page header.

    Returns the same ``(df, roles)`` tuple as ``ensure_state_and_sidebar``.
    """
    st.set_page_config(page_title=f"{title} | Question Bank Studio", page_icon=icon, layout="wide",
                       initial_sidebar_state="expanded")
    df, roles = ensure_state_and_sidebar()
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)
    return df, roles


def need_data(df) -> None:
    """Stop the page politely when no dataset is loaded."""
    if df is None:
        st.info("No dataset is loaded yet. Use **Load Question Bank** or upload a file from the sidebar.")
        st.stop()
