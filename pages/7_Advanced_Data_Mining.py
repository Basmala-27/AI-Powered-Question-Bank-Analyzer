from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.app_state import ensure_state_and_sidebar, log_cleaning_action
from src.mining_cleaning import (
    add_template_id, data_quality_report, fix_categories, group_rare_categories,
    report_to_text, remove_duplicates,
)
from src.mining_eda import association_matrix, pca_2d, write_insights, guess_roles
from src.mining_visualization import association_heatmap
from src.question_labeling import add_labels
from src.usage_simulation import simulate_usage

st.set_page_config(page_title="Advanced Data Mining", layout="wide")
df, roles = ensure_state_and_sidebar()
st.header("Advanced data mining")
if df is None:
    st.info("Upload a dataset from the sidebar.")
    st.stop()

columns = list(df.columns)
text_col = st.selectbox("Text column for text analysis", [None] + columns,
                        index=columns.index("question") + 1 if "question" in columns else 0)
mask_cols = st.multiselect("Columns to mask when grouping templates", columns,
                           default=["topic"] if "topic" in columns and text_col != "topic" else [])
audit, cleaning, analysis, labels = st.tabs(["Quality audit", "Cleaning", "Statistics", "Question tools"])

with audit:
    if st.button("Generate quality audit"):
        report = data_quality_report(df, text_col=text_col, mask_cols=mask_cols)
        st.json({k: report[k] for k in ("rows", "columns", "missing_cells", "duplicate_rows",
                                         "duplicate_texts", "template_copies", "score")})
        st.dataframe(report["per_column"], hide_index=True)
        st.download_button("Download audit", report_to_text(report).encode("utf-8"), "quality_audit.txt")
    st.caption("Template matches replace selected values and numbers. Review matches before treating them as duplicates.")

with cleaning:
    cats = st.multiselect("Categorical columns to normalize", roles["categorical"])
    if st.button("Normalize selected categories", disabled=not cats):
        st.session_state["df"] = fix_categories(df, cats)
        log_cleaning_action(f"Normalized categories in {cats}.")
        st.rerun()
    if text_col and st.button("Remove repeated text records"):
        cleaned, count = remove_duplicates(df, text_col)
        st.session_state["df"] = cleaned
        log_cleaning_action(f"Removed {count} repeated records using {text_col}.")
        st.rerun()
    if text_col and st.button("Add template group IDs"):
        if "template_id" in df:
            st.warning("A template_id column already exists.")
        else:
            st.session_state["df"] = add_template_id(df, text_col, mask_cols)
            log_cleaning_action(f"Added template_id using {text_col} and {mask_cols}.")
            st.rerun()
    rare_col = st.selectbox("Category to group", [None] + roles["categorical"])
    minimum = int(st.number_input("Minimum category count", min_value=1, value=30))
    if st.button("Add grouped category", disabled=rare_col is None):
        if f"{rare_col}_grouped" in df:
            st.warning("The grouped column already exists. Rename or remove it first.")
        else:
            cleaned, name, count = group_rare_categories(df, rare_col, minimum)
            st.session_state["df"] = cleaned
            log_cleaning_action(f"Added {name}; grouped {count} rare categories.")
            st.rerun()

with analysis:
    chosen = st.multiselect("Categorical columns for association", roles["categorical"],
                            max_selections=8)
    if st.button("Show Cramer's V", disabled=len(chosen) < 2):
        matrix = association_matrix(df, chosen)
        if matrix.empty:
            st.info("Select columns with 2 to 300 distinct values.")
        else:
            st.plotly_chart(association_heatmap(df, chosen), use_container_width=True)
            st.dataframe(matrix)
    numeric = st.multiselect("Numeric columns for PCA", roles["numeric"], default=roles["numeric"][:3])
    if st.button("Show PCA", disabled=not numeric):
        try:
            scores, explained, _ = pca_2d(df, numeric)
            if "pc2" not in scores:
                scores["pc2"] = 0.0
            st.plotly_chart(px.scatter(scores.sample(min(len(scores), 5000), random_state=42),
                                       x="pc1", y="pc2", title="PCA projection"), use_container_width=True)
            st.write("Explained variance", explained.tolist())
        except ValueError as exc:
            st.warning(str(exc))
    if text_col and st.button("Generate question bank insights"):
        inferred = guess_roles(df)
        inferred["text"] = text_col
        for insight in write_insights(df, inferred):
            st.write(insight)
        st.caption("Interpret simulated usage and rule based labels according to their source columns.")

with labels:
    st.caption("These optional tools create estimates for question banks. Review them before using them as targets.")
    if text_col:
        confirmed = st.checkbox("I want rule based labels for missing question fields")
        if st.button("Add missing question labels", disabled=not confirmed):
            inputs = df.copy()
            inputs["question"] = df[text_col]
            generated = add_labels(inputs)
            out = df.copy()
            added = []
            for col in ("bloom_level", "question_type", "difficulty"):
                if col not in out:
                    out[col] = generated[col]
                    out[f"{col}_source"] = "rule_based"
                    added.append(col)
            if added:
                st.session_state["df"] = out
                log_cleaning_action(f"Added rule based labels: {added}.")
                st.rerun()
            else:
                st.info("All label columns already exist.")
    st.caption("Simulated usage is synthetic and cannot establish real exam usage.")
    if st.button("Add simulated usage count", disabled="simulated_usage_count" in df.columns):
        out = df.copy()
        out["simulated_usage_count"] = simulate_usage(len(out), seed=42)
        out["simulated_usage_source"] = "simulated"
        st.session_state["df"] = out
        log_cleaning_action("Added simulated usage counts with seed 42.")
        st.rerun()
