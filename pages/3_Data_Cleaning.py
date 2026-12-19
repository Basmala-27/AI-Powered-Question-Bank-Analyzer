from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_state import ensure_state_and_sidebar, log_cleaning_action
from src.data_cleaning import (
    apply_category_mapping,
    convert_column_to_numeric,
    CATEGORICAL_METHODS,
    NUMERIC_METHODS,
    apply_missing_plan,
    describe_plan,
    drop_duplicate_rows,
    enrich_missing_question_labels,
    handle_outliers,
    inspect_missing_and_anomalies,
    missing_table,
    normalize_placeholders_and_text,
    remove_selected_values,
    suggest_category_merges,
)

st.set_page_config(page_title="Data Cleaning", layout="wide")
df, roles = ensure_state_and_sidebar()

st.header("Data Cleaning & Quality Repair")
if df is None:
    st.info("Upload a dataset from the sidebar to clean it.")
    st.stop()

st.markdown(
    '<div class="section-note">Inspect missing values, duplicates, mixed strings, and outliers, then apply justified repairs.</div>',
    unsafe_allow_html=True,
)
st.dataframe(inspect_missing_and_anomalies(df), width="stretch", hide_index=True)

c1, c2 = st.columns(2)
with c1:
    st.subheader("1. Duplicates & Normalization")
    if st.button("Remove Duplicate Rows", width="stretch"):
        cleaned, msg = drop_duplicate_rows(df)
        st.session_state["df"] = cleaned
        log_cleaning_action(msg)
        st.success(msg)
        st.rerun()

    if st.button("Trim Whitespace & Convert Placeholders to NaN", width="stretch"):
        cleaned, logs = normalize_placeholders_and_text(df)
        st.session_state["df"] = cleaned
        for m in logs:
            log_cleaning_action(m)
        st.success(" ".join(logs))
        st.rerun()

    str_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if str_cols:
        conv_col = st.selectbox("Extract Numeric Values from Mixed Column (e.g. '8 hours', '80%')", str_cols)
        if st.button("Convert Column to Numeric", width="stretch"):
            cleaned, msg = convert_column_to_numeric(df, conv_col)
            st.session_state["df"] = cleaned
            log_cleaning_action(msg)
            st.success(msg)
            st.rerun()

with c2:
    st.subheader("Missing Values Overview")
    miss = missing_table(df)
    if miss.empty:
        st.success("The active dataset has no missing values.")
    else:
        fig = px.bar(miss, x="Missing %", y="Column", color="Type", orientation="h", text="Missing",
                     title="Share of missing cells per column")
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("2. Missing Value Handling")
_msg = st.session_state.pop("clean_missing_msg", None)
if _msg:
    st.success(_msg)
if miss.empty:
    st.info("Nothing to handle: no column has missing values.")
else:
    st.markdown(
        '<div class="section-note">Choose how to handle each column. The text on the right shows exactly what '
        "will happen. Nothing changes until you press Apply.</div>",
        unsafe_allow_html=True,
    )
    plan: dict = {}
    for kind, methods, default in (("Numeric", NUMERIC_METHODS, "median"),
                                   ("Categorical", CATEGORICAL_METHODS, "mode")):
        group = miss[miss["Type"] == kind]
        if group.empty:
            continue
        st.markdown(f"#### {kind} columns")
        head = st.columns([2, 2, 2, 4])
        for h, label in zip(head, ["Column", "Method", "Constant value", "What will happen"]):
            h.caption(label)
        for _, r in group.iterrows():
            col = r["Column"]
            row = st.columns([2, 2, 2, 4])
            row[0].markdown(f"**{col}**  \n{int(r['Missing']):,} missing ({r['Missing %']}%)")
            col_default = "drop rows" if (kind == "Categorical" and col in roles["text"]) else default
            method = row[1].selectbox("Method", methods, index=methods.index(col_default),
                                      key=f"miss_m_{kind}_{col}", label_visibility="collapsed")
            constant = None
            if method == "constant":
                if kind == "Numeric":
                    constant = row[2].number_input("Value", value=0.0, key=f"miss_c_{kind}_{col}",
                                                   label_visibility="collapsed")
                else:
                    constant = row[2].text_input("Value", value="Unknown", key=f"miss_c_{kind}_{col}",
                                                 label_visibility="collapsed")
            row[3].write(describe_plan(df[col], method, constant))
            plan[col] = (method, constant)

    if st.button("Apply missing value handling", type="primary"):
        cleaned, logs = apply_missing_plan(df, plan)
        st.session_state["df"] = cleaned
        for m in logs:
            log_cleaning_action(m)
        st.session_state["clean_missing_msg"] = " ".join(logs) if logs else "Nothing to change."
        st.rerun()

if roles["numeric"]:
    st.subheader("3. Outlier Detection & Handling")
    oc1, oc2, oc3 = st.columns(3)
    out_cols = oc1.multiselect("Numeric Columns", roles["numeric"])
    out_method = oc2.selectbox("Method", ["iqr", "zscore"])
    out_action = oc3.selectbox("Action", ["clip", "remove"])
    if st.button("Apply Outlier Handling"):
        cleaned, logs = handle_outliers(df, out_cols, method=out_method, action=out_action)
        st.session_state["df"] = cleaned
        for m in logs:
            log_cleaning_action(m)
        st.success(" ".join(logs))
        st.rerun()

if roles["text"]:
    st.subheader("4. Question Bank Missing Label Enrichment")
    q_col = st.selectbox("Text Column", roles["text"])
    if st.button("Add text length features (word_count, char_count)"):
        enriched, logs = enrich_missing_question_labels(df, text_col=q_col)
        st.session_state["df"] = enriched
        for m in logs:
            log_cleaning_action(m)
        st.success(" | ".join(logs))
        st.rerun()

cat_merge_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in roles["text"] and c not in roles["id"]]
if cat_merge_cols:
    st.divider()
    st.subheader("5. Merge Inconsistent Categories & Typos (e.g. hard / Hard / Haard → Hard)")
    st.markdown(
        '<div class="section-note">Automatically groups case, spacing, and fuzzy typo variants, then lets you edit any target label manually before applying.</div>',
        unsafe_allow_html=True,
    )

    default_cat_idx = cat_merge_cols.index("difficulty") if "difficulty" in cat_merge_cols else 0
    mc1, mc2, mc3 = st.columns([1.4, 1.0, 1.0])
    merge_col = mc1.selectbox("Categorical Column to Standardize", cat_merge_cols, index=default_cat_idx)
    sim_thresh = mc2.slider("Fuzzy Similarity Threshold", 0.55, 1.00, 0.78, step=0.01, key="cat_merge_thresh")
    case_fmt = mc3.selectbox("Target Casing", ["Title Case", "Keep Most Frequent", "UPPERCASE", "lowercase"], key="cat_merge_case")

    before_uniq = int(df[merge_col].dropna().astype(str).nunique())
    if before_uniq > 250:
        st.info(f"'{merge_col}' has {before_uniq:,} unique values. Fuzzy merge editor is shown for columns with ≤ 250 unique values.")
    else:
        sig = (merge_col, round(sim_thresh, 2), case_fmt, before_uniq, len(df))
        if st.session_state.get("cat_merge_sig") != sig:
            st.session_state["cat_merge_df"] = suggest_category_merges(
                df, merge_col, similarity_threshold=sim_thresh, case_format=case_fmt
            )
            st.session_state["cat_merge_sig"] = sig

        merge_df = st.session_state["cat_merge_df"]

        with st.expander("Quick Batch Merge (combine multiple values into one custom label)"):
            b1, b2, b3 = st.columns([2.0, 1.2, 0.8])
            selected_vals = b1.multiselect("Select values to merge", merge_df["original_value"].tolist(), key="batch_merge_vals")
            custom_target = b2.text_input("New label", placeholder="e.g. Hard", key="batch_merge_target")
            if b3.button("Stage Merge", width="stretch", key="batch_merge_btn"):
                if selected_vals and custom_target.strip():
                    updated = merge_df.copy()
                    mask = updated["original_value"].isin(selected_vals)
                    updated.loc[mask, "new_value"] = custom_target.strip()
                    updated.loc[mask, "match_reason"] = "Manual Batch"
                    st.session_state["cat_merge_df"] = updated
                    st.rerun()
                else:
                    st.warning("Pick at least one value and enter a new label.")

        edited_df = st.data_editor(
            st.session_state["cat_merge_df"],
            width="stretch",
            hide_index=True,
            disabled=["original_value", "count", "match_reason"],
            column_config={
                "original_value": st.column_config.TextColumn("Original Value"),
                "count": st.column_config.NumberColumn("Rows", format="%d"),
                "new_value": st.column_config.TextColumn("New Label (Editable)"),
                "match_reason": st.column_config.TextColumn("Detected Reason"),
            },
            key=f"editor_{merge_col}",
        )
        st.session_state["cat_merge_df"] = edited_df

        preview_after = int(edited_df["new_value"].astype(str).str.strip().replace("", pd.NA).dropna().nunique())
        p1, p2, p3 = st.columns([1.0, 1.0, 1.5])
        p1.metric("Unique Values (Before → After)", f"{before_uniq} → {preview_after}")
        rows_to_change = int(
            edited_df.loc[edited_df["original_value"].astype(str) != edited_df["new_value"].astype(str).str.strip(), "count"].sum()
        )
        p2.metric("Rows Affected", f"{rows_to_change:,}")

        if p3.button("Apply Category Merge", type="primary", width="stretch"):
            mapping = dict(zip(edited_df["original_value"].astype(str), edited_df["new_value"].astype(str)))
            cleaned, msg = apply_category_mapping(df, merge_col, mapping)
            st.session_state["df"] = cleaned
            st.session_state["cat_merge_sig"] = None
            log_cleaning_action(msg)
            st.success(msg)
            st.rerun()

st.divider()
st.subheader("6. Remove Unwanted Values (e.g. \"null\", \"N/A\", or Custom Text)")
st.markdown(
    '<div class="section-note">Select values from a column\'s unique values and/or type custom text (comma-separated) to convert them to real missing (NaN) or drop matching rows.</div>',
    unsafe_allow_html=True,
)
rm_c1, rm_c2 = st.columns([1.2, 1.8])
rm_col = rm_c1.selectbox("Column to Filter", list(df.columns), index=(list(df.columns).index("difficulty") if "difficulty" in df.columns else 0), key="rm_col")
uniq_preview = df[rm_col].dropna().astype(str).value_counts().head(200).index.tolist()
rm_selected = rm_c2.multiselect("Pick Unique Values to Remove", uniq_preview, key=f"rm_vals_{rm_col}")

rm_c3, rm_c4, rm_c5 = st.columns([1.6, 1.0, 0.8])
rm_custom = rm_c3.text_input("Or Type Custom Text (comma-separated)", placeholder="e.g. null, n/a, ???, unknown", key="rm_custom")
rm_action = rm_c4.selectbox("Action", ["Replace with NaN (Missing)", "Drop Matching Rows"], key="rm_action")
rm_ci = rm_c5.checkbox("Ignore Case", value=True, key="rm_ci")

if st.button("Remove Selected Values", type="primary"):
    custom_items = [x.strip() for x in rm_custom.split(",") if x.strip()]
    all_targets = list(dict.fromkeys(rm_selected + custom_items))
    if not all_targets:
        st.warning("Select at least one unique value or enter custom text to remove.")
    else:
        mode = "drop_rows" if rm_action == "Drop Matching Rows" else "to_nan"
        cleaned, msg = remove_selected_values(df, rm_col, all_targets, mode=mode, case_insensitive=rm_ci)
        st.session_state["df"] = cleaned
        st.session_state["cat_merge_sig"] = None
        log_cleaning_action(msg)
        st.success(msg)
        st.rerun()

if st.session_state.get("cleaning_logs"):
    st.subheader("Cleaning Audit Log")
    for idx, entry in enumerate(st.session_state["cleaning_logs"], 1):
        st.write(f"{idx}. {entry}")
