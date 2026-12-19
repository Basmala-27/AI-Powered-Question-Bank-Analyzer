from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_state import log_cleaning_action
from src.exam_tools import build_exam, coverage_table, find_duplicate_pairs
from src.report_generator import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from src.ui import need_data, setup_page

df, roles = setup_page(
    "Exam Builder & Insights",
    ":material/fact_check:",
    "Build balanced exams, catch repeated questions, and find weakly covered topics.",
)
need_data(df)


def _pick(options: list[str], preferred: tuple[str, ...], allow_none: bool = False):
    """Default to the first preferred column name that exists."""
    items = ([None] if allow_none else []) + options
    for name in preferred:
        if name in options:
            return items.index(name)
    return 0


cats = roles["categorical"]
all_cols = list(df.columns)
numeric = roles["numeric"]
text_options = roles["text"] or all_cols

with st.expander("Column mapping", expanded=False):
    st.caption("The page guesses these from your column names. Change them if you upload a different dataset.")
    m1, m2, m3 = st.columns(3)
    text_col = m1.selectbox("Question text", text_options, index=_pick(text_options, ("question", "Question")))
    topic_col = m2.selectbox("Topic", [None] + cats, index=_pick(cats, ("topic", "Topic"), True))
    diff_col = m3.selectbox("Difficulty", [None] + cats, index=_pick(cats, ("difficulty", "Difficulty"), True))
    m4, m5, m6 = st.columns(3)
    subject_col = m4.selectbox("Subject", [None] + cats, index=_pick(cats, ("subject", "Subject"), True))
    usage_col = m5.selectbox("Usage count (numeric)", [None] + numeric,
                             index=_pick(numeric, ("usage_count", "times_used"), True))
    freq_col = m6.selectbox("Usage frequency (label)", [None] + cats,
                            index=_pick(cats, ("usage_frequency",), True))

tab_exam, tab_dup, tab_cov, tab_usage = st.tabs(
    [":material/auto_awesome: Balanced exam", ":material/content_copy: Duplicates",
     ":material/donut_small: Topic coverage", ":material/history: Usage"]
)

# ------------------------------------------------------------------ Balanced exam
with tab_exam:
    st.markdown('<div class="section-note">Questions are spread across difficulty levels and topics, '
                'prefer rarely used items, and skip near-duplicates.</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1])
    with left:
        total = st.slider("Number of questions", 5, 100, 20)
        st.markdown("**Difficulty mix (%)**")
        r1, r2, r3 = st.columns(3)
        easy = r1.number_input("Easy", 0, 100, 30, step=5)
        medium = r2.number_input("Medium", 0, 100, 45, step=5)
        hard = r3.number_input("Hard", 0, 100, 25, step=5)
        if easy + medium + hard == 0:
            st.warning("Set at least one difficulty percentage above zero.")
        elif easy + medium + hard != 100:
            st.caption(f"Ratios add up to {easy + medium + hard}%. They will be scaled to 100%.")
    with right:
        subjects = []
        if subject_col:
            subjects = st.multiselect("Subjects (blank = all)", sorted(df[subject_col].dropna().astype(str).unique()))
        prefer_low = st.checkbox("Prefer rarely used questions", value=bool(usage_col), disabled=not usage_col)
        avoid_dup = st.checkbox("Skip near-duplicate questions", value=True)
        dup_thr = st.slider("Duplicate threshold", 0.6, 0.98, 0.8, step=0.02, disabled=not avoid_dup)
        boost = st.checkbox("Prioritise weakly covered topics", value=False, disabled=not topic_col)

    if st.button("Generate exam", type="primary", disabled=(easy + medium + hard == 0)):
        boost_topics = None
        if boost and topic_col:
            cov = coverage_table(df, topic_col, diff_col, usage_col)
            boost_topics = cov.loc[cov["weak"], topic_col].astype(str).tolist()
        with st.spinner("Selecting questions..."):
            exam, notes = build_exam(
                df, total, diff_col, topic_col, text_col,
                ratios={"Easy": easy, "Medium": medium, "Hard": hard},
                subject_col=subject_col, subjects=subjects or None, usage_col=usage_col,
                prefer_low_usage=prefer_low, avoid_duplicates=avoid_dup, dup_threshold=dup_thr,
                boost_topics=boost_topics,
            )
        st.session_state["exam_result"] = (exam, notes)

    result = st.session_state.get("exam_result")
    if result is not None:
        exam, notes = result
        if exam.empty:
            st.warning(notes[0] if notes else "No exam could be built.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Questions", len(exam))
            k2.metric("Topics covered", exam[topic_col].nunique() if topic_col else "n/a")
            k3.metric("Avg. usage", f"{exam[usage_col].mean():.1f}" if usage_col else "n/a")
            k4.metric("Subjects", exam[subject_col].nunique() if subject_col else "n/a")
            for note in notes:
                st.info(note)
            c1, c2 = st.columns(2)
            if diff_col:
                mix = exam[diff_col].astype(str).value_counts().reset_index()
                mix.columns = [diff_col, "questions"]
                c1.plotly_chart(px.bar(mix, x=diff_col, y="questions", title="Difficulty mix",
                                       color=diff_col), width="stretch")
            if topic_col:
                tcount = exam[topic_col].astype(str).value_counts().head(15).reset_index()
                tcount.columns = [topic_col, "questions"]
                c2.plotly_chart(px.bar(tcount, x="questions", y=topic_col, orientation="h",
                                       title="Topics in this exam"), width="stretch")
            show = ["no", text_col] + [c for c in (topic_col, diff_col, subject_col, usage_col) if c]
            st.dataframe(exam[show], hide_index=True, width="stretch")
            d1, d2 = st.columns(2)
            d1.download_button("Download exam (CSV)", dataframe_to_csv_bytes(exam[show]), "exam.csv",
                               "text/csv", width="stretch")
            d2.download_button("Download exam (Excel)", dataframe_to_excel_bytes(exam[show]), "exam.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               width="stretch")

# ------------------------------------------------------------------ Duplicates
with tab_dup:
    st.markdown('<div class="section-note">TF-IDF cosine similarity finds repeated and lightly reworded '
                'questions.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    thr = c1.slider("Similarity threshold", 0.6, 0.99, 0.85, step=0.01, key="dup_thr_main")
    max_rows = c2.select_slider("Questions to compare (random sample if larger)",
                                [2000, 5000, 8000, 12000, 20000], value=8000)
    if len(df) > max_rows:
        st.caption(f"The dataset has {len(df):,} rows; a random sample of {max_rows:,} is compared.")
    if st.button("Find duplicates", type="primary"):
        with st.spinner("Comparing questions..."):
            pairs, stats = find_duplicate_pairs(df, text_col, thr, max_rows=max_rows)
        st.session_state["dup_result"] = (pairs, stats)
    dup = st.session_state.get("dup_result")
    if dup is not None:
        pairs, stats = dup
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Questions compared", f"{stats['rows_checked']:,}")
        s2.metric("Similar pairs", f"{stats['pairs_found']:,}")
        s3.metric("Questions involved", f"{stats['questions_involved']:,}")
        s4.metric("Exact repeats", f"{stats['exact_duplicates']:,}")
        if pairs.empty:
            st.success("No pairs above the threshold.")
        else:
            st.caption("Showing the strongest 200 pairs.")
            st.dataframe(pairs, hide_index=True, width="stretch")
            b1, b2 = st.columns(2)
            b1.download_button("Download pairs (CSV)", dataframe_to_csv_bytes(pairs), "duplicate_pairs.csv",
                               "text/csv", width="stretch")
            if b2.button("Remove the second question of each listed pair", width="stretch"):
                drop = [i for i in pairs["row_b"].unique() if i in st.session_state["df"].index]
                st.session_state["df"] = st.session_state["df"].drop(index=drop)
                log_cleaning_action(f"Removed {len(drop)} near-duplicate questions (similarity >= {thr}).")
                st.session_state.pop("dup_result", None)
                st.rerun()

# ------------------------------------------------------------------ Topic coverage
with tab_cov:
    if not topic_col:
        st.info("Choose a topic column in **Column mapping** to analyse coverage.")
    else:
        cov = coverage_table(df, topic_col, diff_col, usage_col)
        k1, k2, k3 = st.columns(3)
        k1.metric("Topics", len(cov))
        k2.metric("Weakly covered", int(cov["weak"].sum()))
        k3.metric("Missing a difficulty level", int(cov["missing_level"].sum()))
        st.markdown('<div class="section-note">A topic is weak if it has under half the average number '
                    'of questions, or has no Easy, Medium or Hard question.</div>', unsafe_allow_html=True)
        view = cov.head(30)
        fig = px.bar(view, x="question_count", y=topic_col, orientation="h", color="weak",
                     color_discrete_map={True: "#ef4444", False: "#3b82f6"},
                     title="Least covered topics (30 lowest)")
        fig.update_layout(yaxis={"categoryorder": "total descending"})
        st.plotly_chart(fig, width="stretch")
        if diff_col:
            levels = [c for c in ("Easy", "Medium", "Hard") if c in cov.columns]
            if levels:
                heat = cov.set_index(topic_col)[levels].head(30)
                st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                                          title="Questions per topic and difficulty (30 lowest topics)"),
                                width="stretch")
        only_weak = st.checkbox("Show only weak topics", value=True)
        table = cov[cov["weak"]] if only_weak else cov
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download coverage table (CSV)", dataframe_to_csv_bytes(cov), "topic_coverage.csv",
                           "text/csv")

# ------------------------------------------------------------------ Usage
with tab_usage:
    if not (usage_col or freq_col):
        st.info("Choose a usage column in **Column mapping** to see usage statistics.")
    else:
        st.caption("Usage values may be simulated. Replace them with real exam history when you have it.")
        c1, c2 = st.columns(2)
        if freq_col:
            freq = df[freq_col].fillna("Unknown").astype(str).value_counts().reset_index()
            freq.columns = [freq_col, "questions"]
            c1.plotly_chart(px.pie(freq, names=freq_col, values="questions", hole=0.45,
                                   title="Usage frequency"), width="stretch")
        if usage_col:
            c2.plotly_chart(px.histogram(df, x=usage_col, nbins=20, title="Times each question was used"),
                            width="stretch")
            u1, u2 = st.columns(2)
            cols = [c for c in (text_col, topic_col, diff_col, usage_col) if c]
            u1.markdown("**Most used (consider retiring)**")
            u1.dataframe(df.nlargest(15, usage_col)[cols], hide_index=True, width="stretch")
            u2.markdown("**Least used (good candidates)**")
            u2.dataframe(df.nsmallest(15, usage_col)[cols], hide_index=True, width="stretch")
