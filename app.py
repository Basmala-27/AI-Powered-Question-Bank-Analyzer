from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src import dashboard as dash
from src.app_state import ensure_state_and_sidebar
from src.data_cleaning import missing_table
from src.data_loader import compute_data_quality_score
from src.feature_extraction import find_similar_questions
from src.histogram import numeric_histogram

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
    '<div class="section-note">Structure, coverage and repeated questions of the active dataset. Cleaning is done in the Data Cleaning page.</div>',
    unsafe_allow_html=True,
)


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch")


def dataset_signature(frame: pd.DataFrame) -> tuple:
    try:
        digest = int(pd.util.hash_pandas_object(frame, index=True).sum() % (2 ** 61))
    except TypeError:
        digest = 0
    return (st.session_state.get("dataset_name"), frame.shape, tuple(map(str, frame.columns)), digest)


@st.cache_data(show_spinner=False)
def c_quality(_df, sig):
    return compute_data_quality_score(_df)


@st.cache_data(show_spinner=False)
def c_text_duplicates(_df, sig, text_col):
    return dash.text_duplicates(_df, text_col)


@st.cache_data(show_spinner=False)
def c_word_counts(_df, sig, text_col):
    return dash.word_counts(_df[text_col])


@st.cache_data(show_spinner=False)
def c_top_words(_df, sig, text_col, n):
    return dash.top_words(_df[text_col], n)


sig = dataset_signature(df)
quality, _ = c_quality(df, sig)

# ---------------------------------------------------------------------------
# Column mapping (detected automatically, can be changed)
# ---------------------------------------------------------------------------
MAP_LABELS = {
    "text": "Question text", "subject": "Subject", "topic": "Topic", "difficulty": "Difficulty",
    "bloom": "Bloom level", "qtype": "Question type", "usage_freq": "Usage frequency", "usage_count": "Usage count",
}
cols_key = abs(hash(tuple(map(str, df.columns))))
mapping: dict = {}
with st.expander("Column mapping (detected automatically - change it if your file uses other names)"):
    map_cols = st.columns(4)
    for i, (role, label) in enumerate(MAP_LABELS.items()):
        numeric = role == "usage_count"
        options = [None] + [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) == numeric
                            or (role == "text" and c in roles["text"])]
        guess = dash.guess_column(df, role, numeric=numeric)
        if role == "text" and roles["text"] and guess not in roles["text"]:
            guess = roles["text"][0]
        mapping[role] = map_cols[i % 4].selectbox(
            label, options, index=options.index(guess) if guess in options else 0,
            format_func=lambda x: "(none)" if x is None else str(x), key=f"dash_map_{role}_{cols_key}",
        )
text_col = mapping["text"]

# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------
missing_total = int(df.isna().sum().sum())
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{df.shape[1]}")
c3.metric("Missing Cells", f"{missing_total:,}")
c4.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")
c5.metric("Data Quality Score", f"{quality}/100")

tab_over, tab_bank, tab_text = st.tabs(
    ["Overview", "Question Bank", "Duplicates & Text"]
)

# ======================= OVERVIEW ==========================================
with tab_over:
    st.subheader("Detected Column Roles")
    role_rows = [{"Role": r.title(), "Count": len(c), "Columns": ", ".join(c)} for r, c in roles.items() if c]
    st.dataframe(pd.DataFrame(role_rows), width="stretch", hide_index=True)

    st.subheader("Missing Values")
    miss = missing_table(df)
    if miss.empty:
        st.success("No missing values in the active dataset.")
    else:
        fig = px.bar(miss, x="Missing %", y="Column", color="Type", orientation="h", text="Missing",
                     title="Share of missing cells per column")
        fig.update_yaxes(categoryorder="total ascending")
        show(fig)
        st.page_link("pages/3_Data_Cleaning.py", label="Handle missing values in Data Cleaning")

    st.subheader("Sample Records")
    n_rows = st.slider("Rows to display", 5, 50, 10, key="dash_sample_rows")
    which = st.radio("Show", ["First records", "Last records", "Random sample"], horizontal=True, key="dash_sample_mode")
    if which == "First records":
        st.dataframe(df.head(n_rows), width="stretch")
    elif which == "Last records":
        st.dataframe(df.tail(n_rows), width="stretch")
    else:
        st.dataframe(df.sample(min(n_rows, len(df))), width="stretch")

# ======================= QUESTION BANK =====================================
with tab_bank:
    if not any(mapping[k] for k in ("difficulty", "bloom", "qtype", "topic", "subject", "usage_freq")):
        st.info("Map a difficulty, topic or subject column in 'Column mapping' to see this analysis.")

    # --- composition -------------------------------------------------------
    st.subheader("Question Bank Composition")
    charts = [(k, "pie") for k in ("difficulty", "usage_freq") if mapping[k]] + \
             [(k, "bar") for k in ("bloom", "qtype", "subject") if mapping[k]]
    for i in range(0, len(charts), 2):
        for col, (role, kind) in zip(st.columns(2), charts[i:i + 2]):
            frame = dash.distribution_frame(df, mapping[role])
            title = f"{MAP_LABELS[role]} ({mapping[role]})"
            if kind == "pie":
                fig = px.pie(frame, names="Value", values="Count", hole=0.4, title=title)
                fig.update_traces(sort=False)
            elif dash.order_levels(frame[frame["Value"] != dash.MISSING_LABEL]["Value"]):
                fig = px.bar(frame, x="Value", y="Count", text="Count", title=title, labels={"Value": mapping[role]})
            else:
                fig = px.bar(frame.sort_values("Count"), x="Count", y="Value", orientation="h", text="Count",
                             title=title, labels={"Value": mapping[role]})
            with col:
                show(fig)

    # --- how two labels relate ----------------------------------------------
    pairs = [(a, b) for a, b in [("difficulty", "bloom"), ("difficulty", "subject"), ("difficulty", "qtype"),
                                 ("usage_freq", "difficulty")] if mapping[a] and mapping[b]]
    if pairs:
        st.subheader("How Labels Relate")
        names = [f"{MAP_LABELS[a]} x {MAP_LABELS[b]}" for a, b in pairs]
        a, b = pairs[names.index(st.selectbox("Combination", names, key="dash_pair"))]
        tab = dash.crosstab_frame(df, mapping[a], mapping[b])
        if tab.empty:
            st.info("Not enough labelled records for this combination.")
        else:
            show(px.imshow(tab, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                           labels=dict(x=mapping[b], y=mapping[a], color="Questions")))

    # --- topic coverage -------------------------------------------------------
    if mapping["topic"]:
        st.subheader("Topic Coverage")
        topic, scope = mapping["topic"], df
        f1, f2, f3 = st.columns(3)
        if mapping["subject"]:
            subjects = ["All subjects"] + sorted(df[mapping["subject"]].dropna().astype(str).unique())
            chosen = f1.selectbox("Subject", subjects, key="dash_topic_subject")
            if chosen != "All subjects":
                scope = df[df[mapping["subject"]].astype(str) == chosen]
        n_top = f2.slider("Topics to show", 5, 40, 15, key="dash_topic_n")
        order = f3.radio("Show", ["Least covered", "Most covered"], horizontal=True, key="dash_topic_order")
        all_topics = dash.distribution_frame(scope, topic, include_missing=False)
        if all_topics.empty:
            st.info("No topic values in this selection.")
        else:
            avg = all_topics["Count"].mean()
            tc = all_topics.sort_values("Count", ascending=(order == "Least covered")).head(n_top)
            fig = px.bar(tc, x="Count", y="Value", orientation="h", text="Count",
                         title=f"{order} topics (average topic: {avg:,.0f} questions)",
                         labels={"Value": topic, "Count": "Questions"})
            fig.update_yaxes(categoryorder="total ascending")
            fig.add_vline(x=avg, line_dash="dash", annotation_text="average")
            show(fig)
            w1, w2 = st.columns(2)
            weak = dash.weak_topics(scope, topic, 0.5)
            w1.markdown(f"**Weakly covered topics** (below 50% of the average): {len(weak)}")
            if weak.empty:
                w1.success("None.")
            else:
                w1.dataframe(weak, width="stretch", hide_index=True)
            if mapping["difficulty"]:
                gaps = dash.topic_gaps(scope, topic, mapping["difficulty"])
                w2.markdown(f"**Topics missing a difficulty level:** {len(gaps)}")
                if gaps.empty:
                    w2.success("None. Every topic has every level.")
                else:
                    w2.dataframe(gaps, width="stretch", hide_index=True)

    # --- usage ------------------------------------------------------------------
    if mapping["usage_count"]:
        ucol = mapping["usage_count"]
        st.subheader("Usage")
        g1, g2 = st.columns(2)
        with g1:
            fig = numeric_histogram(df, ucol, mapping["difficulty"])
            fig.update_layout(title=f"Distribution of {ucol}")
            show(fig)
        with g2:
            if mapping["difficulty"]:
                agg = df.groupby(mapping["difficulty"])[ucol].mean().reset_index()
                lvl = dash.order_levels(agg[mapping["difficulty"]].astype(str))
                if lvl:
                    agg = agg.set_index(agg[mapping["difficulty"]].astype(str)).loc[lvl].reset_index(drop=True)
                show(px.bar(agg, x=mapping["difficulty"], y=ucol, text_auto=".2f",
                            title=f"Average {ucol} by {mapping['difficulty']}"))

# ======================= DUPLICATES & TEXT =================================
with tab_text:
    if not text_col:
        st.info("Map the question text column in 'Column mapping' to analyse repeats and wording.")
    else:
        dup_summary, dup_table = c_text_duplicates(df, sig, text_col)
        wc = c_word_counts(df, sig, text_col)

        st.subheader("Repeated Questions")
        r1, r2, r3 = st.columns(3)
        r1.metric("Repeated groups", f"{dup_summary['groups']:,}")
        r2.metric("Extra copies", f"{dup_summary['extra_copies']:,}")
        r3.metric("Share of bank", f"{dup_summary['pct']}%")
        if dup_table.empty:
            st.success("No exact repeats (ignoring case and punctuation).")
        else:
            st.dataframe(dup_table, width="stretch", hide_index=True)

        st.subheader("Near-Duplicate Questions")
        n1, n2 = st.columns(2)
        thr = n1.slider("Similarity threshold", 0.5, 0.99, 0.85, 0.01, key="dash_sim_thr")
        limit = n2.slider("Questions to compare (random sample)", 200, 5000, min(2000, max(200, len(df))), 100,
                          key="dash_sim_n")
        if st.button("Find similar questions", key="dash_sim_btn"):
            try:
                with st.spinner("Comparing questions..."):
                    sub = df if len(df) <= limit else df.sample(limit, random_state=42)
                    res = find_similar_questions(sub, text_col, threshold=thr, sample_limit=limit)
                st.session_state["dash_sim_result"] = (res, len(sub), thr)
            except ValueError as exc:
                st.warning(str(exc))
        stored = st.session_state.get("dash_sim_result")
        if stored is not None:
            res, n_cmp, used_thr = stored
            st.caption(f"{len(res)} pairs with similarity >= {used_thr} among {n_cmp:,} compared questions.")
            if len(res):
                st.dataframe(res, width="stretch", hide_index=True)
            else:
                st.success("No similar pairs at this threshold.")

        st.subheader("Question Wording")
        l1, l2 = st.columns(2)
        len_df = pd.DataFrame({"Words": wc})
        fig = numeric_histogram(len_df, "Words")
        fig.update_layout(title=f"Words per question (average {wc.mean():.1f})")
        with l1:
            show(fig)
        words = c_top_words(df, sig, text_col, 15)
        fig = px.bar(words, x="Count", y="Word", orientation="h", text="Count", title="Most frequent words")
        fig.update_yaxes(categoryorder="total ascending")
        with l2:
            show(fig)
