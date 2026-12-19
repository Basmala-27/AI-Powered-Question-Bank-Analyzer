from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.app_state import ensure_state_and_sidebar

st.set_page_config(
    page_title="Question Bank Studio",
    page_icon=":material/quiz:",
    layout="wide",
    initial_sidebar_state="expanded",
)

df, roles = ensure_state_and_sidebar()

st.markdown(
    '<div class="hero"><h1>Smart Question Bank Analysis</h1>'
    "<p>Classify questions by difficulty and topic, track usage, detect repeated questions, "
    "find weak topics and build balanced exams.</p></div>",
    unsafe_allow_html=True,
)

if df is None:
    st.info("No dataset is loaded. Use **Load Question Bank** or upload a CSV/Excel file from the sidebar.")
    st.stop()


def _first(*names: str):
    for n in names:
        if n in df.columns:
            return n
    return None


topic_col = _first("topic", "Topic")
diff_col = _first("difficulty", "Difficulty")
subject_col = _first("subject", "Subject")
freq_col = _first("usage_frequency")
text_col = _first("question", "Question") or (roles["text"][0] if roles["text"] else None)

# ----------------------------------------------------------------- KPIs
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Questions", f"{len(df):,}")
c2.metric("Subjects", f"{df[subject_col].nunique():,}" if subject_col else "n/a")
c3.metric("Topics", f"{df[topic_col].nunique():,}" if topic_col else "n/a")
c4.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
c5.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

# ----------------------------------------------------------------- Project targets
st.subheader("Classification targets")
st.markdown('<div class="section-note">The three labels the project predicts and how complete they are '
            "in the active dataset.</div>", unsafe_allow_html=True)
cols = st.columns(3)
for col, label, name in ((cols[0], "Difficulty level", diff_col), (cols[1], "Topic", topic_col),
                         (cols[2], "Usage frequency", freq_col)):
    with col:
        if name is None:
            st.warning(f"**{label}**: no matching column found.")
            continue
        filled = df[name].notna().mean() * 100
        counts = df[name].dropna().astype(str).value_counts()
        st.metric(label, f"{filled:.1f}% labelled", help=f"Column: {name}")
        if len(counts) <= 12:
            fig = px.bar(counts.reset_index(), x=name, y="count", color=name)
            fig.update_layout(showlegend=False, height=260, margin=dict(l=0, r=0, t=10, b=0),
                              xaxis_title=None, yaxis_title=None)
        else:
            fig = px.bar(counts.head(10).reset_index(), x="count", y=name, orientation="h")
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, yaxis_title=None,
                              yaxis={"categoryorder": "total ascending"})
            st.caption(f"{len(counts)} classes; top 10 shown.")
        st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------- Where to go
st.subheader("Where to start")
n1, n2, n3 = st.columns(3)
with n1:
    st.markdown("**Prepare educators' exams**")
    st.page_link("pages/1_Exam_Builder_and_Insights.py", label="Exam Builder & Insights",
                 icon=":material/fact_check:")
    st.caption("Balanced exams, duplicate detection, weak topics and usage.")
with n2:
    st.markdown("**Train and predict**")
    st.page_link("pages/7_ML_and_Clustering.py", label="Machine Learning & Clustering",
                 icon=":material/model_training:")
    st.page_link("pages/9_Saved_Models.py", label="Saved Model Predictions", icon=":material/memory:")
    st.caption("Compare classifiers, cluster questions, predict a new question.")
with n3:
    st.markdown("**Prepare the data**")
    st.page_link("pages/4_Data_Cleaning.py", label="Data Cleaning", icon=":material/cleaning_services:")
    st.page_link("pages/6_NLP_and_Feature_Extraction.py", label="NLP & Features", icon=":material/text_fields:")
    st.caption("Fix missing labels, normalise text and extract features.")

with st.expander("Detected column roles and sample records"):
    import pandas as pd

    role_rows = [{"Role": r.title(), "Count": len(c), "Columns": ", ".join(c)} for r, c in roles.items() if c]
    st.dataframe(pd.DataFrame(role_rows), width="stretch", hide_index=True)
    st.dataframe(df.head(10), width="stretch")
