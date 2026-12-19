from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.app_state import ensure_state_and_sidebar
from src.eda import analyze_topic_coverage, categorical_summary, grouped_aggregation, numeric_summary
from src.visualization import build_chart

st.set_page_config(page_title="EDA & Visualization", layout="wide")
df, roles = ensure_state_and_sidebar()

st.header("Exploratory Data Analysis & Interactive Visualization")
if df is None:
    st.info("Upload a dataset from the sidebar to analyze it.")
    st.stop()

tab_eda, tab_viz, tab_cov = st.tabs(["Statistical EDA", "Interactive Charts", "Topic & Difficulty Coverage"])

with tab_eda:
    if roles["numeric"]:
        st.subheader("Numeric Summary (Mean, Median, Mode, Std, Min, Max)")
        st.dataframe(numeric_summary(df, roles["numeric"]), width="stretch", hide_index=True)

    if roles["categorical"]:
        st.subheader("Categorical Summary & Frequency")
        st.dataframe(categorical_summary(df, roles["categorical"]), width="stretch", hide_index=True)
        cat_col = st.selectbox("Inspect Frequency Distribution", roles["categorical"])
        vc = df[cat_col].dropna().astype(str).value_counts().head(25).reset_index()
        vc.columns = [cat_col, "Count"]
        st.plotly_chart(px.bar(vc, x=cat_col, y="Count", title=f"Top Values in {cat_col}", text_auto=True), width="stretch")

    if roles["categorical"] and (roles["numeric"] or roles["categorical"]):
        st.subheader("Group-By Aggregation")
        g1, g2, g3 = st.columns(3)
        grp_col = g1.selectbox("Group By", roles["categorical"], key="eda_grp")
        val_choices = roles["numeric"] + [c for c in roles["categorical"] if c != grp_col]
        if val_choices:
            val_col = g2.selectbox("Aggregate Column", val_choices, key="eda_val")
            agg_fn = g3.selectbox("Sort Metric", ["mean", "median", "count", "max"])
            st.dataframe(grouped_aggregation(df, grp_col, val_col, agg_fn).head(30), width="stretch", hide_index=True)

with tab_viz:
    all_cols = list(df.columns)
    filter_col = st.selectbox("Filter column (optional)", [None] + roles["categorical"])
    plot_df = df
    if filter_col:
        values = df[filter_col].dropna().astype(str).value_counts().head(100).index.tolist()
        selected = st.multiselect("Values to include (blank = all)", values)
        if selected:
            plot_df = df[df[filter_col].astype(str).isin(selected)]
    chart_type = st.selectbox(
        "Chart Type",
        ["Bar Chart", "Count Plot", "Pie Chart", "Histogram", "Box Plot", "Scatter Plot", "Line Chart", "Correlation Heatmap"],
    )
    c1, c2, c3 = st.columns(3)
    x_options = roles["numeric"] if chart_type == "Histogram" else all_cols
    x_col = c1.selectbox("X / Category Column", x_options) if x_options else None
    y_col = c2.selectbox("Y / Value Column", [None] + roles["numeric"])
    color_col = c3.selectbox("Color / Group By", [None] + roles["categorical"])

    if chart_type == "Histogram" and not x_options:
        st.info("Histogram requires a numeric column. Use Count Plot for categories.")
    elif chart_type == "Correlation Heatmap" and len(roles["numeric"]) < 2:
        st.warning("Correlation Heatmap requires at least 2 numeric columns.")
    elif chart_type in {"Scatter Plot", "Line Chart", "Box Plot"} and y_col is None:
        st.info("Select a numeric Y column for this chart.")
    else:
        try:
            fig = build_chart(plot_df, chart_type, x_col, y_col, color_col, roles["numeric"])
            st.plotly_chart(fig, width="stretch")
            st.download_button("Download chart", fig.to_html(include_plotlyjs=True).encode("utf-8"),
                               "chart.html", "text/html")
        except (ValueError, TypeError) as exc:
            st.warning(f"Choose compatible columns for this chart. {exc}")

with tab_cov:
    if not roles["categorical"]:
        st.info("No categorical topic column detected.")
    else:
        topic_col = st.selectbox(
            "Topic / Category Column",
            roles["categorical"],
            index=roles["categorical"].index("topic") if "topic" in roles["categorical"] else 0,
        )
        diff_col = st.selectbox(
            "Secondary Breakdown Column (Optional)",
            [None] + roles["categorical"],
            index=(roles["categorical"].index("difficulty") + 1) if "difficulty" in roles["categorical"] else 0,
        )
        cov_df, weak_df = analyze_topic_coverage(df, topic_col=topic_col, difficulty_col=diff_col)
        c1, c2 = st.columns(2)
        c1.markdown("**Weakly Covered Topics (Bottom 25%)**")
        c1.dataframe(weak_df.head(25), width="stretch", hide_index=True)
        c2.plotly_chart(px.bar(weak_df.head(15), x=topic_col, y="question_count", title="Least Covered Categories"), width="stretch")
        st.markdown("**Full Coverage Breakdown**")
        st.dataframe(cov_df.head(50), width="stretch", hide_index=True)
