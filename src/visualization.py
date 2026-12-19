from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from .histogram import numeric_histogram


def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: str | None = None,
    color_col: str | None = None,
    numeric_cols: List[str] | None = None,
) -> go.Figure:
    """Create a labeled Plotly figure for any dataset and chart selection."""
    plot_df = (df.sample(n=8000, random_state=42)
               if len(df) > 8000 and chart_type in {"Scatter Plot", "Line Chart"} else df)

    if chart_type == "Bar Chart":
        if y_col:
            agg = plot_df.groupby(x_col, dropna=False)[y_col].mean().reset_index().head(25)
            return px.bar(agg, x=x_col, y=y_col, title=f"Mean {y_col} by {x_col}", text_auto=".2f")
        vc = plot_df[x_col].astype(str).value_counts().head(25).reset_index()
        vc.columns = [x_col, "Count"]
        return px.bar(vc, x=x_col, y="Count", title=f"Bar Chart: {x_col}", text_auto=True)

    if chart_type == "Count Plot":
        return px.histogram(plot_df, x=x_col, color=color_col, barmode="group", title=f"Count Plot: {x_col}")

    if chart_type == "Pie Chart":
        vc = plot_df[x_col].astype(str).value_counts().head(12).reset_index()
        vc.columns = [x_col, "Count"]
        return px.pie(vc, names=x_col, values="Count", title=f"Distribution of {x_col}")

    if chart_type == "Histogram":
        fig = numeric_histogram(plot_df, x_col, color_col)
        fig.update_layout(title=f"Histogram: {x_col}", template="plotly_white")
        return fig

    if chart_type == "Box Plot":
        return px.box(
            plot_df,
            x=x_col if (color_col or y_col) else None,
            y=y_col or x_col,
            color=color_col,
            title=f"Box Plot: {y_col or x_col}",
        )

    if chart_type == "Scatter Plot":
        y_use = y_col or (numeric_cols[0] if numeric_cols else x_col)
        return px.scatter(plot_df, x=x_col, y=y_use, color=color_col, title=f"{y_use} vs {x_col}")

    if chart_type == "Line Chart":
        y_use = y_col or (numeric_cols[0] if numeric_cols else x_col)
        return px.line(plot_df.sort_values(x_col), x=x_col, y=y_use, color=color_col, title=f"{y_use} over {x_col}")

    # Correlation Heatmap
    cols = numeric_cols or []
    corr = df[cols].corr(numeric_only=True)
    return px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Correlation Heatmap")


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], model_name: str) -> go.Figure:
    return px.imshow(
        cm,
        x=class_names,
        y=class_names,
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Confusion Matrix - {model_name}",
        labels=dict(x="Predicted", y="Actual"),
    )


def plot_model_comparison(metrics_df: pd.DataFrame, metric_col: str) -> go.Figure:
    return px.bar(
        metrics_df,
        x="Model",
        y=metric_col,
        color="Family",
        title=f"Individual vs Ensemble Comparison ({metric_col})",
        text_auto=".3f",
    )


def plot_clusters(proj_df: pd.DataFrame) -> go.Figure:
    hover_cols = [c for c in proj_df.columns if c not in {"component_1", "component_2", "cluster"}]
    return px.scatter(
        proj_df,
        x="component_1",
        y="component_2",
        color="cluster",
        hover_data=hover_cols,
        title="2D SVD Cluster Projection",
    )
