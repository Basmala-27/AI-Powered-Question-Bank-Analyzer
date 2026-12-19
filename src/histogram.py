"""Build numeric histograms using bin counts rather than sending every row to the browser."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def numeric_histogram(df, column, color=None, bins=30, colors=None):
    if column not in df.columns:
        raise ValueError("Select a numeric column for the histogram.")
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("The selected column has no finite numeric values.")
    values = values[valid]
    bins = max(1, min(int(bins), 100))
    edges = np.histogram_bin_edges(values, bins=bins)
    centers = edges[:-1] + np.diff(edges) / 2
    fig = go.Figure()
    if color and color != column and color in df.columns:
        labels = df.loc[valid, color].astype("string").fillna("(missing)").reset_index(drop=True)
        top = labels.value_counts().head(12).index
        labels = labels.where(labels.isin(top), "(other)")
        groups = [(str(label), values[labels.to_numpy() == label]) for label in labels.unique()]
    else:
        groups = [(column, values)]
    for i, (name, group) in enumerate(groups):
        counts, _ = np.histogram(group, bins=edges)
        options = {"marker_color": colors[i % len(colors)]} if colors else {}
        fig.add_bar(x=centers, y=counts, width=np.diff(edges), name=name, **options)
    fig.update_layout(barmode="stack", showlegend=len(groups) > 1)
    fig.update_xaxes(title=column)
    fig.update_yaxes(title="Count")
    return fig
