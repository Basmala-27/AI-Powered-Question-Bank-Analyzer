"""Plotly charts."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .mining_eda import association_matrix, category_order, common_words, correlation, coverage_table, crosstab, pca_2d
from .histogram import numeric_histogram

COLORS = ["#2F5D8A", "#C0763A", "#5B8C5A", "#8A5A83", "#B5A642", "#4A8F9C", "#9C4A4A", "#6B6B6B"]
CHART_TYPES = ["Histogram", "Bar chart", "Count plot", "Pie chart", "Box plot", "Violin plot", "Scatter plot", "Line chart",
               "Correlation heatmap"]


def _finish(fig, title, height=420):
    fig.update_layout(template="plotly_white", title=title, height=height, colorway=COLORS,
                      margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


def _hist_figure(df, column, color=None, bins=30):
    return numeric_histogram(df, column, color, bins, COLORS)


def histogram(df, column, color=None, bins=30):
    return _finish(_hist_figure(df, column, color, bins), f"Distribution of {column}")


def count_plot(df, column, color=None, top=25):
    counts = df[column].astype(str).value_counts()
    order = [v for v in category_order(df[column]) if v in counts.index][:top]
    data = df.assign(**{column: df[column].astype(str)})
    data = data[data[column].isin(order)]
    group = [column] + ([color] if color else [])
    data = data.groupby(group, observed=True).size().reset_index(name="count")
    fig = px.bar(data, x=column, y="count", color=color, category_orders={column: order}, color_discrete_sequence=COLORS)
    return _finish(fig, f"Number of questions per {column}")


def bar_chart(df, x, y, agg="mean", color=None):
    group = [x] + ([color] if color else [])
    data = df.groupby(group, observed=True)[y].agg(agg).reset_index()
    data[x] = data[x].astype(str)
    fig = px.bar(data, x=x, y=y, color=color, barmode="group",
                 category_orders={x: category_order(df[x])}, color_discrete_sequence=COLORS)
    fig.update_yaxes(title=f"{agg} of {y}")
    return _finish(fig, f"{agg.capitalize()} of {y} by {x}")


def pie_chart(df, column):
    counts = df[column].astype(str).value_counts().rename_axis(column).reset_index(name="count")
    fig = px.pie(counts, names=column, values="count", color_discrete_sequence=COLORS)
    fig.update_traces(textinfo="percent+label")
    return _finish(fig, f"Share of each {column}")


def box_plot(df, y, x=None, color=None):
    # quartiles and whiskers are worked out here (same IQR rule), so the chart doesn't get all the rows
    data = df if x is None else df.assign(**{x: df[x].astype(str)})
    cats = category_order(df[x]) if x else [None]
    groups = [(y, data)] if color is None else list(data.groupby(color, observed=True))
    fig = go.Figure()
    for i, (name, group) in enumerate(groups):
        xs, q1, med, q3, low, high, avg = [], [], [], [], [], [], []
        for cat in cats:
            s = (group if cat is None else group[group[x] == cat])[y].dropna()
            if s.empty:
                continue
            a, b, c = s.quantile([0.25, 0.5, 0.75])
            xs.append(cat)
            q1.append(a)
            med.append(b)
            q3.append(c)
            low.append(s[s >= a - 1.5 * (c - a)].min())
            high.append(s[s <= c + 1.5 * (c - a)].max())
            avg.append(s.mean())
        fig.add_trace(go.Box(x=xs if x else None, name=str(name), q1=q1, median=med, q3=q3, lowerfence=low,
                             upperfence=high, mean=avg, marker_color=COLORS[i % len(COLORS)]))
    fig.update_layout(boxmode="group", showlegend=color is not None)
    fig.update_yaxes(title=y)
    return _finish(fig, f"{y} by {x}" if x else f"Box plot of {y}")


def scatter_plot(df, x, y, color=None):
    data = df.sample(min(len(df), 5000), random_state=1)
    fig = px.scatter(data, x=x, y=y, color=color, opacity=0.6, color_discrete_sequence=COLORS)
    return _finish(fig, f"{y} vs {x}")


def line_chart(df, x, y, color=None, agg="mean"):
    group = [x] + ([color] if color else [])
    data = df.groupby(group, observed=True)[y].agg(agg).reset_index().sort_values(x)
    fig = px.line(data, x=x, y=y, color=color, markers=True, color_discrete_sequence=COLORS)
    fig.update_yaxes(title=f"{agg} of {y}")
    return _finish(fig, f"{agg.capitalize()} of {y} by {x}")


def correlation_heatmap(df, method="pearson"):
    corr = correlation(df, method)
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
    return _finish(fig, f"{method.capitalize()} correlation", height=max(380, 45 * len(corr)))


def crosstab_heatmap(df, row, col, percent=True):
    table = crosstab(df, row, col, percent)
    fig = px.imshow(table, text_auto=".1f" if percent else True, aspect="auto",
                    color_continuous_scale="Blues", labels=dict(x=col, y=row))
    return _finish(fig, f"{row} and {col}" + (" (% of each row)" if percent else ""), height=max(380, 35 * len(table)))


def stacked_bar(df, x, color, percent=True):
    table = crosstab(df, x, color, percent)
    data = table.reset_index().melt(id_vars=table.index.name, var_name=color, value_name="value")
    data.columns = [x, color, "value"]
    fig = px.bar(data, x=x, y="value", color=color, color_discrete_sequence=COLORS,
                 category_orders={x: list(table.index), color: list(table.columns)})
    fig.update_yaxes(title="% of row" if percent else "count")
    return _finish(fig, f"{color} inside each {x}")


def common_words_chart(df, text_col, n=20, filter_col=None, filter_value=None):
    words = common_words(df, text_col, n, filter_col, filter_value)
    fig = px.bar(words[::-1], x="count", y="word", orientation="h", color_discrete_sequence=[COLORS[0]])
    title = "Most common words"
    if filter_col is not None:
        title += f" ({filter_col} = {filter_value})"
    return _finish(fig, title, height=max(350, 24 * len(words)))


def missing_chart(df):
    missing = (df.isna().mean() * 100).round(2).rename("missing %").rename_axis("column").reset_index()
    fig = px.bar(missing.sort_values("missing %"), x="missing %", y="column", orientation="h",
                 color_discrete_sequence=[COLORS[1]])
    return _finish(fig, "Missing values per column (%)", height=max(300, 25 * len(missing)))


def violin_plot(df, y, x=None, color=None):
    data = df.sample(min(len(df), 5000), random_state=1)    # a sample is enough for the shape
    data = data if x is None else data.assign(**{x: data[x].astype(str)})
    order = {x: category_order(df[x])} if x else None
    fig = px.violin(data, x=x, y=y, color=color, box=True, category_orders=order, color_discrete_sequence=COLORS)
    return _finish(fig, f"{y} by {x}" if x else f"Distribution of {y}")


# charts for the question bank: coverage, usage and relations between the labels

def coverage_bar(df, group_col, show=30):
    """Questions per topic, smallest first. Weak topics (under half of the average) are orange."""
    table = coverage_table(df, group_col).head(show)
    mean = df.groupby(group_col, observed=True).size().mean()
    table["status"] = table["weak_coverage"].map({True: "weak coverage", False: "enough questions"})
    fig = px.bar(table, x="questions", y=group_col, color="status", orientation="h",
                 color_discrete_map={"weak coverage": COLORS[1], "enough questions": COLORS[0]})
    fig.add_vline(x=0.5 * mean, line_dash="dash", line_color="#444",
                  annotation_text="half of the average", annotation_position="top")
    fig.update_yaxes(categoryorder="total descending", title="")
    return _finish(fig, f"The {len(table)} smallest values of {group_col}", height=max(380, 22 * len(table)))


def coverage_treemap(df, parent_col, child_col, value_col=None):
    """Size = number of questions, colour = average of value_col if given."""
    data = df.groupby([parent_col, child_col], observed=True).agg(
        questions=(child_col, "size"), **({"value": (value_col, "mean")} if value_col else {})).reset_index()
    fig = px.treemap(data, path=[px.Constant("All questions"), parent_col, child_col], values="questions",
                     color="value" if value_col else parent_col,
                     color_continuous_scale="Blues" if value_col else None,
                     color_discrete_sequence=COLORS)
    if value_col:
        fig.update_coloraxes(colorbar_title=f"mean {value_col}")
    fig.update_traces(root_color="#f4f4f4")
    return _finish(fig, f"Questions per {parent_col} and {child_col}" +
                   (f" (colour: mean {value_col})" if value_col else ""), height=560)


def usage_histogram(df, freq_col, color=None):
    values = pd.to_numeric(df[freq_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        raise ValueError("Usage column has no finite numeric values.")
    bins = max(1, min(50, int(max(values.max(), 0)) + 1))
    fig = _hist_figure(df, freq_col, color, bins=bins)
    fig.update_yaxes(type="log", title="questions (log scale)")
    return _finish(fig, f"How many times each question was used ({freq_col})")


def usage_pareto(df, freq_col):
    """Share of all uses made by the most used questions."""
    uses = np.sort(df[freq_col].to_numpy())[::-1]
    cumulative = np.cumsum(uses) / max(uses.sum(), 1)
    share = np.arange(1, len(uses) + 1) / len(uses)
    step = max(len(uses) // 400, 1)
    fig = go.Figure()
    fig.add_scatter(x=share[::step] * 100, y=cumulative[::step] * 100, mode="lines", name="actual usage",
                    line=dict(color=COLORS[0], width=3))
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="equal usage",
                    line=dict(color="#888", dash="dash"))
    fig.update_xaxes(title="% of questions (most used first)")
    fig.update_yaxes(title="% of all uses")
    return _finish(fig, "Concentration of usage")


def coverage_usage_bubble(df, group_col, freq_col, color_col=None):
    """One bubble per topic: questions (x), average usage (y), size = total usage."""
    agg = {"questions": (freq_col, "size"), "avg_usage": (freq_col, "mean"), "total_usage": (freq_col, "sum")}
    if color_col and color_col != group_col:
        agg["color"] = (color_col, lambda s: s.mode().iloc[0])
    data = df.groupby(group_col, observed=True).agg(**agg).reset_index()
    fig = px.scatter(data, x="questions", y="avg_usage", size="total_usage", hover_name=group_col,
                     color="color" if "color" in data else None, color_discrete_sequence=COLORS, size_max=40)
    fig.add_hline(y=df[freq_col].mean(), line_dash="dash", line_color="#444", annotation_text="overall average")
    fig.update_xaxes(title=f"questions in the {group_col}", type="log")
    fig.update_yaxes(title="average uses per question")
    return _finish(fig, f"Coverage against usage per {group_col}", height=520)


def association_heatmap(df, columns):
    matrix = association_matrix(df, columns)
    fig = px.imshow(matrix, text_auto=".2f", zmin=0, zmax=1, color_continuous_scale="Blues", aspect="auto")
    return _finish(fig, "How strongly the label columns are related (Cramer's V)", height=max(380, 60 * len(matrix)))


def sankey_chart(df, left, right):
    """Flow from the values of one column to another."""
    table = pd.crosstab(df[left].astype(str), df[right].astype(str))
    left_names = [f"{left}: {v}" for v in table.index]
    right_names = [f"{right}: {v}" for v in table.columns]
    sources, targets, values = [], [], []
    for i in range(len(table.index)):
        for j in range(len(table.columns)):
            if table.iat[i, j] > 0:
                sources.append(i)
                targets.append(len(left_names) + j)
                values.append(int(table.iat[i, j]))
    palette = (COLORS * 10)[:len(left_names) + len(right_names)]
    fig = go.Figure(go.Sankey(node=dict(label=left_names + right_names, color=palette, pad=18),
                              link=dict(source=sources, target=targets, value=values)))
    return _finish(fig, f"{left} to {right}", height=460)


def pca_plot(df, color=None, sample=5000):
    """The questions on the first two principal components of the numeric columns."""
    scores, explained, _ = pca_2d(df)
    data = scores.join(df[[color]].astype(str)) if color else scores
    data = data.sample(min(len(data), sample), random_state=1)
    fig = px.scatter(data, x="pc1", y="pc2", color=color, opacity=0.6, color_discrete_sequence=COLORS)
    fig.update_xaxes(title=f"PC1 ({explained[0]:.0%} of the variance)")
    fig.update_yaxes(title=f"PC2 ({explained[1]:.0%} of the variance)")
    return _finish(fig, "PCA of the numeric columns", height=480)


def scatter_matrix(df, columns, color=None, sample=2000):
    data = df.sample(min(len(df), sample), random_state=1)
    if color:
        data = data.assign(**{color: data[color].astype(str)})
    fig = px.scatter_matrix(data, dimensions=columns, color=color, opacity=0.5, color_discrete_sequence=COLORS)
    fig.update_traces(diagonal_visible=False, marker=dict(size=3))
    return _finish(fig, "Scatter matrix", height=620)


def parallel_categories(df, columns):
    """How the questions flow through several label columns at once (counted first, so it stays fast)."""
    data = df.assign(**{c: df[c].astype(str) for c in columns}).groupby(columns, observed=True).size().reset_index(name="count")
    dims = [dict(label=c, values=data[c]) for c in columns]
    fig = go.Figure(go.Parcats(dimensions=dims, counts=data["count"], line=dict(color=COLORS[0])))
    return _finish(fig, " / ".join(columns), height=480)


def templates_bar(table):
    """Most repeated templates (from template_duplicates)."""
    data = table.assign(template=table["template"].str.slice(0, 70))
    fig = px.bar(data[::-1], x="copies", y="template", orientation="h", color_discrete_sequence=[COLORS[1]])
    return _finish(fig, "Most repeated question templates", height=max(350, 40 * len(data)))


def make_chart(df, kind, x=None, y=None, color=None, agg="mean"):
    """Build the chart picked in the chart builder."""
    if kind == "Histogram":
        return histogram(df, x, color)
    if kind == "Count plot":
        return count_plot(df, x, color)
    if kind == "Pie chart":
        return pie_chart(df, x)
    if kind == "Bar chart":
        return bar_chart(df, x, y, agg, color)
    if kind == "Box plot":
        return box_plot(df, y, x, color)
    if kind == "Violin plot":
        return violin_plot(df, y, x, color)
    if kind == "Scatter plot":
        return scatter_plot(df, x, y, color)
    if kind == "Line chart":
        return line_chart(df, x, y, color, agg)
    if kind == "Correlation heatmap":
        return correlation_heatmap(df)
    raise ValueError(f"Unknown chart type: {kind}")
