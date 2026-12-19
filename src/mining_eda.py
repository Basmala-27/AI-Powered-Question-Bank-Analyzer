"""Functions for the EDA."""

import numpy as np
import pandas as pd

from .data_loader import analysis_numeric_columns

# words to guess what each column is
ROLE_WORDS = {
    "difficulty": ["difficulty", "hardness", "complexity"],
    "bloom": ["bloom", "cognitive", "taxonomy", "level"],
    "qtype": ["question_type", "qtype", "type", "format"],
    "subject": ["subject", "course"],
    "topic": ["topic", "chapter", "category", "domain", "unit"],
    "frequency": ["frequency", "freq", "usage", "times_used", "used"],
}
TEXT_WORDS = ["question_text", "question", "text", "prompt", "stem", "content"]

BLOOM_ORDER = ["remember", "understand", "apply", "analyze", "analyse", "evaluate", "create"]
DIFFICULTY_ORDER = ["very easy", "easy", "medium", "moderate", "hard", "difficult", "very hard"]


def guess_roles(df):
    """Guess which column is the text, topic, difficulty etc."""
    roles = {"text": None, "subject": None, "topic": None, "difficulty": None,
             "qtype": None, "bloom": None, "frequency": None}
    text_cols = df.select_dtypes(["object", "string"]).columns.tolist()

    for word in TEXT_WORDS:
        for col in text_cols:
            if word in col.lower() and df[col].astype(str).str.len().mean() > 25:
                roles["text"] = col
                break
        if roles["text"]:
            break
    if roles["text"] is None and text_cols:
        # fall back to the text column with the longest values
        roles["text"] = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())

    taken = {roles["text"]}
    for role in ["difficulty", "bloom", "qtype", "subject", "topic", "frequency"]:
        for word in ROLE_WORDS[role]:
            # a column that is mostly empty can not be the topic / subject / difficulty column
            matches = [c for c in df.columns if c not in taken and word in c.lower() and df[c].isna().mean() < 0.5]
            if role == "frequency":
                # usage frequency has to be a number
                matches = [c for c in matches if pd.api.types.is_numeric_dtype(df[c])]
            if matches:
                roles[role] = matches[0]
                taken.add(matches[0])
                break
    return roles


def add_text_features(df, text_col):
    out = df.copy()
    text = out[text_col].astype("string").fillna("")
    out["char_count"] = text.str.len()
    out["word_count"] = text.str.split().str.len()
    out["avg_word_length"] = (out["char_count"] / out["word_count"].replace(0, np.nan)).round(2)
    out["digit_count"] = text.str.count(r"\d")
    return out


def category_order(series):
    """Bloom / difficulty from low to high, everything else by count."""
    values = series.dropna().astype(str).unique().tolist()
    lower = {v.lower(): v for v in values}
    for scale in (BLOOM_ORDER, DIFFICULTY_ORDER):
        known = [lower[s] for s in scale if s in lower]
        if len(known) >= 2 and len(known) >= len(values) / 2:
            return known + sorted(v for v in values if v not in known)
    return series.astype(str).value_counts().index.tolist()


# statistics

def numeric_stats(df):
    """mean, median, mode, std, min, max and skew of the numeric columns."""
    num = df[analysis_numeric_columns(df)]
    if num.empty:
        return pd.DataFrame()
    stats = pd.DataFrame({
        "count": num.count(),
        "mean": num.mean(),
        "median": num.median(),
        "mode": num.mode().iloc[0] if len(num.mode()) else np.nan,
        "std": num.std(),
        "min": num.min(),
        "max": num.max(),
        "skew": num.skew(),
    })
    return stats.round(3)


def categorical_stats(df):
    cat = df.select_dtypes(["object", "string", "category"])
    rows = []
    for col in cat.columns:
        counts = cat[col].value_counts()
        if counts.empty:
            continue
        rows.append({
            "column": col,
            "unique": cat[col].nunique(),
            "mode": counts.index[0],
            "mode_count": counts.iloc[0],
            "mode_%": round(counts.iloc[0] / counts.sum() * 100, 2),
        })
    return pd.DataFrame(rows)


def frequency_table(df, column):
    counts = df[column].astype(str).value_counts()
    order = [v for v in category_order(df[column]) if v in counts.index]
    counts = counts.reindex(order)
    table = counts.rename("count").rename_axis(column).reset_index()
    table["percent"] = (table["count"] / table["count"].sum() * 100).round(2)
    return table


def group_summary(df, group_col, value_col, functions):
    """Group-by with several functions, e.g. mean word count per topic."""
    return df.groupby(group_col, observed=True)[value_col].agg(functions).round(3).reset_index()


def crosstab(df, row, col, percent=False):
    table = pd.crosstab(df[row].astype(str), df[col].astype(str), normalize="index" if percent else False)
    table = table.reindex(index=[v for v in category_order(df[row]) if v in table.index],
                          columns=[v for v in category_order(df[col]) if v in table.columns])
    return (table * 100).round(2) if percent else table


def correlation(df, method="pearson"):
    num = df[analysis_numeric_columns(df)]
    num = num.loc[:, num.nunique() > 1]
    return num.corr(method=method).round(3)


def cramers_v(a, b):
    """Cramer's V: how related two categorical columns are (0 to 1)."""
    table = pd.crosstab(a, b).values
    if min(table.shape) < 2:
        return 0.0
    n = table.sum()
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / n
    chi2 = ((table - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def association_matrix(df, columns, max_unique=300):
    """Cramer's V for every pair of columns."""
    cols = [c for c in columns if c in df.columns and 2 <= df[c].nunique() <= max_unique]
    matrix = pd.DataFrame(1.0, index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            matrix.loc[a, b] = matrix.loc[b, a] = round(cramers_v(df[a].astype(str), df[b].astype(str)), 2)
    return matrix


def pca_2d(df, columns=None):
    """PCA of the standardized numeric columns (numpy only).
    Returns the first two components per row, their share of the variance and the loadings."""
    columns = columns or analysis_numeric_columns(df)
    num = df[columns].replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    num = num.loc[:, num.std() > 0]
    if len(num) < 2 or num.shape[1] < 1:
        raise ValueError("PCA needs at least two complete rows and one varying numeric column.")
    z = ((num - num.mean()) / num.std()).to_numpy()
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    k = min(2, len(s))
    explained = (s ** 2 / (s ** 2).sum())[:k]
    names = ["pc1", "pc2"][:k]
    scores = pd.DataFrame(u[:, :k] * s[:k], index=num.index, columns=names)
    loadings = pd.DataFrame(vt[:k].T, index=num.columns, columns=names).round(3)
    return scores, explained, loadings


def usage_concentration(df, freq_col):
    """Share of all uses made by the top 1% / 10% of the questions."""
    uses = df[freq_col].sort_values(ascending=False).to_numpy()
    total = uses.sum()
    if total == 0:
        return {"top_1%_share": 0.0, "top_10%_share": 0.0, "never_used_%": 100.0}
    top = lambda p: float(uses[: max(int(len(uses) * p), 1)].sum() / total)
    return {"top_1%_share": round(top(0.01) * 100, 1), "top_10%_share": round(top(0.10) * 100, 1),
            "never_used_%": round(float((uses == 0).mean() * 100), 1)}


STOP_WORDS = set("""a an the of and or to in on for with is are was were be been by as at from that this these those
it its what which who how why when where do does did can could should would will not no if then than into about
between using use given following describe explain define state write list name identify""".split())


def common_words(df, text_col, n=20, filter_col=None, filter_value=None):
    data = df
    if filter_col is not None:
        data = df[df[filter_col].astype(str) == str(filter_value)]
    words = data[text_col].astype("string").fillna("").str.lower().str.findall(r"[a-z][a-z'\-]{2,}").explode().dropna()
    words = words[~words.isin(STOP_WORDS)]
    return words.value_counts().head(n).rename_axis("word").reset_index(name="count")


def coverage_table(df, group_col, freq_col=None):
    """Questions (and usage) per group. weak_coverage = less than half of the average number of questions."""
    table = df.groupby(group_col, observed=True).size().rename("questions").to_frame()
    table["questions_%"] = (table["questions"] / table["questions"].sum() * 100).round(2)
    if freq_col in df.columns:
        usage = df.groupby(group_col, observed=True)[freq_col]
        table["total_usage"] = usage.sum()
        table["avg_usage"] = usage.mean().round(2)
    table["weak_coverage"] = table["questions"] < 0.5 * table["questions"].mean()
    return table.sort_values("questions").reset_index()


def find_anomalies(df, column="word_count"):
    """Questions that are very long or short (IQR rule)."""
    s = df[column]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return df[(s < low) | (s > high)]


def write_insights(df, roles):
    """Short text findings, a starting point for the report."""
    notes = [f"The dataset has {len(df):,} questions."]

    labels = {"subject": "Subject", "topic": "Topic", "difficulty": "Difficulty",
              "bloom": "Bloom level", "qtype": "Question type"}
    for role, label in labels.items():
        col = roles.get(role)
        if col not in df.columns:
            continue
        counts = df[col].astype(str).value_counts()
        if len(counts) < 2:
            continue
        top, bottom = counts.index[0], counts.index[-1]
        ratio = counts.iloc[0] / counts.iloc[-1]
        text = (f"{label}: '{top}' is the biggest group ({counts.iloc[0] / counts.sum():.1%}) and "
                f"'{bottom}' the smallest ({counts.iloc[-1] / counts.sum():.1%}).")
        if ratio >= 3:
            text += f" The classes are imbalanced ({ratio:.1f} to 1), which we need to handle before classification."
        notes.append(text)

    if "word_count" in df.columns:
        wc = df["word_count"]
        notes.append(f"Questions have {wc.mean():.1f} words on average (median {wc.median():.0f}, "
                     f"from {wc.min():.0f} to {wc.max():.0f}). {len(find_anomalies(df))} questions are unusually long or short.")
        for role in ("bloom", "difficulty"):
            col = roles.get(role)
            if col in df.columns and df[col].nunique() > 1:
                means = df.groupby(col, observed=True)["word_count"].mean().sort_values()
                notes.append(f"By {labels[role].lower()}, the shortest questions are '{means.index[0]}' "
                             f"({means.iloc[0]:.1f} words) and the longest are '{means.index[-1]}' ({means.iloc[-1]:.1f} words).")

    freq = roles.get("frequency")
    if freq in df.columns and pd.api.types.is_numeric_dtype(df[freq]):
        f = df[freq]
        notes.append(f"Usage frequency: average {f.mean():.1f} uses per question (median {f.median():.0f}, max {f.max():.0f}). "
                     f"{int((f == 0).sum())} questions have never been used.")
        share = usage_concentration(df, freq)
        notes.append(f"The top 10% most used questions make {share['top_10%_share']}% of all uses and "
                     f"{share['never_used_%']}% of the questions were never used.")
        for role in ("topic", "subject"):
            col = roles.get(role)
            if col in df.columns and df[col].nunique() > 1:
                table = coverage_table(df, col, freq)
                weak = table[table["weak_coverage"]][col].astype(str).tolist()
                if weak:
                    notes.append(f"Weakly covered {role}s (less than half of the average number of questions): "
                                 f"{', '.join(weak[:8])}.")
                else:
                    notes.append(f"Every {role} has a reasonable number of questions.")

    b, d = roles.get("bloom"), roles.get("difficulty")
    if b in df.columns and d in df.columns and df[b].nunique() > 1 and df[d].nunique() > 1:
        v = cramers_v(df[b].astype(str), df[d].astype(str))
        strength = "strong" if v >= 0.5 else "moderate" if v >= 0.25 else "weak"
        notes.append(f"Bloom level and difficulty have a {strength} relationship (Cramer's V = {v:.2f}).")

    missing = int(df.isna().sum().sum())
    notes.append("There are no missing values." if missing == 0 else f"There are still {missing} missing values.")
    return notes
