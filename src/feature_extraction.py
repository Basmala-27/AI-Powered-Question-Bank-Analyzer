from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import heapq
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_linguistic_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Add word_count, char_count, avg_word_length, and unique_word_ratio."""
    out = df.copy()
    txt = out[text_col].fillna("").astype(str)
    tokens = txt.str.split()
    out["word_count"] = tokens.str.len()
    out["char_count"] = txt.str.len()
    out["avg_word_length"] = (out["char_count"] / out["word_count"].replace(0, np.nan)).fillna(0.0).round(2)
    out["unique_word_ratio"] = tokens.map(lambda t: round(len(set(t)) / len(t), 3) if t else 0.0)
    return out


def extract_top_ngrams(
    series: pd.Series, ngram_range: Tuple[int, int] = (1, 2), top_k: int = 20, max_rows: int = 15000
) -> pd.DataFrame:
    sub = series.dropna().astype(str).head(max_rows)
    if sub.empty:
        return pd.DataFrame(columns=["ngram", "frequency"])
    vec = CountVectorizer(stop_words="english", ngram_range=ngram_range, max_features=3000)
    try:
        mat = vec.fit_transform(sub)
    except ValueError:
        return pd.DataFrame(columns=["ngram", "frequency"])
    counts = np.asarray(mat.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(counts)[::-1][:top_k]
    return pd.DataFrame({"ngram": terms[order], "frequency": counts[order].astype(int)})


def extract_tfidf_keywords(series: pd.Series, top_k: int = 20, max_rows: int = 15000) -> pd.DataFrame:
    sub = series.dropna().astype(str).head(max_rows)
    if sub.empty:
        return pd.DataFrame(columns=["keyword", "mean_tfidf"])
    vec = TfidfVectorizer(stop_words="english", max_features=3000, sublinear_tf=True)
    try:
        mat = vec.fit_transform(sub)
    except ValueError:
        return pd.DataFrame(columns=["keyword", "mean_tfidf"])
    scores = np.asarray(mat.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(scores)[::-1][:top_k]
    return pd.DataFrame({"keyword": terms[order], "mean_tfidf": np.round(scores[order], 5)})


def find_similar_questions(
    df: pd.DataFrame,
    text_col: str,
    threshold: float = 0.72,
    sample_limit: int = 2500,
    max_pairs: int = 100,
) -> pd.DataFrame:
    """Detect repeated or near-duplicate questions using TF-IDF and Cosine Similarity."""
    sub = df.dropna(subset=[text_col]).head(sample_limit)
    source_indices = sub.index.tolist()
    sub = sub.reset_index(drop=True)
    if len(sub) < 2:
        return pd.DataFrame(columns=["row_a", "row_b", "similarity", "question_a", "question_b"])

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    try:
        tfidf = vec.fit_transform(sub[text_col].astype(str))
    except ValueError:
        return pd.DataFrame(columns=["row_a", "row_b", "similarity", "question_a", "question_b"])
    # Limit the size of each similarity matrix and retain only the strongest pairs.
    top = []
    for start in range(0, len(sub), 128):
        scores = cosine_similarity(tfidf[start:start + 128], tfidf)
        for offset, row in enumerate(scores):
            i = start + offset
            for j in np.flatnonzero(row[i + 1:] >= threshold) + i + 1:
                item = (float(row[j]), i, int(j))
                if len(top) < max_pairs:
                    heapq.heappush(top, item)
                elif item > top[0]:
                    heapq.heapreplace(top, item)
    pairs = [{"row_a": source_indices[i], "row_b": source_indices[j],
              "similarity": round(score, 4), "question_a": str(sub.loc[i, text_col]),
              "question_b": str(sub.loc[j, text_col])}
             for score, i, j in top]
    if not pairs:
        return pd.DataFrame(columns=["row_a", "row_b", "similarity", "question_a", "question_b"])
    return pd.DataFrame(pairs).sort_values("similarity", ascending=False).head(max_pairs).reset_index(drop=True)


def build_balanced_exam(
    df: pd.DataFrame,
    total_questions: int = 20,
    difficulty_col: str | None = "difficulty",
    topic_col: str | None = "topic",
    subject_col: str | None = "subject",
    subject_filter: List[str] | None = None,
    prefer_low_usage: bool = True,
    easy_ratio: float = 0.30,
    medium_ratio: float = 0.45,
    seed: int = 42,
) -> pd.DataFrame:
    """Assemble a balanced exam across difficulty levels, subjects/topics, and low usage."""
    pool = df.copy()
    if subject_col and subject_col in pool.columns and subject_filter:
        pool = pool[pool[subject_col].isin(subject_filter)]
    if pool.empty:
        return pool

    if prefer_low_usage and "usage_count" in pool.columns:
        pool = pool.sample(frac=1.0, random_state=seed).sort_values("usage_count", ascending=True)
    else:
        pool = pool.sample(frac=1.0, random_state=seed)

    if not difficulty_col or difficulty_col not in pool.columns:
        return pool.head(total_questions).reset_index(drop=True)

    n_easy = round(total_questions * easy_ratio)
    n_med = round(total_questions * medium_ratio)
    n_hard = max(0, total_questions - n_easy - n_med)
    targets = {"Easy": n_easy, "Medium": n_med, "Hard": n_hard}

    selected_parts = []
    for level, count in targets.items():
        if count <= 0:
            continue
        sub = pool[pool[difficulty_col].astype(str).str.lower() == level.lower()]
        if topic_col and topic_col in sub.columns and not sub.empty:
            diverse = sub.groupby(topic_col, group_keys=False).head(max(1, count // max(sub[topic_col].nunique(), 1) + 1))
            if len(diverse) >= count:
                selected_parts.append(diverse.head(count))
            else:
                rem = sub.drop(diverse.index).head(count - len(diverse))
                selected_parts.append(pd.concat([diverse, rem]))
        else:
            selected_parts.append(sub.head(count))

    if not selected_parts:
        return pool.head(total_questions).reset_index(drop=True)

    exam = pd.concat(selected_parts).drop_duplicates()
    if len(exam) < total_questions:
        extra = pool.drop(exam.index).head(total_questions - len(exam))
        exam = pd.concat([exam, extra])
    return exam.head(total_questions).reset_index(drop=True)
