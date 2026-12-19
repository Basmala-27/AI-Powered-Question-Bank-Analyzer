"""Educator-facing tools: duplicate detection, topic coverage and balanced exam building."""
from __future__ import annotations

import heapq
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LEVELS = ["Easy", "Medium", "Hard"]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).lower())).strip()


# --------------------------------------------------------------------------------------
# Duplicate / near-duplicate detection
# --------------------------------------------------------------------------------------
def find_duplicate_pairs(
    df: pd.DataFrame,
    text_col: str,
    threshold: float = 0.85,
    max_rows: int = 10000,
    max_pairs: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, Dict[str, int]]:
    """Find near-duplicate questions with TF-IDF cosine similarity.

    Rows are sampled randomly (not just the first N) when the dataset is larger than
    ``max_rows``. Returns the strongest ``max_pairs`` pairs and summary statistics.
    """
    empty = pd.DataFrame(columns=["row_a", "row_b", "similarity", "question_a", "question_b"])
    sub = df[df[text_col].notna()]
    stats = {"rows_checked": 0, "pairs_found": 0, "questions_involved": 0, "exact_duplicates": 0}
    if len(sub) > max_rows:
        sub = sub.sample(max_rows, random_state=seed)
    if len(sub) < 2:
        return empty, stats
    idx = sub.index.to_numpy()
    texts = sub[text_col].astype(str).tolist()
    stats["rows_checked"] = len(texts)
    stats["exact_duplicates"] = int(pd.Series([_normalize(t) for t in texts]).duplicated().sum())

    try:
        tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=30000).fit_transform(texts)
    except ValueError:
        return empty, stats

    heap: list = []
    involved: set = set()
    total = 0
    chunk = 256
    for start in range(0, len(texts), chunk):
        scores = cosine_similarity(tfidf[start:start + chunk], tfidf)
        scores = np.triu(scores, k=start + 1)  # keep only pairs (i, j) with j > i
        ii, jj = np.nonzero(scores >= threshold)
        total += len(ii)
        for i, j in zip(ii, jj):
            gi = start + int(i)
            involved.update((gi, int(j)))
            item = (float(scores[i, j]), gi, int(j))
            if len(heap) < max_pairs:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    stats["pairs_found"] = total
    stats["questions_involved"] = len(involved)
    if not heap:
        return empty, stats
    rows = [
        {"row_a": idx[i], "row_b": idx[j], "similarity": round(s, 4),
         "question_a": texts[i], "question_b": texts[j]}
        for s, i, j in sorted(heap, reverse=True)
    ]
    return pd.DataFrame(rows), stats


# --------------------------------------------------------------------------------------
# Topic coverage
# --------------------------------------------------------------------------------------
def coverage_table(
    df: pd.DataFrame,
    topic_col: str,
    difficulty_col: Optional[str] = None,
    usage_col: Optional[str] = None,
    weak_share_of_mean: float = 0.5,
) -> pd.DataFrame:
    """Per-topic counts, share, difficulty split, usage and a weak-coverage flag.

    A topic is flagged *weak* when it has fewer than ``weak_share_of_mean`` x the mean
    number of questions per topic, or when it has no question for some difficulty level.
    """
    base = df.dropna(subset=[topic_col]).copy()
    base[topic_col] = base[topic_col].astype(str)
    out = base.groupby(topic_col).size().rename("question_count").to_frame()
    out["share_pct"] = (out["question_count"] / max(len(base), 1) * 100).round(2)
    threshold = out["question_count"].mean() * weak_share_of_mean
    out["weak_by_count"] = out["question_count"] < threshold

    if difficulty_col and difficulty_col in base.columns:
        piv = pd.crosstab(base[topic_col], base[difficulty_col].astype(str).str.title())
        for level in LEVELS:
            if level not in piv.columns:
                piv[level] = 0
        piv = piv[[c for c in LEVELS if c in piv.columns] + [c for c in piv.columns if c not in LEVELS]]
        out = out.join(piv)
        out["missing_level"] = (out[LEVELS] == 0).any(axis=1)
    else:
        out["missing_level"] = False
    out["weak"] = out["weak_by_count"] | out["missing_level"]

    if usage_col and usage_col in base.columns and pd.api.types.is_numeric_dtype(base[usage_col]):
        out["avg_usage"] = base.groupby(topic_col)[usage_col].mean().round(2)
    return out.reset_index().sort_values("question_count").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Balanced exam builder
# --------------------------------------------------------------------------------------
def _allocate(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """Largest-remainder allocation so the counts always add up to ``total``."""
    s = sum(ratios.values()) or 1.0
    raw = {k: total * v / s for k, v in ratios.items()}
    counts = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def build_exam(
    df: pd.DataFrame,
    total: int,
    difficulty_col: Optional[str],
    topic_col: Optional[str],
    text_col: str,
    ratios: Optional[Dict[str, float]] = None,
    subject_col: Optional[str] = None,
    subjects: Optional[List[str]] = None,
    usage_col: Optional[str] = None,
    prefer_low_usage: bool = True,
    avoid_duplicates: bool = True,
    dup_threshold: float = 0.8,
    boost_topics: Optional[List[str]] = None,
    candidate_limit: int = 20000,
    seed: int = 42,
) -> tuple[pd.DataFrame, List[str]]:
    """Pick ``total`` questions spread across difficulty levels and topics.

    * difficulty targets follow ``ratios`` (default 30/45/25 Easy/Medium/Hard)
    * topics are cycled round-robin so no topic dominates; ``boost_topics`` go first
    * low-usage questions are preferred and near-duplicates are skipped
    Returns the exam and a list of human-readable notes (shortfalls, fallbacks).
    """
    notes: List[str] = []
    pool = df[df[text_col].notna()].copy()
    if subject_col and subjects:
        pool = pool[pool[subject_col].astype(str).isin(subjects)]
    if pool.empty:
        return pool, ["No questions match the selected filters."]

    pool = pool.sample(frac=1.0, random_state=seed)
    if prefer_low_usage and usage_col and usage_col in pool.columns:
        pool = pool.sort_values(usage_col, kind="stable")
    if difficulty_col and difficulty_col in pool.columns:
        # Trim per difficulty level so a low-usage preference cannot wipe out a whole level.
        level = pool[difficulty_col].astype(str).str.title()
        pool = pool.groupby(level, group_keys=False, sort=False).head(max(candidate_limit // 3, 1))
    else:
        pool = pool.head(candidate_limit)

    vectors = None
    if avoid_duplicates:
        vectors = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=30000).fit_transform(
            pool[text_col].astype(str))
    pos = {ix: n for n, ix in enumerate(pool.index)}
    chosen: List = []
    chosen_vecs: List[int] = []
    skipped_dups = 0

    def is_duplicate(ix) -> bool:
        if vectors is None or not chosen_vecs:
            return False
        sims = cosine_similarity(vectors[pos[ix]], vectors[chosen_vecs])
        return bool(sims.max() >= dup_threshold)

    def take(candidates: pd.DataFrame, count: int) -> int:
        nonlocal skipped_dups
        if count <= 0 or candidates.empty:
            return 0
        queues: Dict[str, List] = {}
        if topic_col and topic_col in candidates.columns:
            for topic, grp in candidates.groupby(candidates[topic_col].astype(str), sort=False):
                queues[topic] = list(grp.index)
        else:
            queues["all"] = list(candidates.index)
        order = sorted(queues, key=lambda t: (t not in (boost_topics or []), len(queues[t])))
        got = 0
        while got < count and any(queues.values()):
            for topic in order:
                if got >= count:
                    break
                while queues[topic]:
                    ix = queues[topic].pop(0)
                    if ix in chosen:
                        continue
                    if is_duplicate(ix):
                        skipped_dups += 1
                        continue
                    chosen.append(ix)
                    chosen_vecs.append(pos[ix])
                    got += 1
                    break
        return got

    if difficulty_col and difficulty_col in pool.columns:
        diff = pool[difficulty_col].astype(str).str.title()
        targets = _allocate(total, ratios or {"Easy": 0.30, "Medium": 0.45, "Hard": 0.25})
        for level, want in targets.items():
            got = take(pool[(diff == level) & ~pool.index.isin(chosen)], want)
            if got < want:
                notes.append(f"Only {got} of {want} requested {level} questions were available.")
    # Fill any shortfall from the remaining pool (any difficulty).
    if len(chosen) < total:
        take(pool[~pool.index.isin(chosen)], total - len(chosen))
    if len(chosen) < total:
        notes.append(f"Exam has {len(chosen)} questions; the filters left too few unique candidates.")
    if skipped_dups:
        notes.append(f"Skipped {skipped_dups} near-duplicate candidates.")

    exam = pool.loc[chosen]
    if difficulty_col and difficulty_col in exam.columns:
        order_map = {l: n for n, l in enumerate(LEVELS)}
        exam = exam.assign(_o=exam[difficulty_col].astype(str).str.title().map(order_map).fillna(9))
        exam = exam.sort_values("_o", kind="stable").drop(columns="_o")
    exam = exam.reset_index(drop=True)
    exam.insert(0, "no", range(1, len(exam) + 1))
    return exam, notes
