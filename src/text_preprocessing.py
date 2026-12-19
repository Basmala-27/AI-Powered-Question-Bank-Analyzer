from __future__ import annotations

import re
from typing import List

import pandas as pd

ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "during", "each", "for", "from", "had", "has", "have", "how",
    "in", "into", "is", "it", "its", "may", "might", "more", "most", "must", "not", "of",
    "on", "or", "other", "should", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "under", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
}

_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", str(text).lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def tokenize_text(text: str) -> List[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in ENGLISH_STOPWORDS and len(t) > 1]


def light_stem(word: str) -> str:
    """Lightweight suffix normalizer avoiding external corpus dependencies."""
    if len(word) <= 4:
        return word
    for suffix in ("ingly", "edly", "ation", "tion", "ment", "ness", "able", "ible", "ing", "ies", "ied", "ed", "ly", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix in {"ies", "ied"}:
                return word[: -len(suffix)] + "y"
            return word[: -len(suffix)]
    return word


def preprocess_text(text: str, use_stemming: bool = True) -> str:
    tokens = remove_stopwords(tokenize_text(text))
    if use_stemming:
        tokens = [light_stem(t) for t in tokens]
    return " ".join(tokens)


def preprocess_series(series: pd.Series, use_stemming: bool = True) -> pd.Series:
    return series.fillna("").astype(str).map(lambda s: preprocess_text(s, use_stemming=use_stemming))
