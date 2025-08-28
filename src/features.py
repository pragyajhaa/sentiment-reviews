"""TF-IDF feature utilities."""
from __future__ import annotations
from typing import Tuple

from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectorizer with sensible defaults."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        max_features=20000,
        strip_accents="unicode",
    )


def fit_transform_texts(vectorizer: TfidfVectorizer, texts):
    return vectorizer.fit_transform(texts)


def transform_texts(vectorizer: TfidfVectorizer, texts):
    return vectorizer.transform(texts)
