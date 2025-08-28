"""Data preprocessing utilities for sentiment analysis."""
from __future__ import annotations
import re
import string
from typing import List, Tuple

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from .utils import logger

# Ensure required NLTK data
for pkg, path in [("punkt", "tokenizers/punkt"), ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

lemmatizer = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor"}

LABEL_MAP = {
    "pos": "positive",
    "neg": "negative",
    "neu": "neutral",
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
}

CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "couldn't": "could not",
    "won't": "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "i'm": "i am",
    "you're": "you are",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "we'll": "we will",
    "they'll": "they will",
    "i'd": "i would",
    "you'd": "you would",
    "he'd": "he would",
    "she'd": "she would",
    "we'd": "we would",
    "they'd": "they would",
}

_url_re = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_html_re = re.compile(r"<.*?>")
_user_hash_re = re.compile(r"@\w+|#\w+")
_nonalpha_basic_punct_re = re.compile(r"[^a-zA-Z0-9\s.,!?']+")
_multi_space_re = re.compile(r"\s+")


def _expand_contractions(text: str) -> str:
    for c, e in CONTRACTIONS.items():
        text = re.sub(fr"\b{re.escape(c)}\b", e, text, flags=re.IGNORECASE)
    return text


def clean_text(text: str, preserve_emojis: bool = False, remove_stopwords: bool = True, lemmatize_words: bool = True) -> str:
    """Clean text: lowercase, strip URLs/HTML/@/#, normalize, stopwords, optional lemmatization.

    Args:
        text: Raw input text
        preserve_emojis: Keep emojis if True
        remove_stopwords: Remove stopwords if True
        lemmatize_words: Lemmatize tokens if True
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.strip().lower()
    text = _expand_contractions(text)
    text = _url_re.sub(" ", text)
    text = _html_re.sub(" ", text)
    text = _user_hash_re.sub(" ", text)

    # Remove emojis and non-basic symbols unless preserved
    if not preserve_emojis:
        text = _nonalpha_basic_punct_re.sub(" ", text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove punctuation-only tokens and optionally stopwords
    def keep(tok: str) -> bool:
        if all(ch in string.punctuation for ch in tok):
            return False
        if remove_stopwords and tok in STOP_WORDS:
            return False
        return True

    tokens = [t for t in tokens if keep(t)]

    # Lemmatize
    if lemmatize_words:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

    text = " ".join(tokens)
    text = _multi_space_re.sub(" ", text).strip()
    return text


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned DataFrame with columns: review_text_clean, sentiment.

    - Handles missing/short texts.
    - Maps sentiment labels to {positive, negative, neutral}.
    """
    if "review_text" not in df.columns or "sentiment" not in df.columns:
        raise ValueError("Input DataFrame must contain 'review_text' and 'sentiment' columns")

    df = df.copy()
    df["sentiment"] = df["sentiment"].astype(str).str.lower().map(LABEL_MAP).dropna()

    # Drop rows with unmapped sentiments
    df = df[df["sentiment"].isin(["positive", "negative", "neutral"])]

    # Clean text
    df["review_text_clean"] = df["review_text"].astype(str).apply(lambda x: clean_text(x))

    # Drop empty/very short cleaned texts
    df["_len"] = df["review_text_clean"].str.split().apply(len)
    df = df[df["_len"] >= 2].drop(columns=["_len"]).reset_index(drop=True)

    logger.info(f"Prepared dataframe with {len(df)} rows and classes: {df['sentiment'].value_counts().to_dict()}")
    return df
