"""Dataset loading and shared text preprocessing for the sentiment project."""

from __future__ import annotations

import re
from functools import lru_cache
from html import unescape
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import movie_reviews, stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer


_TOKENIZER = RegexpTokenizer(r"[a-z]+")
_STEMMER = PorterStemmer()


def ensure_nltk_data() -> None:
    """Download the NLTK corpora needed by this project when they are absent."""
    for package in ("movie_reviews", "stopwords"):
        try:
            nltk.data.find(f"corpora/{package}")
        except LookupError:
            if not nltk.download(package, quiet=True):
                raise RuntimeError(
                    f"Could not download the NLTK {package!r} corpus. "
                    "Check your internet connection and try again."
                )


def load_movie_reviews() -> pd.DataFrame:
    """Load NLTK's balanced movie-review corpus into a two-column DataFrame."""
    ensure_nltk_data()
    rows = []
    for category in ("pos", "neg"):
        sentiment = "Positive" if category == "pos" else "Negative"
        for file_id in movie_reviews.fileids(category):
            rows.append(
                {
                    "review": movie_reviews.raw(file_id),
                    "sentiment": sentiment,
                }
            )
    return pd.DataFrame(rows, columns=["review", "sentiment"])


@lru_cache(maxsize=1)
def _english_stopwords() -> frozenset[str]:
    ensure_nltk_data()
    return frozenset(stopwords.words("english"))


def clean_review(text: str, remove_stopwords: bool = True) -> str:
    """Normalize review text, tokenize with NLTK, remove stopwords, and stem."""
    if not isinstance(text, str):
        return ""

    text = unescape(text).lower()
    text = re.sub(r"<[^>]*>", " ", text)
    tokens = _TOKENIZER.tokenize(text)
    if remove_stopwords:
        # Keep negations because removing them can reverse a review's meaning.
        ignored_words = _english_stopwords().difference({"not", "no", "nor"})
        tokens = [token for token in tokens if token not in ignored_words]
    return " ".join(_STEMMER.stem(token) for token in tokens)


def prepare_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop invalid/duplicate rows and add a consistently cleaned review column."""
    required_columns = {"review", "sentiment"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    prepared = frame.loc[:, ["review", "sentiment"]].copy()
    prepared["review"] = prepared["review"].fillna("").astype(str)
    prepared["sentiment"] = prepared["sentiment"].astype(str).str.strip().str.title()
    prepared = prepared[prepared["sentiment"].isin(["Positive", "Negative"])]
    prepared = prepared[prepared["review"].str.strip().ne("")]
    prepared = prepared.drop_duplicates(subset=["review", "sentiment"]).reset_index(drop=True)
    prepared["clean_review"] = prepared["review"].map(clean_review)
    prepared = prepared[prepared["clean_review"].str.strip().ne("")].reset_index(drop=True)
    return prepared


def project_root() -> Path:
    """Return the project root regardless of the caller's working directory."""
    return Path(__file__).resolve().parents[1]
