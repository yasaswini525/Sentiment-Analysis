"""Dataset loading and shared text preprocessing for the sentiment project.

Both the Jupyter notebook, the training script, the CLI predictor, and the
Streamlit web app import functions from this module so that training and
prediction always use the exact same cleaning pipeline.
"""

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


# Tokenizer that keeps only alphabetic word tokens (removes punctuation & numbers).
_TOKENIZER = RegexpTokenizer(r"[a-z]+")
# Porter Stemmer reduces words to their root form (e.g., "enjoyed" -> "enjoy").
_STEMMER = PorterStemmer()
# Keep negation words because removing them can flip the sentiment of a sentence.
_NEGATION_WORDS = frozenset({"not", "no", "nor"})


def ensure_nltk_data() -> None:
    """Download required NLTK corpora automatically if they are not yet installed."""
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
    """Load NLTK's balanced Movie Reviews corpus into a Pandas DataFrame.

    Returns a DataFrame with two columns:
      - review: raw review text
      - sentiment: 'Positive' or 'Negative'
    """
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
    """Return cached English stopwords from NLTK (excluding core negations)."""
    ensure_nltk_data()
    return frozenset(stopwords.words("english")).difference(_NEGATION_WORDS)


def preprocess_steps(text: str, remove_stopwords: bool = True) -> dict[str, object]:
    """Run every NLP preprocessing step and return intermediate results.

    Useful for learning and displaying before-and-after transformations step by step.
    """
    if not isinstance(text, str):
        text = ""

    # 1. Decode HTML entities and convert text to lowercase.
    lowercased = unescape(text).lower()
    # 2. Remove HTML tags, special characters, numbers, and extra spaces.
    no_html = re.sub(r"<[^>]*>", " ", lowercased)
    cleaned_chars = re.sub(r"[^a-z\s]", " ", no_html)
    normalized = re.sub(r"\s+", " ", cleaned_chars).strip()
    # 3. Tokenize the cleaned text using NLTK's RegexpTokenizer.
    tokens = _TOKENIZER.tokenize(no_html)
    # 4. Remove English stopwords (keeping not, no, nor).
    if remove_stopwords:
        stop_words = _english_stopwords()
        filtered_tokens = [token for token in tokens if token not in stop_words]
    else:
        filtered_tokens = list(tokens)
    # 5. Apply Porter stemming to reduce words to their base form.
    stemmed_tokens = [_STEMMER.stem(token) for token in filtered_tokens]

    return {
        "original": text,
        "lowercased": lowercased,
        "no_html_no_punct": normalized,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "stemmed_tokens": stemmed_tokens,
        "final_text": " ".join(stemmed_tokens),
    }


def clean_review(text: str, remove_stopwords: bool = True) -> str:
    """Clean one review string and return space-separated stemmed tokens."""
    if not isinstance(text, str):
        return ""
    return str(preprocess_steps(text, remove_stopwords=remove_stopwords)["final_text"])


def prepare_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, remove missing/empty/duplicate rows, and add clean text."""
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
    """Return the project root directory regardless of the caller's working directory."""
    return Path(__file__).resolve().parents[1]
