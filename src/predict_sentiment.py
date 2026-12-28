"""Load saved artifacts and predict sentiment for a customer review."""

from __future__ import annotations

import sys

import joblib

from data_preprocessing import clean_review, project_root


def load_artifacts():
    """Load the model and vectorizer, training them if this is a fresh checkout."""
    model_path = project_root() / "models" / "sentiment_model.joblib"
    vectorizer_path = project_root() / "models" / "tfidf_vectorizer.joblib"
    if not model_path.exists() or not vectorizer_path.exists():
        from train_model import train_and_evaluate

        train_and_evaluate()
    return joblib.load(model_path), joblib.load(vectorizer_path)


def predict_sentiment(review: str) -> str:
    """Return the predicted sentiment label for one review."""
    if not review or not review.strip():
        raise ValueError("Please enter a review containing at least one character.")
    model, vectorizer = load_artifacts()
    cleaned_review = clean_review(review)
    if not cleaned_review:
        raise ValueError("The review has no usable words after text cleaning.")
    features = vectorizer.transform([cleaned_review])
    return str(model.predict(features)[0])


if __name__ == "__main__":
    user_review = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Enter a movie review: ")
    print(f"Predicted sentiment: {predict_sentiment(user_review)}")
