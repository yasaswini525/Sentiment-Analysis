"""Load saved model artifacts and predict sentiment for custom customer reviews."""

from __future__ import annotations

import sys

import joblib

from data_preprocessing import clean_review, project_root


def load_artifacts():
    """Load the saved Logistic Regression model and TF-IDF vectorizer.

    If the model files do not exist yet (e.g., on a fresh clone), this function
    runs training automatically so the predictor and Streamlit app work seamlessly.
    """
    model_path = project_root() / "models" / "sentiment_model.joblib"
    vectorizer_path = project_root() / "models" / "tfidf_vectorizer.joblib"
    if not model_path.exists() or not vectorizer_path.exists():
        from train_model import train_and_evaluate

        train_and_evaluate()
    return joblib.load(model_path), joblib.load(vectorizer_path)


def predict_sentiment_with_details(review: str) -> dict:
    """Predict sentiment along with class probabilities and cleaned text."""
    if not review or not review.strip():
        raise ValueError("Please enter a review containing at least one character.")

    model, vectorizer = load_artifacts()
    cleaned_review = clean_review(review)
    if not cleaned_review:
        raise ValueError("The review has no usable words after text cleaning.")

    features = vectorizer.transform([cleaned_review])
    prediction = str(model.predict(features)[0])
    probabilities = {}
    confidence = None
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(features)[0]
        probabilities = {str(label): float(prob) for label, prob in zip(model.classes_, raw_probs)}
        confidence = probabilities.get(prediction)

    return {
        "sentiment": prediction,
        "confidence": confidence,
        "probabilities": probabilities,
        "cleaned_review": cleaned_review,
    }


def predict_sentiment(review: str) -> str:
    """Return just the predicted sentiment label ('Positive' or 'Negative')."""
    return str(predict_sentiment_with_details(review)["sentiment"])


def _print_result(review: str) -> None:
    result = predict_sentiment_with_details(review)
    label = result["sentiment"]
    conf = result["confidence"]
    print(f"\nPredicted Sentiment : {label}")
    if conf is not None:
        print(f"Confidence          : {conf * 100:.1f}%")
    print(f"Cleaned Text        : {result['cleaned_review'][:180]}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        _print_result(" ".join(sys.argv[1:]))
    else:
        print("=" * 55)
        print("  Interactive Customer Review Sentiment Predictor")
        print("  Type a review and press Enter (type 'quit' to exit)")
        print("=" * 55)
        while True:
            try:
                user_review = input("\nEnter a review: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if user_review.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break
            if not user_review:
                print("Please enter some text or type 'quit' to exit.")
                continue
            try:
                _print_result(user_review)
            except ValueError as err:
                print(f"Error: {err}")
