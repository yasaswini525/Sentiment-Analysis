"""Train the baseline sentiment classifier and save reproducible project outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from data_preprocessing import load_movie_reviews, prepare_dataset, project_root


LABELS = ["Negative", "Positive"]


def render_word_cloud(text: str, title: str, output_path: Path | None = None, cmap: str = "viridis"):
    """Draw a small deterministic word-cloud style chart using Matplotlib only."""
    from collections import Counter

    frequencies = Counter(text.split()).most_common(45)
    if not frequencies:
        raise ValueError("A word cloud needs at least one word.")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=16, pad=15)
    fig.tight_layout()
    fig.canvas.draw()
    axes_box = ax.get_window_extent()
    maximum = frequencies[0][1]
    color_map = plt.get_cmap(cmap)
    placed_boxes = []
    for index, (word, count) in enumerate(frequencies):
        size = 10 + 27 * (count / maximum) ** 0.7
        width = (len(word) * size * 0.62 + 10) / axes_box.width
        height = (size * 1.35 + 8) / axes_box.height
        for attempt in range(6000):
            angle = attempt * math.pi * (3 - math.sqrt(5))
            radius = 0.007 * math.sqrt(attempt)
            x = 0.5 + radius * math.cos(angle)
            y = 0.5 + radius * math.sin(angle)
            box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
            if box[0] < 0.01 or box[1] < 0.01 or box[2] > 0.99 or box[3] > 0.99:
                continue
            overlaps = any(
                not (
                    box[2] + 0.006 < old[0]
                    or box[0] - 0.006 > old[2]
                    or box[3] + 0.012 < old[1]
                    or box[1] - 0.012 > old[3]
                )
                for old in placed_boxes
            )
            if not overlaps:
                ax.text(
                    x,
                    y,
                    word,
                    transform=ax.transAxes,
                    fontsize=size,
                    color=color_map(index / max(1, len(frequencies) - 1)),
                    ha="center",
                    va="center",
                    fontweight="bold" if index < 8 else "normal",
                )
                placed_boxes.append(box)
                break
    if output_path:
        fig.tight_layout()
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig


def build_outputs(data: pd.DataFrame, output_dir: Path) -> None:
    """Save dataset and text-analysis charts, without storing the corpus itself."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    counts = data["sentiment"].value_counts().reindex(LABELS)
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#d96c6c", "#55a878"]
    bars = ax.bar(counts.index, counts.values, color=colors)
    ax.set(title="Movie Review Sentiment Distribution", xlabel="Sentiment", ylabel="Number of reviews")
    ax.bar_label(bars)
    fig.tight_layout()
    fig.savefig(output_dir / "sentiment_distribution.png", dpi=160)
    plt.close(fig)

    for sentiment, filename, color in (
        ("Positive", "positive_wordcloud.png", "Greens"),
        ("Negative", "negative_wordcloud.png", "Reds"),
    ):
        text = " ".join(data.loc[data["sentiment"] == sentiment, "clean_review"])
        cmap = "Greens" if color == "Greens" else "Reds"
        fig = render_word_cloud(text, f"Frequent Terms in {sentiment} Reviews", output_dir / filename, cmap)
        plt.close(fig)

    all_words = " ".join(data["clean_review"]).split()
    most_common = pd.Series(all_words).value_counts().head(15).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    most_common.plot(kind="barh", ax=ax, color="#4c78a8")
    ax.set(title="15 Most Frequent Stemmed Terms", xlabel="Term frequency", ylabel="Stemmed term")
    fig.tight_layout()
    fig.savefig(output_dir / "most_frequent_words.png", dpi=160)
    plt.close(fig)

    data = data.assign(review_length=data["review"].str.split().str.len())
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        data=data,
        x="review_length",
        hue="sentiment",
        bins=40,
        element="step",
        stat="count",
        common_norm=False,
        ax=ax,
    )
    ax.set(title="Review Length Distribution", xlabel="Words per review", ylabel="Number of reviews")
    fig.tight_layout()
    fig.savefig(output_dir / "review_length_distribution.png", dpi=160)
    plt.close(fig)


def train_and_evaluate(project_dir: Path | None = None) -> dict:
    """Train on an 80/20 split, evaluate real test predictions, and save artifacts."""
    root = project_dir or project_root()
    output_dir = root / "outputs"
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_dataset(load_movie_reviews())
    build_outputs(data, output_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_review"],
        data["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=data["sentiment"],
    )
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, pos_label="Positive")),
        "recall": float(recall_score(y_test, predictions, pos_label="Positive")),
        "f1": float(f1_score(y_test, predictions, pos_label="Positive")),
        "classification_report": classification_report(
            y_test, predictions, labels=LABELS, zero_division=0, output_dict=True
        ),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "dataset_size": int(len(data)),
        "label_counts": {key: int(value) for key, value in data["sentiment"].value_counts().items()},
    }

    joblib.dump(model, model_dir / "sentiment_model.joblib")
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=ax,
    )
    ax.set(title="Logistic Regression — Confusion Matrix", xlabel="Predicted label", ylabel="Actual label")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    metric_values = [metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metric_names, metric_values, color=["#4c78a8", "#f2a541", "#55a878", "#b279a2"])
    ax.set_ylim(0, 1)
    ax.set(title="Logistic Regression Test-set Metrics", ylabel="Score (0 to 1)")
    ax.bar_label(bars, fmt="%.3f")
    fig.tight_layout()
    fig.savefig(output_dir / "model_performance.png", dpi=160)
    plt.close(fig)

    return {
        "data": data,
        "model": model,
        "vectorizer": vectorizer,
        "y_test": y_test,
        "predictions": predictions,
        "metrics": metrics,
        "confusion_matrix": matrix,
    }


if __name__ == "__main__":
    results = train_and_evaluate()
    print(f"Dataset rows: {results['metrics']['dataset_size']}")
    print(f"Train/test rows: {results['metrics']['train_size']}/{results['metrics']['test_size']}")
    print("Test metrics:")
    for name in ("accuracy", "precision", "recall", "f1"):
        print(f"  {name.title()}: {results['metrics'][name]:.4f}")
    print("\nClassification report:")
    from sklearn.metrics import classification_report

    print(classification_report(results["y_test"], results["predictions"], zero_division=0))
