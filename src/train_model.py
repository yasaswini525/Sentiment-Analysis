"""Train sentiment classifiers, evaluate real predictions, and save charts/artifacts.

Trains:
  1. Logistic Regression (primary model)
  2. Multinomial Naive Bayes (comparison model)

Both models share the exact same 80:20 stratified split (random_state=42) and
a TF-IDF vectorizer fitted strictly on the training reviews to avoid leakage.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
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
from sklearn.naive_bayes import MultinomialNB

from data_preprocessing import load_movie_reviews, prepare_dataset, project_root


LABELS = ["Negative", "Positive"]
PALETTE = {"Negative": "#d95f5f", "Positive": "#3b9c6e"}


def render_word_cloud(
    text: str,
    title: str,
    output_path: Path | None = None,
    cmap: str = "Greens",
    max_words: int = 55,
):
    """Render a crisp, high-contrast deterministic word cloud using Matplotlib only.

    Most frequent words are drawn largest and darkest so every word remains
    readable against a white background (avoids extra C-extension dependencies).
    """
    frequencies = Counter(text.split()).most_common(max_words)
    if not frequencies:
        raise ValueError("A word cloud needs at least one word.")

    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor="white")
    ax.set_facecolor("#f9fafb")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#e5e7eb")
        spine.set_linewidth(1)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12, color="#1f2937")

    fig.tight_layout()
    fig.canvas.draw()
    axes_box = ax.get_window_extent()
    maximum = frequencies[0][1]
    color_map = plt.get_cmap(cmap)
    placed_boxes = []
    n_words = max(1, len(frequencies) - 1)

    for index, (word, count) in enumerate(frequencies):
        size = 10 + 28 * (count / maximum) ** 0.65
        width = (len(word) * size * 0.67 + 14) / max(1.0, axes_box.width)
        height = (size * 1.32 + 10) / max(1.0, axes_box.height)
        # Map rank 0 (most frequent) -> darkest shade (0.95), tail -> readable mid-tone (0.48).
        shade = 0.95 - 0.47 * (index / n_words)
        color = color_map(shade)

        for attempt in range(7000):
            angle = attempt * math.pi * (3 - math.sqrt(5))
            radius = 0.0072 * math.sqrt(attempt)
            x = 0.5 + radius * 1.15 * math.cos(angle)
            y = 0.5 + radius * 0.88 * math.sin(angle)
            box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
            if box[0] < 0.02 or box[1] < 0.03 or box[2] > 0.98 or box[3] > 0.97:
                continue
            overlaps = any(
                not (
                    box[2] + 0.012 < old[0]
                    or box[0] - 0.012 > old[2]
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
                    color=color,
                    ha="center",
                    va="center",
                    fontweight="bold" if index < 12 else "normal",
                )
                placed_boxes.append(box)
                break

    if output_path:
        fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    return fig


def build_eda_outputs(data: pd.DataFrame, output_dir: Path) -> None:
    """Create and save all exploratory data analysis visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Sentiment distribution: bar chart + percentage donut chart.
    counts = data["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    bar_colors = [PALETTE[label] for label in LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    bars = axes[0].bar(counts.index, counts.values, color=bar_colors, width=0.55, edgecolor="white")
    axes[0].set(
        title="Sentiment Counts (Bar Chart)",
        xlabel="Sentiment",
        ylabel="Number of Reviews",
        ylim=(0, counts.max() * 1.18),
    )
    axes[0].bar_label(bars, fmt="%d", fontsize=11, fontweight="bold", padding=4)

    axes[1].pie(
        counts.values,
        labels=counts.index,
        colors=bar_colors,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    axes[1].set_title("Positive vs. Negative Share", fontsize=13)
    fig.suptitle("Movie Review Sentiment Distribution", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "sentiment_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Word clouds for positive and negative reviews.
    for sentiment, filename, cmap in (
        ("Positive", "positive_wordcloud.png", "Greens"),
        ("Negative", "negative_wordcloud.png", "Reds"),
    ):
        text = " ".join(data.loc[data["sentiment"] == sentiment, "clean_review"])
        fig = render_word_cloud(
            text,
            f"Most Frequent Terms in {sentiment} Reviews (Stemmed)",
            output_dir / filename,
            cmap=cmap,
        )
        plt.close(fig)

    # 3. Top 15 most frequent stemmed words overall.
    all_words = " ".join(data["clean_review"]).split()
    most_common = pd.Series(all_words).value_counts().head(15).sort_values()
    fig, ax = plt.subplots(figsize=(9.2, 6))
    bars = ax.barh(most_common.index, most_common.values, color="#4c78a8", edgecolor="white")
    ax.set(
        title="Top 15 Most Frequent Words (After Cleaning & Stemming)",
        xlabel="Frequency Across All Reviews",
        ylabel="Stemmed Word",
        xlim=(0, most_common.max() * 1.14),
    )
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "most_frequent_words.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Review length distribution & positive vs. negative comparison.
    lengths = data.assign(review_length=data["review"].str.split().str.len())
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    sns.histplot(
        data=lengths,
        x="review_length",
        hue="sentiment",
        hue_order=LABELS,
        palette=PALETTE,
        bins=35,
        element="step",
        stat="count",
        common_norm=False,
        alpha=0.25,
        ax=axes[0],
    )
    axes[0].set(
        title="Review Length Distribution",
        xlabel="Words per Review",
        ylabel="Number of Reviews",
    )

    sns.boxplot(
        data=lengths,
        x="sentiment",
        y="review_length",
        order=LABELS,
        hue="sentiment",
        hue_order=LABELS,
        palette=PALETTE,
        legend=False,
        ax=axes[1],
    )
    axes[1].set(
        title="Positive vs. Negative Review Length Comparison",
        xlabel="Sentiment",
        ylabel="Words per Review",
    )
    fig.suptitle("Customer Review Length Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "review_length_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluate_predictions(y_true, y_pred) -> dict:
    """Compute real classification metrics for one model's held-out predictions."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label="Positive", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label="Positive", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label="Positive", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True
        ),
    }


def save_evaluation_charts(
    lr_eval: dict,
    nb_eval: dict,
    output_dir: Path,
) -> None:
    """Save confusion matrix heatmaps and model performance comparison chart."""
    sns.set_theme(style="whitegrid")

    # Side-by-side confusion matrices for Logistic Regression & Multinomial Naive Bayes.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, title, ev, cmap in (
        (axes[0], "Logistic Regression (Primary)", lr_eval, "Blues"),
        (axes[1], "Multinomial Naive Bayes (Comparison)", nb_eval, "Purples"),
    ):
        matrix = np.array(ev["confusion_matrix"])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=LABELS,
            yticklabels=LABELS,
            cbar=False,
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        ax.set(title=title, xlabel="Predicted Label", ylabel="Actual Label")
    fig.suptitle("Confusion Matrices on Held-Out Test Set (n = 400)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Grouped bar chart comparing both models on Accuracy, Precision, Recall, F1-score.
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision\n(Positive)", "Recall\n(Positive)", "F1-Score\n(Positive)"]
    lr_scores = [lr_eval[k] for k in metric_keys]
    nb_scores = [nb_eval[k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    bar_width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    lr_bars = ax.bar(x - bar_width / 2, lr_scores, bar_width, label="Logistic Regression", color="#4c78a8")
    nb_bars = ax.bar(x + bar_width / 2, nb_scores, bar_width, label="Multinomial Naive Bayes", color="#7e6bb5")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set(
        title="Model Performance Comparison on Test Set",
        ylabel="Score (0 to 1)",
    )
    ax.bar_label(lr_bars, fmt="%.4f", padding=3, fontsize=8.5, fontweight="bold")
    ax.bar_label(nb_bars, fmt="%.4f", padding=3, fontsize=8.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    ax.set_title("Model Performance Comparison on Test Set", pad=28, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "model_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(project_dir: Path | None = None) -> dict:
    """Run the full training, evaluation, chart generation, and artifact saving pipeline."""
    root = project_dir or project_root()
    output_dir = root / "outputs"
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_data = load_movie_reviews()
    data = prepare_dataset(raw_data)
    build_eda_outputs(data, output_dir)

    # 80:20 stratified split with fixed seed for full reproducibility.
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_review"],
        data["sentiment"],
        test_size=0.20,
        random_state=42,
        stratify=data["sentiment"],
    )

    # Fit TF-IDF strictly on training data to prevent data leakage.
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Primary model: Logistic Regression.
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_tfidf, y_train)
    lr_preds = lr_model.predict(X_test_tfidf)
    lr_eval = evaluate_predictions(y_test, lr_preds)

    # Comparison model: Multinomial Naive Bayes.
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_preds = nb_model.predict(X_test_tfidf)
    nb_eval = evaluate_predictions(y_test, nb_preds)

    # Save primary model artifacts locally (excluded from Git via .gitignore).
    joblib.dump(lr_model, model_dir / "sentiment_model.joblib")
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")

    # Compute review length summary statistics.
    lengths = data["review"].str.split().str.len()
    length_stats = {}
    for label in LABELS:
        sub = lengths[data["sentiment"] == label]
        length_stats[label] = {
            "mean": round(float(sub.mean()), 1),
            "median": round(float(sub.median()), 1),
            "min": int(sub.min()),
            "max": int(sub.max()),
        }

    # Save real computed metrics to JSON so README/app can reference exact numbers.
    metrics = {
        "accuracy": lr_eval["accuracy"],
        "precision": lr_eval["precision"],
        "recall": lr_eval["recall"],
        "f1": lr_eval["f1"],
        "confusion_matrix": lr_eval["confusion_matrix"],
        "classification_report": lr_eval["classification_report"],
        "comparison_models": {
            "Logistic Regression": {
                "accuracy": lr_eval["accuracy"],
                "precision": lr_eval["precision"],
                "recall": lr_eval["recall"],
                "f1": lr_eval["f1"],
                "confusion_matrix": lr_eval["confusion_matrix"],
            },
            "Multinomial Naive Bayes": {
                "accuracy": nb_eval["accuracy"],
                "precision": nb_eval["precision"],
                "recall": nb_eval["recall"],
                "f1": nb_eval["f1"],
                "confusion_matrix": nb_eval["confusion_matrix"],
            },
        },
        "raw_dataset_size": int(len(raw_data)),
        "dataset_size": int(len(data)),
        "duplicates_removed": int(raw_data.duplicated(subset=["review", "sentiment"]).sum()),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "tfidf_features": int(X_train_tfidf.shape[1]),
        "label_counts": {key: int(value) for key, value in data["sentiment"].value_counts().items()},
        "review_length_words": length_stats,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    save_evaluation_charts(lr_eval, nb_eval, output_dir)

    return {
        "data": data,
        "model": lr_model,
        "nb_model": nb_model,
        "vectorizer": vectorizer,
        "y_test": y_test,
        "predictions": lr_preds,
        "nb_predictions": nb_preds,
        "metrics": metrics,
        "confusion_matrix": np.array(lr_eval["confusion_matrix"]),
    }


if __name__ == "__main__":
    results = train_and_evaluate()
    m = results["metrics"]
    print(f"Raw dataset rows:    {m['raw_dataset_size']}")
    print(f"Duplicates removed:  {m['duplicates_removed']}")
    print(f"Clean dataset rows:  {m['dataset_size']}")
    print(f"Train / Test split:  {m['train_size']} / {m['test_size']}")
    print(f"TF-IDF features:     {m['tfidf_features']}")
    print("\nModel Comparison (Held-Out Test Set):")
    for model_name, scores in m["comparison_models"].items():
        print(
            f"  {model_name:24s} | Acc: {scores['accuracy']:.4f} | "
            f"Prec: {scores['precision']:.4f} | Rec: {scores['recall']:.4f} | F1: {scores['f1']:.4f}"
        )
    print("\nLogistic Regression Classification Report:")
    print(classification_report(results["y_test"], results["predictions"], labels=LABELS, zero_division=0))
    print("Multinomial Naive Bayes Classification Report:")
    print(classification_report(results["y_test"], results["nb_predictions"], labels=LABELS, zero_division=0))
