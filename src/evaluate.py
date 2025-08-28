"""Evaluation script to compute metrics and plots."""
from __future__ import annotations
import argparse
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import joblib

from .utils import logger, REPORTS_DIR, FIGURE_DIR
from .data_prep import prepare_dataframe
from .visualize import plot_class_distribution, generate_wordclouds, plot_top_tokens_logreg


def plot_confusion_matrix(cm, labels, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)

    # Annotate
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center')

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def evaluate(data_path: Path):
    df = pd.read_csv(data_path)
    df = prepare_dataframe(df)

    vectorizer = joblib.load(Path(__file__).parents[1] / "models" / "vectorizer.joblib")
    model = joblib.load(Path(__file__).parents[1] / "models" / "model.joblib")
    le = joblib.load(Path(__file__).parents[1] / "models" / "label_encoder.joblib")

    X = df["review_text_clean"].values
    y_true = le.transform(df["sentiment"].values)

    X_vec = vectorizer.transform(X)
    y_pred = model.predict(X_vec)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(le.classes_))), zero_division=0)
    macro_p = precision.mean()
    macro_r = recall.mean()
    macro_f1 = f1.mean()

    metrics = {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "per_class": {label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)} for label, p, r, f, s in zip(le.classes_, precision, recall, f1, support)}
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {REPORTS_DIR / 'metrics.json'}")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(le.classes_))))
    plot_confusion_matrix(cm, le.classes_, Path(FIGURE_DIR) / "confusion_matrix.png")

    print(classification_report(y_true, y_pred, target_names=le.classes_))

    # Additional required visuals
    labels_text = le.inverse_transform(y_true)
    plot_class_distribution(labels_text.tolist(), out_name="class_balance.png")
    texts_clean = df["review_text_clean"].tolist()
    generate_wordclouds(texts_clean, labels_text.tolist())
    # Top tokens (if model exposes coef_)
    try:
        plot_top_tokens_logreg(model, vectorizer, top_k=15)
    except Exception as e:
        logger.info(f"Skipping top tokens chart due to: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(Path(__file__).parents[1] / "data" / "sample_reviews.csv"))
    args = parser.parse_args()
    evaluate(Path(args.data))


if __name__ == "__main__":
    main()
