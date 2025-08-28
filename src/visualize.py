"""Visualization utilities using matplotlib and wordcloud."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from wordcloud import WordCloud
import numpy as np

from .utils import FIGURE_DIR, logger


def plot_class_distribution(labels: List[str], out_name: str = "class_balance.png") -> None:
    classes, counts = np.unique(labels, return_counts=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(classes, counts)
    ax.set_title("Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    fig.tight_layout()
    out_path = Path(FIGURE_DIR) / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_top_tokens_logreg(model, vectorizer, top_k: int = 15) -> None:
    # Works for binary or multiclass with liblinear one-vs-rest
    if not hasattr(model, "coef_"):
        logger.info("Top tokens plot requires a linear model with coef_. Skipping.")
        return

    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_

    if coefs.ndim == 1:
        coefs = coefs.reshape(1, -1)

    for idx in range(coefs.shape[0]):
        weights = coefs[idx]
        top_pos_idx = np.argsort(weights)[-top_k:][::-1]
        top_neg_idx = np.argsort(weights)[:top_k]

        # Positive weights
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.bar(range(top_k), weights[top_pos_idx])
        ax1.set_xticks(range(top_k))
        ax1.set_xticklabels(feature_names[top_pos_idx], rotation=45, ha='right')
        ax1.set_title(f"Top + tokens (class {idx})")
        fig1.tight_layout()
        fig1.savefig(Path(FIGURE_DIR) / f"top_tokens_class{idx}_pos.png", dpi=300, bbox_inches='tight')
        plt.close(fig1)

        # Negative weights
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar(range(top_k), weights[top_neg_idx])
        ax2.set_xticks(range(top_k))
        ax2.set_xticklabels(feature_names[top_neg_idx], rotation=45, ha='right')
        ax2.set_title(f"Top - tokens (class {idx})")
        fig2.tight_layout()
        fig2.savefig(Path(FIGURE_DIR) / f"top_tokens_class{idx}_neg.png", dpi=300, bbox_inches='tight')
        plt.close(fig2)


def generate_wordclouds(texts: List[str], labels: List[str]) -> None:
    unique_labels = sorted(set(labels))
    for lab in unique_labels:
        corpus = " ".join([t for t, l in zip(texts, labels) if l == lab])
        if not corpus.strip():
            continue
        wc = WordCloud(width=800, height=400, background_color="white").generate(corpus)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.imshow(wc)
        ax.axis("off")
        ax.set_title(f"Wordcloud - {lab}")
        fig.tight_layout()
        fig.savefig(Path(FIGURE_DIR) / f"wordcloud_{lab}.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
