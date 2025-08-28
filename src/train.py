"""Training script for sentiment analysis models."""
from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
import joblib

from .utils import logger, RANDOM_SEED, MODELS_DIR
from .data_prep import prepare_dataframe
from .features import build_vectorizer, fit_transform_texts


def train_models(data_path: Path):
    df = pd.read_csv(data_path)
    df = prepare_dataframe(df)

    X = df["review_text_clean"].values
    y = df["sentiment"].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_enc, test_size=0.2, random_state=RANDOM_SEED, stratify=y_enc
    )

    vectorizer = build_vectorizer()
    X_train_vec = fit_transform_texts(vectorizer, X_train)
    X_val_vec = vectorizer.transform(X_val)

    # Models
    models = {
        "MultinomialNB": MultinomialNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, solver="liblinear", random_state=RANDOM_SEED),
    }

    best_model_name = None
    best_model = None
    best_f1 = -1.0

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_val_vec)
        f1 = f1_score(y_val, preds, average="macro")
        logger.info(f"{name} macro-F1: {f1:.4f}")
        logger.info("Classification report:\n" + classification_report(y_val, preds, target_names=le.classes_))
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.joblib")
    joblib.dump(best_model, MODELS_DIR / "model.joblib")
    joblib.dump(le, MODELS_DIR / "label_encoder.joblib")

    logger.info(f"Saved best model: {best_model_name} with macro-F1={best_f1:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(Path(__file__).parents[1] / "data" / "sample_reviews.csv"))
    args = parser.parse_args()
    train_models(Path(args.data))


if __name__ == "__main__":
    main()
