"""CLI for predicting sentiment on input text or file."""
from __future__ import annotations
import argparse
from pathlib import Path

import joblib
import numpy as np
from .data_prep import clean_text


def predict_text(texts):
    base = Path(__file__).parents[1]
    vectorizer = joblib.load(base / "models" / "vectorizer.joblib")
    model = joblib.load(base / "models" / "model.joblib")
    le = joblib.load(base / "models" / "label_encoder.joblib")

    # Apply the same cleaning as training
    cleaned = [clean_text(t) for t in texts]
    X = vectorizer.transform(cleaned)
    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
    preds = model.predict(X)
    labels = le.inverse_transform(preds)

    outputs = []
    for i, lab in enumerate(labels):
        prob_map = None
        if probs is not None:
            prob_map = {cls: float(probs[i, j]) for j, cls in enumerate(le.classes_)}
        outputs.append({"label": lab, "probs": prob_map})
    return outputs


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Single text input")
    group.add_argument("--file", type=str, help="Path to a text file with one review per line")
    args = parser.parse_args()

    texts = []
    if args.text:
        texts = [args.text]
    else:
        with open(args.file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]

    results = predict_text(texts)
    for i, r in enumerate(results):
        print(f"Input {i+1}: {texts[i]}")
        print(f"Predicted: {r['label']}")
        if r["probs"] is not None:
            print("Probabilities:")
            for k, v in r["probs"].items():
                print(f"  {k}: {v:.4f}")
        print("")


if __name__ == "__main__":
    main()
