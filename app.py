from __future__ import annotations
from pathlib import Path
from typing import Dict, Any

from flask import Flask, render_template, request, jsonify
import joblib

from src.data_prep import clean_text

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

# Lazy-load artifacts at startup
vectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
model = joblib.load(MODELS_DIR / "model.joblib")
label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")

app = Flask(__name__)


def predict_one(text: str) -> Dict[str, Any]:
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    pred = model.predict(X)[0]
    label = label_encoder.inverse_transform([pred])[0]
    probs = None
    if hasattr(model, "predict_proba"):
        prob_vec = model.predict_proba(X)[0]
        probs = {cls: float(prob_vec[i]) for i, cls in enumerate(label_encoder.classes_)}
    return {"label": label, "probs": probs}


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    text = ""
    if request.method == "POST":
        text = request.form.get("review_text", "").strip()
        if text:
            result = predict_one(text)
    return render_template("index.html", result=result, text=text)


@app.route("/api/predict", methods=["POST"]) 
def api_predict():
    data = request.get_json(force=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text'"}), 400
    return jsonify(predict_one(text))


if __name__ == "__main__":
    # Default Flask dev server
    app.run(host="127.0.0.1", port=5000, debug=False)
