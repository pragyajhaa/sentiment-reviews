# Sentiment Analysis on Customer Reviews

A lightweight, CPU-friendly machine learning project to classify short customer reviews into positive, negative, or neutral using classic ML (no deep learning). Designed to be internship-report ready with clean structure, reproducibility, and clear visuals.

![Project Dashboard](images/dashboard.png)

## Tech Stack
- Python 3.10+
- pandas, numpy
- scikit-learn
- nltk
- matplotlib
- wordcloud
- joblib

## Project Structure
```
sentiment-reviews-ml/
├── data/
│   ├── raw/                 # External datasets go here
│   ├── processed/           # Auto-created processed data
│   └── sample_reviews.csv   # Synthetic sample dataset (balanced)
├── models/                  # Saved artifacts (created after training)
│   ├── vectorizer.joblib
│   ├── model.joblib
│   └── label_encoder.joblib
├── notebooks/
│   ├── 01_eda.ipynb         # Preview cleaning + class balance
│   └── 02_modeling.ipynb    # Train/evaluate + read metrics/figures
├── reports/
│   ├── figures/             # Generated visuals (PNG)
│   └── metrics.json         # Saved metrics
├── src/
│   ├── __init__.py
│   ├── data_prep.py         # Cleaning & preprocessing
│   ├── features.py          # TF-IDF utilities
│   ├── train.py             # Train NB & Logistic, save best
│   ├── evaluate.py          # Metrics + confusion matrix + visuals
│   ├── visualize.py         # Charts & wordclouds
│   ├── predict.py           # CLI prediction
│   └── utils.py             # Paths, logging, helpers
├── docs/
│   ├── project_summary.md
│   ├── experiment_log.md
│   └── how_to_cite_dataset.md
├── tests/
├── requirements.txt
├── Makefile                 # Optional convenience on systems with make
├── LICENSE (MIT)
└── .gitignore
```

## Quickstart
1. Create/activate a Python 3.10+ environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train on the provided sample dataset:
   ```bash
   python -m src.train --data data/sample_reviews.csv
   ```
4. Evaluate and generate visuals/metrics:
   ```bash
   python -m src.evaluate --data data/sample_reviews.csv
   ```
   This produces:
   - `reports/metrics.json`
   - `reports/figures/confusion_matrix.png`
   - `reports/figures/class_balance.png`
   - `reports/figures/wordcloud_[label].png`
   - `reports/figures/top_tokens_class*_pos.png` and `_neg.png` (if applicable)
5. Predict from CLI:
   ```bash
   python -m src.predict --text "I loved the phone case!"
   python -m src.predict --file path/to/texts.txt
   ```

## Windows Step-by-step (PowerShell)
Run these from the project root:

1) Create and activate a virtual environment
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
```
If activation is blocked, allow local scripts for your user (run as admin):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

2) Install dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

3) Train and evaluate
```powershell
python -m src.train --data data/sample_reviews.csv
python -m src.evaluate --data data/sample_reviews.csv
```

4) Quick predictions
```powershell
python -m src.predict --text "I hated the delivery time"
```
From a file (create an example file first):
```powershell
@(
  "Amazing sound quality!",
  "Not worth the price",
  "It's okay for daily use"
) | Set-Content -Encoding UTF8 .\texts.txt

python -m src.predict --file .\texts.txt
```

5) Open notebooks (optional)
```powershell
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_modeling.ipynb
```

## Web Demo (Flask)
Run a minimal, sweet-themed web UI with emoji stickers per sentiment.

1) Ensure artifacts exist (train first):
```powershell
python -m src.train --data data/sample_reviews.csv
```
2) Install deps (already covered above) and start the app:
```powershell
pip install -r requirements.txt
python app.py
```
3) Open http://127.0.0.1:5000 in your browser.

UI notes:
- Minimal, clean layout; subtle accent; separate emoji stickers:
  - Positive: 💚😊
  - Negative: 💔😠
  - Neutral: 😐
- Shows predicted label pill and probability breakdown.

### Optional Make targets
If you have `make`:
```bash
make setup
make train
make evaluate
make predict
make clean
```

## Replacing the Dataset
- Drop your CSV in `data/raw/` or use any path with columns:
  - `review_text` (string)
  - `sentiment` in {positive, negative, neutral}. Short forms {pos, neg, neu} are auto-mapped.
- Example usage with a custom file:
  ```bash
  python -m src.train --data data/raw/your_reviews.csv
  python -m src.evaluate --data data/raw/your_reviews.csv
  ```
- The pipeline handles missing/short texts and will drop rows with too-short cleaned text.

## Troubleshooting
- PowerShell cannot run Activate.ps1: set execution policy for CurrentUser (see above) and re-activate `.venv`.
- First run downloads small NLTK corpora. Ensure internet access, then re-run if it failed.
- Notebook kernel not showing: select the Python kernel for this `.venv` or run `python -m ipykernel install --user --name sentiment-ml` and pick it in Jupyter.
- File prediction requires an existing text file with one review per line (see example above).

## Example Outputs
After running train + evaluate on `data/sample_reviews.csv`, check:
- `reports/metrics.json` for accuracy, macro precision/recall/F1 and per-class metrics.
- `reports/figures/` for:
  - `class_balance.png`
  - `confusion_matrix.png`
  - `wordcloud_positive.png`, `wordcloud_negative.png`, `wordcloud_neutral.png` (if class exists)
  - `top_tokens_class*_pos.png`, `top_tokens_class*_neg.png` (LogisticRegression)

## Method Summary
- Preprocessing (`src/data_prep.py`): lowercase, URL/HTML/mentions/hashtags removal, optional emoji removal, stopwords removal (retain negation words), optional lemmatization.
- Features (`src/features.py`): TF-IDF with ngram_range=(1,2), min_df=2, max_df=0.9, max_features=20000.
- Modeling (`src/train.py`): MultinomialNB and LogisticRegression (liblinear); split 80/20 stratified; choose best by macro-F1.
- Evaluation (`src/evaluate.py`): metrics JSON + confusion matrix; also saves class balance, wordclouds, and top-token charts.
- Prediction (`src/predict.py`): cleans input text the same way as training and prints label + probabilities (if supported).

## Notes on Ethics & Limitations
- Models may encode biases present in the data (e.g., domain/language). Use diverse, representative datasets.
- Limitations: sarcasm, domain drift, creative spellings/slang, long context.
- Keep usage transparent in reports; include caveats in `docs/project_summary.md`.

## License
MIT
