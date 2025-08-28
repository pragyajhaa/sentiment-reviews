# Project Summary: Sentiment Analysis on Customer Reviews

## Problem Statement
Identify the sentiment (positive, negative, neutral) of short customer reviews from e-commerce-like text.

## Scope & Limitations
- Classic ML only (no deep learning), CPU-friendly.
- Handles basic noise: URLs, HTML, mentions, hashtags, punctuation.
- Limitations: sarcasm, domain shift, informal spellings, long context, class imbalance.

## Methodology
```
Raw CSV -> Clean (regex, stopwords, lemmatize) -> TF-IDF (1-2 grams) -> Models (NB, Logistic) -> Metrics & Visuals
```

## Results
See `reports/metrics.json` after running training/evaluation.

## Future Work
- Better normalization (spell-correction), emoji handling toggle.
- Hyperparameter search, calibrated probabilities.
- Add cross-validation and error analysis notebook.
