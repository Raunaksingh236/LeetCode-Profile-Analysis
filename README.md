# LeetCode Profile Analysis

A modular machine learning module for the **AI Placement Management System**. It integrates the **3,511-problem LeetCode catalog** (`dataset/raw/leetcode_combined_dataset.csv`) with live public LeetCode profile extraction, 5-fold cross-validated **classification & regression ML models**, evaluation reporting, and a clean JSON REST API.

## Project Structure

```text
LeetCode-Profile-Analysis/
├── config/config.py                 # Central paths, catalog constants, weights, and thresholds
├── dataset/
│   ├── raw/
│   │   ├── leetcode_combined_dataset.csv  # 3,511-problem LeetCode catalog
│   │   └── leetcode_profiles_raw.csv      # Collected/calibrated candidate profiles
│   └── processed/
│       ├── leetcode_problems_cleaned.csv  # Cleaned problem catalog
│       ├── leetcode_profiles_cleaned.csv  # Validated candidate profiles
│       └── leetcode_features.csv          # Engineered features + readiness targets
├── src/
│   ├── data_collection.py           # Catalog loader, live GraphQL profile fetcher, calibration
│   ├── data_preprocessing.py        # Catalog & profile cleaning, validation, and summary stats
│   ├── feature_engineering.py       # Catalog completion ratios, weighted scores, consistency & contest metrics
│   ├── readiness_scoring.py         # Deterministic 0-100 readiness score and tier mapping
│   ├── model_training.py            # 5-fold CV + training for Classifier & Regressor models
│   ├── model_evaluation.py          # Classification/Regression metrics, reports, and PNG plots
│   └── prediction.py                # Dual-model inference + live profile analysis + problem recommendations
├── models/
│   ├── readiness_classifier.pkl     # Trained readiness tier classifier
│   ├── readiness_regressor.pkl      # Trained continuous readiness score regressor
│   └── model_metadata.json          # CV & test evaluation metadata
├── outputs/
│   ├── plots/                       # Confusion matrix, feature importance, regression scatter plots
│   └── reports/                     # Catalog summary and evaluation reports (JSON and Markdown)
├── app/app.py                       # Starlette JSON REST API
├── tests/test_preprocessing.py      # Unit tests for catalog, pipeline, and dual-model inference
└── main.py                          # CLI entry point (train / predict / serve)
```

## Quick Start

### 1. Train & Evaluate Models

```bash
python main.py --mode train
```

### 2. Run Predictions (Python / CLI)

```bash
python main.py --mode predict
python main.py --mode predict --username lee215
```

Or import directly in Python:

```python
from src.prediction import ReadinessPredictor

predictor = ReadinessPredictor()
analysis = predictor.predict_username("lee215")
```

### 3. Run the JSON REST API

```bash
python main.py --mode serve --host 127.0.0.1 --port 8000
```

Endpoints:
- `GET /health` — Classifier, regressor, and catalog availability
- `GET /model/info` — CV and test evaluation metrics
- `GET /catalog/summary` — Problem catalog distribution and top topics
- `GET /predict?username=<handle_or_url>` — Live LeetCode profile analysis
- `POST /predict` — Predict from submitted JSON profile metrics

### 4. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```
