# LeetCode Profile Analysis — Model Evaluation Report

- **Selected Classifier:** `MultinomialLogisticRegression` (Test Accuracy: 0.9417, Macro-F1: 0.9292)
- **Selected Regressor:** `RandomForestRegressor` (Test RMSE: 1.9027, MAE: 1.5388, R²: 0.9944)
- **Dataset Split:** 600 total (480 train, 120 test, 5-fold CV)

## Classifier Comparison (5-Fold CV & Test Set)

| Model | CV Accuracy | CV Macro-F1 | Test Accuracy | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| RandomForestClassifier | 0.9436 | 0.9336 | 0.9417 | 0.9273 |
| MultinomialLogisticRegression | 0.9313 | 0.9209 | 0.9417 | 0.9292 |

## Regressor Comparison (5-Fold CV & Test Set)

| Model | CV RMSE | CV R² | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| RandomForestRegressor | 1.7536 | 0.9952 | 1.9027 | 1.5388 | 0.9944 |
| RidgeRegressor | 2.2065 | 0.9925 | 2.1997 | 1.6869 | 0.9926 |

## Per-Class Performance (MultinomialLogisticRegression)

| Readiness Level | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| Needs Improvement | 1.0000 | 0.9787 | 0.9892 | 47 |
| Developing | 0.9412 | 0.8000 | 0.8649 | 20 |
| Interview Ready | 0.8529 | 0.9667 | 0.9062 | 30 |
| Placement Ready | 0.9565 | 0.9565 | 0.9565 | 23 |

## Top 10 Feature Importances

| Feature | Importance |
| --- | ---: |
| `medium_solved` | 0.1483 |
| `catalog_completion_ratio` | 0.1290 |
| `consistency_index` | 0.1036 |
| `hard_completion_ratio` | 0.0971 |
| `total_solved` | 0.0959 |
| `weighted_problem_score` | 0.0818 |
| `topics_covered` | 0.0787 |
| `contest_performance_score` | 0.0671 |
| `medium_completion_ratio` | 0.0624 |
| `hard_solved` | 0.0582 |
