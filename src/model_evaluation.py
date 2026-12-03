"""Evaluate classification and regression models and generate reports and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config.config import (
    CONFUSION_MATRIX_PLOT,
    EVAL_REPORT_JSON,
    EVAL_REPORT_MD,
    FEATURE_IMPORTANCE_PLOT,
    READINESS_LEVELS,
    REGRESSION_SCATTER_PLOT,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, per-class precision/recall/F1, macro-F1, and confusion matrix."""
    class_labels = list(labels or READINESS_LEVELS)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(class_labels)}
    n_classes = len(class_labels)

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for true_lbl, pred_lbl in zip(y_true, y_pred):
        cm[label_to_idx[str(true_lbl)], label_to_idx[str(pred_lbl)]] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []

    for idx, lbl in enumerate(class_labels):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        f1_scores.append(f1)
        per_class[lbl] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }

    accuracy = float(np.trace(cm) / max(cm.sum(), 1))
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "labels": class_labels,
        "confusion_matrix": cm.tolist(),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE, MAE, and R-squared for continuous readiness score predictions."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    errors = y_t - y_p
    rmse = float(np.sqrt(np.mean(errors * errors)))
    mae = float(np.mean(np.abs(errors)))
    ss_res = float(np.sum(errors * errors))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2_score": round(r2, 4),
    }


def _plot_confusion_matrix(
    cm: list[list[int]],
    labels: list[str],
    output_path: Path,
) -> None:
    """Render a clean confusion matrix heatmap image using Pillow."""
    n = len(labels)
    cell_size = 95
    margin_left = 185
    margin_top = 80
    margin_right = 40
    margin_bottom = 120
    width = margin_left + n * cell_size + margin_right
    height = margin_top + n * cell_size + margin_bottom

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((margin_left, 25), "Readiness Classification Confusion Matrix", fill=(20, 24, 35), font=font)

    max_val = max(max(row) for row in cm) if cm else 1
    max_val = max(max_val, 1)

    for r in range(n):
        row_lbl = labels[r]
        draw.text((15, margin_top + r * cell_size + cell_size // 2 - 6), row_lbl, fill=(40, 40, 50), font=font)
        for c in range(n):
            val = cm[r][c]
            intensity = val / max_val
            red = int(235 - intensity * 195)
            green = int(242 - intensity * 145)
            blue = int(252 - intensity * 40)
            x0 = margin_left + c * cell_size
            y0 = margin_top + r * cell_size
            draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=(red, green, blue), outline=(180, 190, 205))
            text_color = (255, 255, 255) if intensity > 0.55 else (20, 24, 35)
            draw.text((x0 + cell_size // 2 - 8, y0 + cell_size // 2 - 6), str(val), fill=text_color, font=font)

    for c, col_lbl in enumerate(labels):
        draw.text(
            (margin_left + c * cell_size + 6, margin_top + n * cell_size + 15),
            col_lbl[:14],
            fill=(40, 40, 50),
            font=font,
        )
    draw.text((margin_left + (n * cell_size) // 2 - 40, height - 35), "Predicted Label", fill=(30, 30, 40), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def _plot_feature_importance(
    feature_importances: dict[str, float],
    output_path: Path,
    top_n: int = 10,
) -> None:
    """Render a horizontal bar chart of top feature importances using Pillow."""
    items = list(feature_importances.items())[:top_n]
    if not items:
        return

    bar_height = 28
    gap = 12
    margin_left = 210
    margin_top = 60
    margin_right = 80
    bar_max_width = 420
    width = margin_left + bar_max_width + margin_right
    height = margin_top + len(items) * (bar_height + gap) + 40

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((20, 20), "Top Feature Importances (Readiness Model)", fill=(20, 24, 35), font=font)
    max_imp = max(val for _, val in items) or 1.0

    for idx, (feat, val) in enumerate(items):
        y0 = margin_top + idx * (bar_height + gap)
        y1 = y0 + bar_height
        bar_w = int((val / max_imp) * bar_max_width)
        draw.text((18, y0 + 8), feat, fill=(40, 45, 55), font=font)
        draw.rectangle([margin_left, y0, margin_left + bar_w, y1], fill=(48, 107, 196))
        draw.text((margin_left + bar_w + 8, y0 + 8), f"{val:.4f}", fill=(30, 35, 45), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def _plot_regression_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Render an actual-vs-predicted readiness score scatter plot using Pillow."""
    size = 520
    margin = 65
    plot_span = size - 2 * margin

    img = Image.new("RGB", (size, size), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((margin, 20), "Readiness Score Regressor: Actual vs Predicted", fill=(20, 24, 35), font=font)
    draw.rectangle([margin, margin, size - margin, size - margin], outline=(120, 130, 145))
    draw.line([margin, size - margin, size - margin, margin], fill=(200, 80, 80), width=2)

    for actual, pred in zip(y_true, y_pred):
        px = margin + int(np.clip(actual / 100.0, 0.0, 1.0) * plot_span)
        py = (size - margin) - int(np.clip(pred / 100.0, 0.0, 1.0) * plot_span)
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(48, 107, 196))

    draw.text((margin + plot_span // 2 - 40, size - 30), "Actual Score (0-100)", fill=(40, 45, 55), font=font)
    draw.text((8, margin + plot_span // 2), "Pred", fill=(40, 45, 55), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def evaluate_and_report(
    training_result: dict[str, Any],
    report_json_path: Path = EVAL_REPORT_JSON,
    report_md_path: Path = EVAL_REPORT_MD,
    cm_plot_path: Path = CONFUSION_MATRIX_PLOT,
    fi_plot_path: Path = FEATURE_IMPORTANCE_PLOT,
    reg_plot_path: Path = REGRESSION_SCATTER_PLOT,
) -> dict[str, Any]:
    """Generate JSON/Markdown evaluation reports and PNG plots for classifier and regressor."""
    metadata = training_result["metadata"]
    cls_name = metadata["selected_classifier"]
    reg_name = metadata["selected_regressor"]
    best_cls_metrics = metadata["classifier_test_metrics"][cls_name]
    best_reg_metrics = metadata["regressor_test_metrics"][reg_name]
    feature_importances = metadata["feature_importances"]

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    lines = [
        "# LeetCode Profile Analysis — Model Evaluation Report",
        "",
        f"- **Selected Classifier:** `{cls_name}` (Test Accuracy: {best_cls_metrics['accuracy']:.4f}, Macro-F1: {best_cls_metrics['macro_f1']:.4f})",
        f"- **Selected Regressor:** `{reg_name}` (Test RMSE: {best_reg_metrics['rmse']:.4f}, MAE: {best_reg_metrics['mae']:.4f}, R²: {best_reg_metrics['r2_score']:.4f})",
        f"- **Dataset Split:** {metadata['n_samples_total']} total ({metadata['n_samples_train']} train, {metadata['n_samples_test']} test, {metadata['cv_folds']}-fold CV)",
        "",
        "## Classifier Comparison (5-Fold CV & Test Set)",
        "",
        "| Model | CV Accuracy | CV Macro-F1 | Test Accuracy | Test Macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model_name, test_m in metadata["classifier_test_metrics"].items():
        cv_m = metadata["classifier_cv_metrics"][model_name]
        lines.append(
            f"| {model_name} | {cv_m['cv_accuracy_mean']:.4f} | {cv_m['cv_macro_f1_mean']:.4f} "
            f"| {test_m['accuracy']:.4f} | {test_m['macro_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Regressor Comparison (5-Fold CV & Test Set)",
            "",
            "| Model | CV RMSE | CV R² | Test RMSE | Test MAE | Test R² |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name, test_m in metadata["regressor_test_metrics"].items():
        cv_m = metadata["regressor_cv_metrics"][model_name]
        lines.append(
            f"| {model_name} | {cv_m['cv_rmse_mean']:.4f} | {cv_m['cv_r2_mean']:.4f} "
            f"| {test_m['rmse']:.4f} | {test_m['mae']:.4f} | {test_m['r2_score']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Per-Class Performance ({cls_name})",
            "",
            "| Readiness Level | Precision | Recall | F1-Score | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for lbl, stats in best_cls_metrics["per_class"].items():
        lines.append(
            f"| {lbl} | {stats['precision']:.4f} | {stats['recall']:.4f} | "
            f"{stats['f1_score']:.4f} | {stats['support']} |"
        )

    lines.extend(
        [
            "",
            "## Top 10 Feature Importances",
            "",
            "| Feature | Importance |",
            "| --- | ---: |",
        ]
    )
    for feat, imp in list(feature_importances.items())[:10]:
        lines.append(f"| `{feat}` | {imp:.4f} |")

    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _plot_confusion_matrix(
        best_cls_metrics["confusion_matrix"],
        best_cls_metrics["labels"],
        cm_plot_path,
    )
    _plot_feature_importance(feature_importances, fi_plot_path)
    _plot_regression_scatter(
        training_result["y_score_test"],
        training_result["y_score_pred_best"],
        reg_plot_path,
    )

    return {
        "classifier": best_cls_metrics,
        "regressor": best_reg_metrics,
    }
