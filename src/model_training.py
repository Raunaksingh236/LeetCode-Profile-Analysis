"""Train classification and regression models with cross-validation for LeetCode readiness."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.config import (
    CV_FOLDS,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    RANDOM_SEED,
    READINESS_LEVELS,
    REGRESSOR_MODEL_FILE,
    TEST_SIZE,
)
from src.feature_engineering import get_feature_columns
from src.model_evaluation import (
    compute_classification_metrics,
    compute_regression_metrics,
)


@dataclass
class _TreeNode:
    """Internal node or leaf of a CART decision tree."""

    feature_idx: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: np.ndarray | float | None = None


class DecisionTreeClassifierNP:
    """CART Decision Tree classifier implemented with NumPy."""

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_split: int = 4,
        max_features: int | None = None,
        n_classes: int = 4,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.n_classes = n_classes
        self.rng = np.random.default_rng(seed)
        self.root: _TreeNode | None = None
        self.feature_importances_: np.ndarray | None = None

    def _gini(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y, minlength=self.n_classes)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs * probs))

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None, 0.0

        parent_gini = self._gini(y)
        if parent_gini == 0.0:
            return None, None, 0.0

        k = self.max_features or n_features
        feat_indices = self.rng.choice(n_features, size=min(k, n_features), replace=False)

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for feat in feat_indices:
            col = X[:, feat]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:
                continue

            if len(unique_vals) > 25:
                candidates = np.quantile(unique_vals, np.linspace(0.05, 0.95, 19))
            else:
                candidates = (unique_vals[:-1] + unique_vals[1:]) / 2.0

            for thresh in candidates:
                left_mask = col <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue

                weighted_gini = (n_left / n_samples) * self._gini(y[left_mask]) + (
                    n_right / n_samples
                ) * self._gini(y[~left_mask])
                gain = parent_gini - weighted_gini

                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(feat)
                    best_thresh = float(thresh)

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        counts = np.bincount(y, minlength=self.n_classes).astype(float)
        probs = counts / max(counts.sum(), 1.0)

        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return _TreeNode(value=probs)

        feat, thresh, gain = self._best_split(X, y)
        if feat is None or thresh is None or gain <= 1e-7:
            return _TreeNode(value=probs)

        if self.feature_importances_ is not None:
            self.feature_importances_[feat] += gain * len(y)

        left_mask = X[:, feat] <= thresh
        return _TreeNode(
            feature_idx=feat,
            threshold=thresh,
            left=self._build(X[left_mask], y[left_mask], depth + 1),
            right=self._build(X[~left_mask], y[~left_mask], depth + 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifierNP:
        """Fit decision tree on numeric feature matrix X and integer labels y."""
        self.feature_importances_ = np.zeros(X.shape[1], dtype=float)
        self.root = self._build(X, y, depth=0)
        total_imp = self.feature_importances_.sum()
        if total_imp > 0:
            self.feature_importances_ /= total_imp
        return self

    def _predict_row(self, row: np.ndarray, node: _TreeNode) -> np.ndarray:
        while node.value is None:
            if row[node.feature_idx] <= node.threshold:  # type: ignore[index, operator]
                node = node.left  # type: ignore[assignment]
            else:
                node = node.right  # type: ignore[assignment]
        return np.asarray(node.value, dtype=float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for each sample in X."""
        if self.root is None:
            raise RuntimeError("Tree has not been fitted yet.")
        return np.vstack([self._predict_row(row, self.root) for row in X])


class RandomForestClassifierNP:
    """Bagged ensemble of CART classification trees implemented in pure NumPy."""

    def __init__(
        self,
        n_estimators: int = 40,
        max_depth: int = 8,
        min_samples_split: int = 4,
        classes: tuple[str, ...] = READINESS_LEVELS,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.classes = list(classes)
        self.seed = seed
        self.trees: list[DecisionTreeClassifierNP] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y_labels: np.ndarray) -> RandomForestClassifierNP:
        """Train bootstrap-aggregated classification trees."""
        label_to_idx = {label: idx for idx, label in enumerate(self.classes)}
        y = np.array([label_to_idx[str(lbl)] for lbl in y_labels], dtype=int)
        n_samples, n_features = X.shape
        max_features = max(1, int(np.sqrt(n_features)))

        rng = np.random.default_rng(self.seed)
        self.trees = []
        importances = np.zeros(n_features, dtype=float)

        for i in range(self.n_estimators):
            sample_idx = rng.integers(0, n_samples, size=n_samples)
            tree = DecisionTreeClassifierNP(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features,
                n_classes=len(self.classes),
                seed=self.seed + i + 1,
            )
            tree.fit(X[sample_idx], y[sample_idx])
            self.trees.append(tree)
            if tree.feature_importances_ is not None:
                importances += tree.feature_importances_

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average predicted class probabilities across all trees."""
        if not self.trees:
            raise RuntimeError("RandomForestClassifierNP is not fitted.")
        return np.mean([tree.predict_proba(X) for tree in self.trees], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict readiness tier labels for samples in X."""
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=1)
        return np.array([self.classes[i] for i in indices])


class MultinomialLogisticRegressionNP:
    """Standardized L2-regularized multinomial logistic regression classifier."""

    def __init__(
        self,
        lr: float = 0.15,
        epochs: int = 800,
        l2_reg: float = 0.01,
        classes: tuple[str, ...] = READINESS_LEVELS,
    ) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2_reg = l2_reg
        self.classes = list(classes)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: np.ndarray | None = None

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y_labels: np.ndarray) -> MultinomialLogisticRegressionNP:
        """Fit standardized softmax classifier using batch gradient descent."""
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        X_scaled = (X - self.mean_) / self.std_

        label_to_idx = {label: idx for idx, label in enumerate(self.classes)}
        y_idx = np.array([label_to_idx[str(lbl)] for lbl in y_labels], dtype=int)
        n_samples, n_features = X_scaled.shape
        n_classes = len(self.classes)

        y_onehot = np.zeros((n_samples, n_classes), dtype=float)
        y_onehot[np.arange(n_samples), y_idx] = 1.0

        self.weights_ = np.zeros((n_features, n_classes), dtype=float)
        self.bias_ = np.zeros(n_classes, dtype=float)

        for _ in range(self.epochs):
            logits = X_scaled @ self.weights_ + self.bias_
            probs = self._softmax(logits)
            error = (probs - y_onehot) / n_samples
            self.weights_ -= self.lr * (X_scaled.T @ error + self.l2_reg * self.weights_)
            self.bias_ -= self.lr * error.sum(axis=0)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for samples in X."""
        if self.weights_ is None or self.bias_ is None:
            raise RuntimeError("MultinomialLogisticRegressionNP is not fitted.")
        X_scaled = (X - self.mean_) / self.std_
        return self._softmax(X_scaled @ self.weights_ + self.bias_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict readiness tier labels for samples in X."""
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=1)
        return np.array([self.classes[i] for i in indices])


class DecisionTreeRegressorNP:
    """CART Decision Tree regressor minimizing MSE in pure NumPy."""

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_split: int = 5,
        max_features: int | None = None,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)
        self.root: _TreeNode | None = None
        self.feature_importances_: np.ndarray | None = None

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None, 0.0

        parent_var = float(np.var(y))
        if parent_var <= 1e-8:
            return None, None, 0.0

        k = self.max_features or n_features
        feat_indices = self.rng.choice(n_features, size=min(k, n_features), replace=False)

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for feat in feat_indices:
            col = X[:, feat]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:
                continue

            if len(unique_vals) > 25:
                candidates = np.quantile(unique_vals, np.linspace(0.05, 0.95, 19))
            else:
                candidates = (unique_vals[:-1] + unique_vals[1:]) / 2.0

            for thresh in candidates:
                left_mask = col <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue

                weighted_var = (n_left / n_samples) * float(np.var(y[left_mask])) + (
                    n_right / n_samples
                ) * float(np.var(y[~left_mask]))
                gain = parent_var - weighted_var
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(feat)
                    best_thresh = float(thresh)

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        leaf_val = float(np.mean(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return _TreeNode(value=leaf_val)

        feat, thresh, gain = self._best_split(X, y)
        if feat is None or thresh is None or gain <= 1e-7:
            return _TreeNode(value=leaf_val)

        if self.feature_importances_ is not None:
            self.feature_importances_[feat] += gain * len(y)

        left_mask = X[:, feat] <= thresh
        return _TreeNode(
            feature_idx=feat,
            threshold=thresh,
            left=self._build(X[left_mask], y[left_mask], depth + 1),
            right=self._build(X[~left_mask], y[~left_mask], depth + 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeRegressorNP:
        """Fit regression tree on feature matrix X and continuous targets y."""
        self.feature_importances_ = np.zeros(X.shape[1], dtype=float)
        self.root = self._build(X, y, depth=0)
        total_imp = self.feature_importances_.sum()
        if total_imp > 0:
            self.feature_importances_ /= total_imp
        return self

    def _predict_row(self, row: np.ndarray, node: _TreeNode) -> float:
        while node.value is None:
            if row[node.feature_idx] <= node.threshold:  # type: ignore[index, operator]
                node = node.left  # type: ignore[assignment]
            else:
                node = node.right  # type: ignore[assignment]
        return float(node.value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous values for samples in X."""
        if self.root is None:
            raise RuntimeError("Tree has not been fitted yet.")
        return np.array([self._predict_row(row, self.root) for row in X], dtype=float)


class RandomForestRegressorNP:
    """Bagged ensemble of CART regression trees in pure NumPy."""

    def __init__(
        self,
        n_estimators: int = 35,
        max_depth: int = 8,
        min_samples_split: int = 5,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.trees: list[DecisionTreeRegressorNP] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestRegressorNP:
        """Train bootstrap-aggregated regression trees."""
        n_samples, n_features = X.shape
        max_features = max(1, int(np.sqrt(n_features)))
        rng = np.random.default_rng(self.seed)
        self.trees = []
        importances = np.zeros(n_features, dtype=float)

        for i in range(self.n_estimators):
            sample_idx = rng.integers(0, n_samples, size=n_samples)
            tree = DecisionTreeRegressorNP(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features,
                seed=self.seed + i + 101,
            )
            tree.fit(X[sample_idx], y[sample_idx])
            self.trees.append(tree)
            if tree.feature_importances_ is not None:
                importances += tree.feature_importances_

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Average predicted readiness scores across all trees."""
        if not self.trees:
            raise RuntimeError("RandomForestRegressorNP is not fitted.")
        preds = np.mean([tree.predict(X) for tree in self.trees], axis=0)
        return np.clip(preds, 0.0, 100.0)


class RidgeRegressorNP:
    """Closed-form standardized L2-regularized linear regressor."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeRegressorNP:
        """Solve ridge regression in closed form on standardized features."""
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        X_scaled = (X - self.mean_) / self.std_

        self.bias_ = float(np.mean(y))
        y_centered = y - self.bias_
        n_features = X_scaled.shape[1]
        gram = X_scaled.T @ X_scaled + self.alpha * np.eye(n_features)
        self.weights_ = np.linalg.solve(gram, X_scaled.T @ y_centered)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict clipped readiness scores (0-100) for samples in X."""
        if self.weights_ is None:
            raise RuntimeError("RidgeRegressorNP is not fitted.")
        X_scaled = (X - self.mean_) / self.std_
        preds = X_scaled @ self.weights_ + self.bias_
        return np.clip(preds, 0.0, 100.0)


def stratified_train_test_split(
    X: np.ndarray,
    y_label: np.ndarray,
    y_score: np.ndarray,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split features, class labels, and numeric scores into stratified train/test sets."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []

    for label in np.unique(y_label):
        indices = np.where(y_label == label)[0]
        rng.shuffle(indices)
        n_test = max(1, int(round(len(indices) * test_size)))
        test_idx.extend(indices[:n_test].tolist())
        train_idx.extend(indices[n_test:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return (
        X[train_idx],
        X[test_idx],
        y_label[train_idx],
        y_label[test_idx],
        y_score[train_idx],
        y_score[test_idx],
    )


def _stratified_kfold_indices(
    y_label: np.ndarray,
    n_splits: int = CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]

    for label in np.unique(y_label):
        indices = np.where(y_label == label)[0]
        rng.shuffle(indices)
        for i, idx in enumerate(indices):
            folds[i % n_splits].append(int(idx))

    all_indices = np.arange(len(y_label))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f_idx in range(n_splits):
        val = np.array(folds[f_idx], dtype=int)
        train = np.setdiff1d(all_indices, val, assume_unique=False)
        splits.append((train, val))
    return splits


def _build_classifier_candidates() -> dict[str, Any]:
    return {
        "RandomForestClassifier": RandomForestClassifierNP(
            n_estimators=40,
            max_depth=8,
            min_samples_split=4,
            classes=READINESS_LEVELS,
            seed=RANDOM_SEED,
        ),
        "MultinomialLogisticRegression": MultinomialLogisticRegressionNP(
            lr=0.15,
            epochs=800,
            l2_reg=0.01,
            classes=READINESS_LEVELS,
        ),
    }


def _build_regressor_candidates() -> dict[str, Any]:
    return {
        "RandomForestRegressor": RandomForestRegressorNP(
            n_estimators=35,
            max_depth=8,
            min_samples_split=5,
            seed=RANDOM_SEED,
        ),
        "RidgeRegressor": RidgeRegressorNP(alpha=1.0),
    }


def train_and_select_model(
    df: pd.DataFrame,
    model_path: Path = MODEL_FILE,
    regressor_path: Path = REGRESSOR_MODEL_FILE,
    metadata_path: Path = MODEL_METADATA_FILE,
) -> dict[str, Any]:
    """Cross-validate and train classifier + regressor models, saving the best artifacts."""
    feature_cols = get_feature_columns()
    X = df[feature_cols].to_numpy(dtype=float)
    y_label = df["readiness_level"].to_numpy(dtype=str)
    y_score = df["readiness_score"].to_numpy(dtype=float)

    (
        X_train,
        X_test,
        y_label_train,
        y_label_test,
        y_score_train,
        y_score_test,
    ) = stratified_train_test_split(X, y_label, y_score)

    cv_splits = _stratified_kfold_indices(y_label_train, n_splits=CV_FOLDS, seed=RANDOM_SEED)

    # 1. Classification: 5-fold CV + test evaluation
    classifier_cv_metrics: dict[str, dict[str, float]] = {}
    classifier_test_metrics: dict[str, dict[str, Any]] = {}
    best_cls_name = ""
    best_cls_model: Any = None
    best_macro_f1 = -1.0

    for name in _build_classifier_candidates():
        cv_accs: list[float] = []
        cv_f1s: list[float] = []
        for tr_idx, val_idx in cv_splits:
            fold_model = _build_classifier_candidates()[name]
            fold_model.fit(X_train[tr_idx], y_label_train[tr_idx])
            val_pred = fold_model.predict(X_train[val_idx])
            m = compute_classification_metrics(
                y_label_train[val_idx], val_pred, labels=list(READINESS_LEVELS)
            )
            cv_accs.append(m["accuracy"])
            cv_f1s.append(m["macro_f1"])

        classifier_cv_metrics[name] = {
            "cv_accuracy_mean": round(float(np.mean(cv_accs)), 4),
            "cv_macro_f1_mean": round(float(np.mean(cv_f1s)), 4),
        }

        final_cls = _build_classifier_candidates()[name]
        final_cls.fit(X_train, y_label_train)
        y_pred_test = final_cls.predict(X_test)
        test_m = compute_classification_metrics(
            y_label_test, y_pred_test, labels=list(READINESS_LEVELS)
        )
        classifier_test_metrics[name] = test_m

        if test_m["macro_f1"] > best_macro_f1:
            best_macro_f1 = test_m["macro_f1"]
            best_cls_name = name
            best_cls_model = final_cls

    # 2. Regression: 5-fold CV + test evaluation
    regressor_cv_metrics: dict[str, dict[str, float]] = {}
    regressor_test_metrics: dict[str, dict[str, float]] = {}
    best_reg_name = ""
    best_reg_model: Any = None
    best_rmse = float("inf")

    for name in _build_regressor_candidates():
        cv_rmses: list[float] = []
        cv_r2s: list[float] = []
        for tr_idx, val_idx in cv_splits:
            fold_reg = _build_regressor_candidates()[name]
            fold_reg.fit(X_train[tr_idx], y_score_train[tr_idx])
            val_pred = fold_reg.predict(X_train[val_idx])
            m = compute_regression_metrics(y_score_train[val_idx], val_pred)
            cv_rmses.append(m["rmse"])
            cv_r2s.append(m["r2_score"])

        regressor_cv_metrics[name] = {
            "cv_rmse_mean": round(float(np.mean(cv_rmses)), 4),
            "cv_r2_mean": round(float(np.mean(cv_r2s)), 4),
        }

        final_reg = _build_regressor_candidates()[name]
        final_reg.fit(X_train, y_score_train)
        y_score_pred = final_reg.predict(X_test)
        test_m = compute_regression_metrics(y_score_test, y_score_pred)
        regressor_test_metrics[name] = test_m

        if test_m["rmse"] < best_rmse:
            best_rmse = test_m["rmse"]
            best_reg_name = name
            best_reg_model = final_reg

    # Feature importances from tree-based model or linear weights
    if hasattr(best_cls_model, "feature_importances_") and best_cls_model.feature_importances_ is not None:
        importances = best_cls_model.feature_importances_
    elif hasattr(best_reg_model, "feature_importances_") and best_reg_model.feature_importances_ is not None:
        importances = best_reg_model.feature_importances_
    elif hasattr(best_cls_model, "weights_") and best_cls_model.weights_ is not None:
        raw_imp = np.mean(np.abs(best_cls_model.weights_), axis=1)
        importances = raw_imp / max(raw_imp.sum(), 1e-8)
    else:
        importances = np.ones(len(feature_cols), dtype=float) / len(feature_cols)

    feature_importance_map = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(feature_cols, importances), key=lambda pair: pair[1], reverse=True
        )
    }

    cls_artifact = {
        "model_name": best_cls_name,
        "task": "classification",
        "model": best_cls_model,
        "feature_columns": feature_cols,
        "classes": list(READINESS_LEVELS),
        "feature_importances": feature_importance_map,
    }
    reg_artifact = {
        "model_name": best_reg_name,
        "task": "regression",
        "model": best_reg_model,
        "feature_columns": feature_cols,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(cls_artifact, f)

    regressor_path.parent.mkdir(parents=True, exist_ok=True)
    with open(regressor_path, "wb") as f:
        pickle.dump(reg_artifact, f)

    metadata = {
        "selected_classifier": best_cls_name,
        "selected_regressor": best_reg_name,
        "cv_folds": CV_FOLDS,
        "n_samples_total": int(len(df)),
        "n_samples_train": int(len(X_train)),
        "n_samples_test": int(len(X_test)),
        "feature_columns": feature_cols,
        "classes": list(READINESS_LEVELS),
        "classifier_cv_metrics": classifier_cv_metrics,
        "classifier_test_metrics": classifier_test_metrics,
        "regressor_cv_metrics": regressor_cv_metrics,
        "regressor_test_metrics": regressor_test_metrics,
        "feature_importances": feature_importance_map,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "classifier_artifact": cls_artifact,
        "regressor_artifact": reg_artifact,
        "metadata": metadata,
        "X_test": X_test,
        "y_label_test": y_label_test,
        "y_score_test": y_score_test,
        "y_label_pred_best": best_cls_model.predict(X_test),
        "y_score_pred_best": best_reg_model.predict(X_test),
    }
