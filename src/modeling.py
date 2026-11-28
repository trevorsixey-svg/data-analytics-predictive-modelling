"""Temporal machine-learning model training, selection and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET


def build_preprocessor() -> ColumnTransformer:
    """Build a fitted-at-train-time preprocessing specification."""
    numeric = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models(seed: int = 42) -> dict[str, Pipeline]:
    """Return comparable preprocessing-plus-estimator pipelines."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                ("model", LogisticRegression(max_iter=2500, solver="lbfgs", random_state=seed)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        learning_rate=0.045,
                        max_depth=2,
                        min_samples_leaf=12,
                        subsample=0.85,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def choose_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    target_recall: float = 0.75,
) -> float:
    """Choose the validation threshold with highest F1 among thresholds meeting recall target."""
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in the interval (0, 1].")
    candidates = np.unique(np.concatenate(([0.05, 0.5, 0.95], probabilities)))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        recall = recall_score(y_true, predictions, zero_division=0)
        if recall >= target_recall:
            score = f1_score(y_true, predictions, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)
    return best_threshold


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Calculate threshold-free, thresholded and calibration metrics."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "threshold": float(threshold),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def train_and_evaluate(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, Pipeline]:
    """Train on the past, select on validation and evaluate once on the future test set."""
    models = build_models(seed=seed)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_validation, y_validation = validation[FEATURES], validation[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    rows = []
    test_predictions = test[["customer_id", "snapshot_date", TARGET]].copy()
    fitted_models: dict[str, Pipeline] = {}
    test_probabilities: dict[str, np.ndarray] = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        val_probability = pipeline.predict_proba(X_validation)[:, 1]
        test_probability = pipeline.predict_proba(X_test)[:, 1]
        threshold = choose_threshold(y_validation, val_probability, target_recall=0.75)
        test_probabilities[name] = test_probability
        validation_metrics = calculate_metrics(y_validation, val_probability, threshold)
        test_metrics = calculate_metrics(y_test, test_probability, threshold)
        rows.append(
            {
                "model": name,
                "validation_pr_auc": validation_metrics["pr_auc"],
                "validation_roc_auc": validation_metrics["roc_auc"],
                "validation_f1": validation_metrics["f1"],
                "validation_recall": validation_metrics["recall"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_specificity": test_metrics["specificity"],
                "test_brier_score": test_metrics["brier_score"],
                "decision_threshold": threshold,
                "test_true_positive": test_metrics["true_positive"],
                "test_false_positive": test_metrics["false_positive"],
                "test_true_negative": test_metrics["true_negative"],
                "test_false_negative": test_metrics["false_negative"],
            }
        )
        test_predictions[f"{name.lower().replace(' ', '_')}_probability"] = test_probability
        test_predictions[f"{name.lower().replace(' ', '_')}_prediction"] = (
            test_probability >= threshold
        ).astype(int)

    comparison = pd.DataFrame(rows).sort_values(
        "validation_pr_auc", ascending=False
    ).reset_index(drop=True)
    best_name = str(comparison.loc[0, "model"])
    best_model = fitted_models[best_name]
    best_threshold = float(comparison.loc[0, "decision_threshold"])
    best_probability = test_probabilities[best_name]
    test_predictions["selected_model"] = best_name
    test_predictions["predicted_probability"] = best_probability
    test_predictions["predicted_churn"] = (best_probability >= best_threshold).astype(int)
    test_predictions["decision_threshold"] = best_threshold

    # Permutation importance is calculated on validation data, not the final test set.
    importance = permutation_importance(
        best_model,
        X_validation,
        y_validation,
        scoring="average_precision",
        n_repeats=8,
        random_state=seed,
        n_jobs=-1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return comparison, test_predictions, importance_frame, best_name, best_model


def subgroup_performance(
    test_frame: pd.DataFrame,
    test_predictions: pd.DataFrame,
    group_columns: tuple[str, ...] = (
        "age_band",
        "region",
        "customer_segment",
        "contract_type",
    ),
    minimum_group_size: int = 30,
) -> pd.DataFrame:
    """Produce subgroup screening metrics for the selected model on the test set.

    These descriptive metrics can highlight differences requiring investigation;
    they do not constitute a legal or statistical fairness certification.
    """
    source = test_frame.reset_index(drop=True)
    predictions = test_predictions.reset_index(drop=True)
    if len(source) != len(predictions):
        raise ValueError("test_frame and test_predictions must have the same number of rows.")
    if "predicted_probability" not in predictions or "decision_threshold" not in predictions:
        raise ValueError("Predictions must include predicted_probability and decision_threshold.")

    rows: list[dict[str, object]] = []
    for dimension in group_columns:
        if dimension not in source:
            continue
        for group_value, indices in source.groupby(dimension, dropna=False).groups.items():
            index = list(indices)
            y_true = source.loc[index, TARGET].to_numpy(dtype=int)
            probability = predictions.loc[index, "predicted_probability"].to_numpy(dtype=float)
            threshold = float(predictions.loc[index, "decision_threshold"].iloc[0])
            predicted = (probability >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
            rows.append(
                {
                    "group_dimension": dimension,
                    "group": str(group_value),
                    "n": len(index),
                    "actual_churn_rate": float(y_true.mean()),
                    "predicted_positive_rate": float(predicted.mean()),
                    "precision": float(precision_score(y_true, predicted, zero_division=0)),
                    "recall": float(recall_score(y_true, predicted, zero_division=0)),
                    "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else np.nan,
                    "brier_score": float(brier_score_loss(y_true, probability)),
                    "small_sample_warning": len(index) < minimum_group_size,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["group_dimension", "group"], ascending=True
    ).reset_index(drop=True)
