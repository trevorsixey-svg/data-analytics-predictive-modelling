"""Predictive model evaluation visualisations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def create_model_plots(
    y_true: pd.Series,
    predictions: pd.DataFrame,
    comparison: pd.DataFrame,
    importance: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Save ROC, precision-recall, calibration and feature-importance charts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_columns = [
        ("Logistic Regression", "logistic_regression_probability"),
        ("Random Forest", "random_forest_probability"),
        ("Gradient Boosting", "gradient_boosting_probability"),
    ]

    # Curves use test probabilities for transparent final holdout reporting.
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label, column in model_columns:
        if column in predictions:
            RocCurveDisplay.from_predictions(y_true, predictions[column], name=label, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_title("Receiver operating characteristic — temporal test set")
    fig.tight_layout()
    fig.savefig(output / "roc_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label, column in model_columns:
        if column in predictions:
            PrecisionRecallDisplay.from_predictions(y_true, predictions[column], name=label, ax=ax)
    ax.set_title("Precision–recall curves — temporal test set")
    fig.tight_layout()
    fig.savefig(output / "precision_recall_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label, column in model_columns:
        if column in predictions:
            observed, predicted = calibration_curve(
                y_true, predictions[column], n_bins=10, strategy="quantile"
            )
            ax.plot(predicted, observed, marker="o", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    ax.set(
        title="Probability calibration — temporal test set",
        xlabel="Mean predicted probability",
        ylabel="Observed event rate",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "calibration_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    top = importance.head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#16877f", alpha=0.9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title="Permutation importance on validation data", xlabel="Decrease in average precision when permuted", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(output / "permutation_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    display = comparison.sort_values("test_pr_auc", ascending=True)
    ax.barh(display["model"], display["test_pr_auc"], color="#315b91")
    ax.set(title="Predictive model comparison — temporal test set", xlabel="Average precision (PR-AUC)", ylabel="Model")
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
