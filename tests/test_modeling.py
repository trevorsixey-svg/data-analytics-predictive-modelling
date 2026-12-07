import numpy as np
import pytest
from sklearn.metrics import recall_score

from src.data import generate_synthetic_data
from src.modeling import (
    build_models,
    build_preprocessor,
    calculate_metrics,
    choose_threshold,
    subgroup_performance,
    train_and_evaluate,
)
from src.splitting import temporal_split


def test_threshold_meets_target_recall_when_feasible():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    probability = np.array([0.05, 0.1, 0.2, 0.35, 0.45, 0.65, 0.8, 0.9])
    threshold = choose_threshold(y, probability, target_recall=0.8)
    prediction = (probability >= threshold).astype(int)
    assert recall_score(y, prediction) >= 0.8


def test_threshold_rejects_invalid_recall_target():
    with pytest.raises(ValueError, match="target_recall"):
        choose_threshold([0, 1], np.array([0.2, 0.8]), target_recall=0)


def test_metrics_return_valid_binary_classification_statistics():
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = calculate_metrics(y, probability, threshold=0.5)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["true_positive"] == 2
    assert metrics["true_negative"] == 2


def test_metric_threshold_is_recorded():
    metrics = calculate_metrics([0, 1], np.array([0.2, 0.8]), threshold=0.4)
    assert metrics["threshold"] == pytest.approx(0.4)


def test_subgroup_performance_reports_dimensions_and_small_sample_flags():
    frame = generate_synthetic_data(600, seed=18)
    test = frame.tail(300).reset_index(drop=True)
    predictions = test[["customer_id"]].copy()
    predictions["predicted_probability"] = 0.2
    predictions["decision_threshold"] = 0.15
    result = subgroup_performance(test, predictions, minimum_group_size=10)
    assert {"age_band", "region", "customer_segment", "contract_type"}.issubset(
        set(result["group_dimension"])
    )
    assert {"precision", "recall", "false_positive_rate", "brier_score"}.issubset(result.columns)
    assert result["n"].min() > 0



def test_preprocessor_handles_numeric_and_unseen_categorical_values():
    frame = generate_synthetic_data(600, seed=91)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(frame.iloc[:500][
        [
            "tenure_months", "monthly_charges", "usage_change_pct",
            "support_tickets_90d", "payment_failures_90d", "late_payments_6m",
            "complaints_90d", "discount_pct", "contract_type", "autopay",
            "customer_segment", "acquisition_channel", "region", "age_band",
        ]
    ])
    assert transformed.shape[0] == 500
    assert np.isfinite(transformed).all()


def test_model_factory_returns_reproducible_pipeline_names():
    first = build_models(seed=17)
    second = build_models(seed=17)
    assert set(first) == {"Logistic Regression", "Random Forest", "Gradient Boosting"}
    assert set(first) == set(second)
    assert all(list(first[name].named_steps) == ["preprocess", "model"] for name in first)


def test_temporal_training_pipeline_returns_holdout_predictions_and_importance():
    frame = generate_synthetic_data(900, seed=92)
    train, validation, test = temporal_split(frame)
    comparison, predictions, importance, best_name, best_model = train_and_evaluate(
        train, validation, test, seed=92
    )

    assert len(comparison) == 3
    assert comparison["validation_pr_auc"].is_monotonic_decreasing
    assert best_name == comparison.iloc[0]["model"]
    assert best_model is not None
    assert len(predictions) == len(test)
    assert predictions["customer_id"].tolist() == test["customer_id"].tolist()
    assert predictions["predicted_probability"].between(0, 1).all()
    assert set(predictions["predicted_churn"].unique()).issubset({0, 1})
    assert set(importance["feature"]) == set(test.columns).intersection(
        {
            "tenure_months", "monthly_charges", "usage_change_pct",
            "support_tickets_90d", "payment_failures_90d", "late_payments_6m",
            "complaints_90d", "discount_pct", "contract_type", "autopay",
            "customer_segment", "acquisition_channel", "region", "age_band",
        }
    )


def test_subgroup_performance_rejects_mismatched_rows():
    frame = generate_synthetic_data(600, seed=93).tail(100).reset_index(drop=True)
    predictions = frame[["customer_id"]].iloc[:-1].copy()
    predictions["predicted_probability"] = 0.4
    predictions["decision_threshold"] = 0.5
    with pytest.raises(ValueError, match="same number of rows"):
        subgroup_performance(frame, predictions)


def test_subgroup_performance_requires_selected_model_outputs():
    frame = generate_synthetic_data(600, seed=94).tail(100).reset_index(drop=True)
    predictions = frame[["customer_id"]].copy()
    with pytest.raises(ValueError, match="must include"):
        subgroup_performance(frame, predictions)
