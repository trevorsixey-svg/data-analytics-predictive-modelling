import numpy as np
import pytest
from sklearn.metrics import recall_score

from src.data import generate_synthetic_data
from src.modeling import calculate_metrics, choose_threshold, subgroup_performance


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
