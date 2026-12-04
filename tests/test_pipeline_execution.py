import json

import pandas as pd

import src.run_pipeline as pipeline_module


def test_pipeline_orchestrates_stages_and_writes_auditable_outputs(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "customer_id": [f"C{i:03d}" for i in range(12)],
            "snapshot_date": pd.date_range("2025-01-01", periods=12, freq="D"),
            "churn_90d": [0, 1] * 6,
        }
    )
    train, validation, test = frame.iloc[:6], frame.iloc[6:9], frame.iloc[9:]
    inference = pd.DataFrame(
        [
            {
                "term_type": "Explanatory variable",
                "term": "payment_failures_90d",
                "p_value": 0.01,
                "odds_ratio": 1.4,
                "ci_lower_odds_ratio": 1.1,
                "ci_upper_odds_ratio": 1.8,
            }
        ]
    )
    comparison = pd.DataFrame(
        [
            {
                "model": "Logistic Regression",
                "validation_pr_auc": 0.65,
                "test_pr_auc": 0.60,
                "test_roc_auc": 0.70,
                "test_recall": 0.75,
                "test_precision": 0.55,
                "test_f1": 0.63,
                "test_brier_score": 0.19,
                "decision_threshold": 0.5,
            }
        ]
    )
    predictions = test[["customer_id", "snapshot_date", "churn_90d"]].copy()
    predictions["selected_model"] = "Logistic Regression"
    importance = pd.DataFrame(
        [{"feature": "tenure_months", "importance_mean": 0.08, "importance_std": 0.01}]
    )
    fairness = pd.DataFrame(
        [{"group_dimension": "region", "group": "north", "n": 3, "precision": 0.5}]
    )

    monkeypatch.setattr(pipeline_module, "DATA_PATH", tmp_path / "data" / "sample.csv")
    monkeypatch.setattr(pipeline_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(pipeline_module, "generate_synthetic_data", lambda **_: frame.copy())
    monkeypatch.setattr(pipeline_module, "create_eda_outputs", lambda *_: {})
    monkeypatch.setattr(pipeline_module, "temporal_split", lambda _: (train, validation, test))
    monkeypatch.setattr(pipeline_module, "fit_adjusted_logit", lambda _: (inference, "summary"))
    monkeypatch.setattr(
        pipeline_module,
        "train_and_evaluate",
        lambda *_args, **_kwargs: (
            comparison,
            predictions,
            importance,
            "Logistic Regression",
            object(),
        ),
    )
    monkeypatch.setattr(pipeline_module, "subgroup_performance", lambda *_: fairness)
    monkeypatch.setattr(pipeline_module, "create_model_plots", lambda *_: None)

    result = pipeline_module.run_pipeline(n_customers=12, seed=7, force_generate=True)

    assert result["n_customers"] == 12
    assert result["best_model_selected_on_validation_pr_auc"] == "Logistic Regression"
    assert (tmp_path / "data" / "sample.csv").is_file()
    assert (tmp_path / "outputs" / "analysis_report.md").is_file()
    assert (tmp_path / "outputs" / "test_predictions.csv.gz").is_file()
    saved_summary = json.loads((tmp_path / "outputs" / "run_summary.json").read_text())
    assert saved_summary["seed"] == 7
