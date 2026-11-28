from pathlib import Path


def test_pipeline_output_contract_is_documented():
    root = Path(__file__).resolve().parents[1]
    expected = [
        "outputs/run_summary.json",
        "outputs/analysis_report.md",
        "outputs/model_comparison.csv",
        "outputs/adjusted_logistic_regression.csv",
        "outputs/test_predictions.csv.gz",
        "outputs/permutation_importance.csv",
        "outputs/subgroup_performance.csv",
    ]
    # The project pipeline generates these artefacts; the test checks its source contract.
    pipeline = (root / "src" / "run_pipeline.py").read_text(encoding="utf-8")
    assert "model_comparison.csv" in pipeline
    assert "adjusted_logistic_regression.csv" in pipeline
    assert "test_predictions.csv" in pipeline
    assert "test_predictions.csv.gz" in pipeline
    assert "subgroup_performance.csv" in pipeline
    assert "create_model_plots" in pipeline
    assert all((root / path).exists() for path in expected)
