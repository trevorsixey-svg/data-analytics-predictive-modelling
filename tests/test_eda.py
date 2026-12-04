import matplotlib
import pandas as pd

from src.data import generate_synthetic_data
from src.eda import create_eda_outputs

matplotlib.use("Agg")


def test_eda_generates_summary_tables_and_visualisations(tmp_path):
    frame = generate_synthetic_data(600, seed=23)

    outputs = create_eda_outputs(frame, tmp_path)

    assert {
        "data_quality",
        "descriptive_statistics",
        "churn_by_contract",
        "churn_by_segment",
        "monthly_churn_trend",
    } == set(outputs)
    assert outputs["data_quality"]["missing_count"].sum() == 0
    assert set(outputs["churn_by_contract"].columns) == {
        "contract_type",
        "customers",
        "churn_rate",
    }

    expected_files = [
        "data_quality.csv",
        "descriptive_statistics.csv",
        "churn_by_contract.csv",
        "churn_by_segment.csv",
        "monthly_churn_trend.csv",
        "churn_by_contract.png",
        "monthly_churn_trend.png",
        "correlation_matrix.png",
    ]
    assert all((tmp_path / filename).is_file() for filename in expected_files)


def test_eda_monthly_summary_uses_month_periods(tmp_path):
    frame = generate_synthetic_data(600, seed=24)
    outputs = create_eda_outputs(frame, tmp_path)

    months = outputs["monthly_churn_trend"]["snapshot_month"]
    assert months.notna().all()
    assert months.is_monotonic_increasing
