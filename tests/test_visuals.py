import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src.data import TARGET, generate_synthetic_data
from src.visuals import create_model_plots


def test_model_visuals_generate_all_expected_plots(tmp_path):
    frame = generate_synthetic_data(600, seed=31)
    rng = np.random.default_rng(31)
    y_true = frame[TARGET].reset_index(drop=True)
    predictions = pd.DataFrame(
        {
            "logistic_regression_probability": rng.uniform(0.02, 0.98, len(frame)),
            "random_forest_probability": rng.uniform(0.02, 0.98, len(frame)),
            "gradient_boosting_probability": rng.uniform(0.02, 0.98, len(frame)),
        }
    )
    comparison = pd.DataFrame(
        {
            "model": ["Logistic Regression", "Random Forest", "Gradient Boosting"],
            "test_pr_auc": [0.42, 0.51, 0.48],
        }
    )
    importance = pd.DataFrame(
        {
            "feature": ["tenure_months", "monthly_charges", "support_tickets"],
            "importance_mean": [0.08, 0.04, 0.02],
            "importance_std": [0.01, 0.008, 0.005],
        }
    )

    create_model_plots(y_true, predictions, comparison, importance, tmp_path)

    expected_files = [
        "roc_curves.png",
        "precision_recall_curves.png",
        "calibration_curves.png",
        "permutation_importance.png",
        "model_comparison.png",
    ]
    assert all((tmp_path / filename).is_file() for filename in expected_files)
    assert all((tmp_path / filename).stat().st_size > 0 for filename in expected_files)
