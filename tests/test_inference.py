from src.data import generate_synthetic_data
from src.inference import CONTROL_TERMS, EXPLANATORY_TERMS, FORMULA, fit_adjusted_logit


def test_inference_formula_contains_explanatory_variables_and_controls():
    assert all(term in FORMULA for term in EXPLANATORY_TERMS)
    assert all(term in FORMULA for term in CONTROL_TERMS)
    assert "C(region)" in FORMULA
    assert "C(acquisition_channel)" in FORMULA


def test_adjusted_logit_returns_odds_ratios_and_robust_standard_errors():
    frame = generate_synthetic_data(1600, seed=22)
    table, summary = fit_adjusted_logit(frame)
    assert {"odds_ratio", "robust_std_error", "ci_lower_odds_ratio", "ci_upper_odds_ratio", "p_value", "term_type"}.issubset(table.columns)
    assert (table["odds_ratio"] > 0).all()
    assert "Generalized Linear Model" in summary
    assert set(table["term_type"].unique()).issubset({"Control", "Explanatory variable", "Model intercept"})
