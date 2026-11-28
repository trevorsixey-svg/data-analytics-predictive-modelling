"""Adjusted logistic regression for explanatory analysis with robust uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.data import TARGET

# Explanatory variables of substantive interest.
EXPLANATORY_TERMS = [
    "C(contract_type, Treatment(reference='Annual'))",
    "payment_failures_90d",
    "late_payments_6m",
    "support_tickets_90d",
    "complaints_90d",
    "usage_change_pct",
    "C(autopay, Treatment(reference='Yes'))",
]
# Prespecified controls reduce confounding from customer mix and account exposure.
CONTROL_TERMS = [
    "tenure_months",
    "monthly_charges",
    "discount_pct",
    "C(customer_segment)",
    "C(acquisition_channel)",
    "C(region)",
    "C(age_band)",
]
FORMULA = f"{TARGET} ~ " + " + ".join(EXPLANATORY_TERMS + CONTROL_TERMS)


def fit_adjusted_logit(training: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Fit a binomial GLM with HC3 heteroskedasticity-robust covariance.

    The coefficient table reports adjusted odds ratios. Associations are not
    interpreted as causal effects, even though controls are included.
    """
    model = smf.glm(
        formula=FORMULA,
        data=training,
        family=sm.families.Binomial(),
    )
    result = model.fit(cov_type="HC3", maxiter=200)
    ci = result.conf_int()
    table = pd.DataFrame(
        {
            "term": result.params.index,
            "coefficient_log_odds": result.params.values,
            "robust_std_error": result.bse.values,
            "odds_ratio": np.exp(result.params.values),
            "ci_lower_odds_ratio": np.exp(ci[0].values),
            "ci_upper_odds_ratio": np.exp(ci[1].values),
            "p_value": result.pvalues.values,
        }
    )
    table["significance"] = pd.cut(
        table["p_value"],
        bins=[-1, 0.001, 0.01, 0.05, 1],
        labels=["***", "**", "*", "ns"],
    ).astype(str)
    table["term_type"] = table["term"].apply(
        lambda term: "Model intercept"
        if term == "Intercept"
        else (
            "Control"
            if any(
                token in term
                for token in [
                    "tenure_months", "monthly_charges", "discount_pct", "customer_segment",
                    "acquisition_channel", "region", "age_band"
                ]
            )
            else "Explanatory variable"
        )
    )
    table = table.sort_values(["term_type", "p_value"]).reset_index(drop=True)
    return table, result.summary().as_text()
