"""Reproducible synthetic subscription-customer data generation and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "churn_90d"
DATE_COLUMN = "snapshot_date"
ID_COLUMN = "customer_id"
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "usage_change_pct",
    "support_tickets_90d",
    "payment_failures_90d",
    "late_payments_6m",
    "complaints_90d",
    "discount_pct",
]
CATEGORICAL_FEATURES = [
    "contract_type",
    "autopay",
    "customer_segment",
    "acquisition_channel",
    "region",
    "age_band",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = [ID_COLUMN, DATE_COLUMN, *FEATURES, TARGET]


def generate_synthetic_data(n_customers: int = 8_000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic, realistic synthetic churn dataset.

    Each row is a customer snapshot. Features are measured on the snapshot date;
    churn_90d indicates whether the customer churns in the following 90 days.
    No post-outcome variables are generated or included.
    """
    if n_customers < 500:
        raise ValueError("n_customers must be at least 500 for meaningful temporal splits.")

    rng = np.random.default_rng(seed)
    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    snapshot_date = rng.choice(months.to_numpy(), size=n_customers, replace=True)
    snapshot_date = pd.to_datetime(snapshot_date)

    tenure_months = rng.integers(1, 121, size=n_customers)
    contract_type = rng.choice(
        ["Month-to-month", "Annual", "Two-year"],
        size=n_customers,
        p=[0.56, 0.29, 0.15],
    )
    customer_segment = rng.choice(
        ["Consumer", "Small business", "Enterprise"],
        size=n_customers,
        p=[0.68, 0.25, 0.07],
    )
    acquisition_channel = rng.choice(
        ["Online", "Retail", "Partner", "Direct sales"],
        size=n_customers,
        p=[0.43, 0.24, 0.18, 0.15],
    )
    region = rng.choice(
        ["Northeast", "Midwest", "South", "West"],
        size=n_customers,
        p=[0.21, 0.23, 0.32, 0.24],
    )
    age_band = rng.choice(
        ["18-29", "30-44", "45-59", "60+"],
        size=n_customers,
        p=[0.19, 0.36, 0.29, 0.16],
    )
    autopay = rng.choice(["Yes", "No"], size=n_customers, p=[0.64, 0.36])

    segment_charge = pd.Series(customer_segment).map(
        {"Consumer": 0.0, "Small business": 24.0, "Enterprise": 75.0}
    ).to_numpy()
    monthly_charges = np.clip(
        rng.normal(72 + segment_charge, 19, size=n_customers), 18, 240
    ).round(2)
    usage_change_pct = np.clip(rng.normal(-2.5, 18, size=n_customers), -80, 80).round(2)
    support_lambda = np.clip(0.65 + (usage_change_pct < -20) * 0.35, 0.2, 2.5)
    support_tickets_90d = rng.poisson(support_lambda).clip(0, 8)
    payment_failures_90d = rng.poisson(0.18, size=n_customers).clip(0, 4)
    late_payments_6m = rng.poisson(0.42, size=n_customers).clip(0, 6)
    complaints_90d = rng.poisson(0.12, size=n_customers).clip(0, 4)
    discount_pct = np.clip(rng.beta(1.7, 7.0, size=n_customers) * 55, 0, 55).round(1)

    month_to_month = (contract_type == "Month-to-month").astype(float)
    annual = (contract_type == "Annual").astype(float)
    no_autopay = (autopay == "No").astype(float)
    usage_decline = np.maximum(-usage_change_pct, 0) / 20
    enterprise = (customer_segment == "Enterprise").astype(float)

    # A known synthetic data-generating process, not a fitted or causal model.
    log_odds = (
        -2.55
        + 1.02 * month_to_month
        + 0.38 * annual
        + 0.78 * payment_failures_90d
        + 0.34 * late_payments_6m
        + 0.27 * support_tickets_90d
        + 0.42 * complaints_90d
        + 0.28 * usage_decline
        + 0.48 * no_autopay
        + 0.010 * (monthly_charges - 70)
        - 0.019 * tenure_months
        - 0.25 * enterprise
        + 0.005 * discount_pct
    )
    probability = 1 / (1 + np.exp(-log_odds))
    churn_90d = rng.binomial(1, probability, size=n_customers).astype(int)

    frame = pd.DataFrame(
        {
            ID_COLUMN: [f"CUST-{i:06d}" for i in range(1, n_customers + 1)],
            DATE_COLUMN: snapshot_date,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "usage_change_pct": usage_change_pct,
            "support_tickets_90d": support_tickets_90d,
            "payment_failures_90d": payment_failures_90d,
            "late_payments_6m": late_payments_6m,
            "complaints_90d": complaints_90d,
            "discount_pct": discount_pct,
            "contract_type": contract_type,
            "autopay": autopay,
            "customer_segment": customer_segment,
            "acquisition_channel": acquisition_channel,
            "region": region,
            "age_band": age_band,
            TARGET: churn_90d,
        }
    )
    return validate_dataset(frame)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the dataset schema, types, ranges and unique customer snapshots."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Dataset must be a non-empty pandas DataFrame.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data = frame[REQUIRED_COLUMNS].copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN], errors="coerce")
    if data[DATE_COLUMN].isna().any():
        raise ValueError("snapshot_date contains missing or invalid dates.")
    if data[ID_COLUMN].isna().any() or data[ID_COLUMN].duplicated().any():
        raise ValueError("customer_id must be present and unique in this snapshot dataset.")

    for column in NUMERIC_FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().any():
            raise ValueError(f"{column} contains missing or non-numeric values.")
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("churn_90d must contain only 0 and 1.")
    if (data["tenure_months"] < 1).any() or (data["tenure_months"] > 240).any():
        raise ValueError("tenure_months must be between 1 and 240.")
    if (data["monthly_charges"] <= 0).any():
        raise ValueError("monthly_charges must be greater than zero.")
    if not data["discount_pct"].between(0, 100).all():
        raise ValueError("discount_pct must be between 0 and 100.")
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].astype("string").fillna("Unknown")
    data[TARGET] = data[TARGET].astype(int)
    return data.sort_values(DATE_COLUMN).reset_index(drop=True)


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate a CSV dataset."""
    return validate_dataset(pd.read_csv(path, parse_dates=[DATE_COLUMN]))
