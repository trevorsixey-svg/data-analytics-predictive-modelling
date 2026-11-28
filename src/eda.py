"""Exploratory summaries and publication-ready charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import NUMERIC_FEATURES, TARGET

sns.set_theme(context="notebook", style="whitegrid", font_scale=0.95)


def create_eda_outputs(frame: pd.DataFrame, output_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Create summary tables and charts from the complete synthetic dataset."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = frame.copy()
    data["snapshot_month"] = pd.to_datetime(data["snapshot_date"]).dt.to_period("M").astype(str)

    missing = data.isna().sum().rename("missing_count").to_frame()
    missing["missing_pct"] = missing["missing_count"] / len(data) * 100
    numeric = data[NUMERIC_FEATURES + [TARGET]].describe().T
    churn_by_contract = (
        data.groupby("contract_type", observed=True)[TARGET]
        .agg(customers="count", churn_rate="mean")
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    churn_by_segment = (
        data.groupby("customer_segment", observed=True)[TARGET]
        .agg(customers="count", churn_rate="mean")
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    monthly = (
        data.groupby("snapshot_month", observed=True)[TARGET]
        .agg(customers="count", churn_rate="mean")
        .reset_index()
    )

    missing.to_csv(output / "data_quality.csv")
    numeric.to_csv(output / "descriptive_statistics.csv")
    churn_by_contract.to_csv(output / "churn_by_contract.csv", index=False)
    churn_by_segment.to_csv(output / "churn_by_segment.csv", index=False)
    monthly.to_csv(output / "monthly_churn_trend.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.barplot(data=churn_by_contract, x="contract_type", y="churn_rate", ax=ax, color="#315b91")
    ax.set(title="Observed churn rate by contract type", xlabel="Contract type", ylabel="Churn within 90 days")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    fig.tight_layout()
    fig.savefig(output / "churn_by_contract.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(monthly["snapshot_month"], monthly["churn_rate"], marker="o", linewidth=2, color="#16877f")
    ax.set(title="Monthly observed churn rate", xlabel="Snapshot month", ylabel="Churn within 90 days")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.tick_params(axis="x", rotation=55)
    fig.tight_layout()
    fig.savefig(output / "monthly_churn_trend.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    corr = data[NUMERIC_FEATURES + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax, square=True)
    ax.set_title("Numeric feature correlation matrix")
    fig.tight_layout()
    fig.savefig(output / "correlation_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "data_quality": missing,
        "descriptive_statistics": numeric,
        "churn_by_contract": churn_by_contract,
        "churn_by_segment": churn_by_segment,
        "monthly_churn_trend": monthly,
    }
