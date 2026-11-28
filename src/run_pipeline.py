"""Run the full reproducible analytics, inference and predictive modelling pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data import TARGET, generate_synthetic_data, load_dataset
from src.eda import create_eda_outputs
from src.inference import fit_adjusted_logit
from src.modeling import subgroup_performance, train_and_evaluate
from src.splitting import temporal_split
from src.visuals import create_model_plots

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customer_churn_synthetic.csv"
OUTPUT_DIR = ROOT / "outputs"


def run_pipeline(n_customers: int = 8_000, seed: int = 42, force_generate: bool = True) -> dict:
    """Execute all project stages and return the main run metadata."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if force_generate or not DATA_PATH.exists():
        data = generate_synthetic_data(n_customers=n_customers, seed=seed)
        data.to_csv(DATA_PATH, index=False)
    else:
        data = load_dataset(DATA_PATH)

    eda_tables = create_eda_outputs(data, OUTPUT_DIR)
    train, validation, test = temporal_split(data)
    split_summary = {
        "training": {"rows": len(train), "start": str(train.snapshot_date.min().date()), "end": str(train.snapshot_date.max().date()), "churn_rate": float(train[TARGET].mean())},
        "validation": {"rows": len(validation), "start": str(validation.snapshot_date.min().date()), "end": str(validation.snapshot_date.max().date()), "churn_rate": float(validation[TARGET].mean())},
        "test": {"rows": len(test), "start": str(test.snapshot_date.min().date()), "end": str(test.snapshot_date.max().date()), "churn_rate": float(test[TARGET].mean())},
    }
    (OUTPUT_DIR / "temporal_split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    inference_table, inference_text = fit_adjusted_logit(train)
    inference_table.to_csv(OUTPUT_DIR / "adjusted_logistic_regression.csv", index=False)
    (OUTPUT_DIR / "adjusted_logistic_regression_summary.txt").write_text(inference_text, encoding="utf-8")

    comparison, test_predictions, importance, best_model_name, _ = train_and_evaluate(
        train, validation, test, seed=seed
    )
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    test_predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    test_predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv.gz", index=False, compression="gzip"
    )
    importance.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)
    fairness_table = subgroup_performance(test, test_predictions)
    fairness_table.to_csv(OUTPUT_DIR / "subgroup_performance.csv", index=False)
    create_model_plots(test[TARGET], test_predictions, comparison, importance, OUTPUT_DIR)

    summary = {
        "project": "Advanced Data Analytics and Predictive Modelling",
        "case_study": "Synthetic subscription customer churn prediction",
        "seed": seed,
        "n_customers": len(data),
        "overall_churn_rate": float(data[TARGET].mean()),
        "best_model_selected_on_validation_pr_auc": best_model_name,
        "validation_selection_metric": "average_precision (PR-AUC)",
        "threshold_selection": "highest validation F1 subject to recall >= 0.75",
        "temporal_splits": split_summary,
        "test_metrics_for_selected_model": comparison.set_index("model").loc[best_model_name].to_dict(),
        "interpretation_warning": "Synthetic data; statistical associations are not causal effects; predictive results are demonstration-only.",
    }
    (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    _write_report(summary, comparison, inference_table, eda_tables, fairness_table)
    return summary


def _write_report(
    summary: dict,
    comparison: pd.DataFrame,
    inference: pd.DataFrame,
    eda: dict[str, pd.DataFrame],
    fairness: pd.DataFrame,
) -> None:
    split = summary["temporal_splits"]
    top_model = comparison.iloc[0]
    top_associations = inference[
        (inference["term_type"] == "Explanatory variable") & (inference["p_value"] < 0.05)
    ].head(8)
    association_lines = "\n".join(
        f"- `{row.term}`: adjusted odds ratio {row.odds_ratio:.3f} "
        f"(95% CI {row.ci_lower_odds_ratio:.3f}–{row.ci_upper_odds_ratio:.3f}; p={row.p_value:.4g})."
        for row in top_associations.itertuples()
    ) or "- No explanatory-variable term met the descriptive p < 0.05 threshold in this run."
    report = f"""# Customer churn analytics — generated run report

## Executive summary

This report documents a reproducible synthetic customer churn analysis. The dataset contains **{summary['n_customers']:,}** customer snapshots and an observed 90-day churn prevalence of **{summary['overall_churn_rate']:.1%}**. The best candidate was selected using validation PR-AUC: **{summary['best_model_selected_on_validation_pr_auc']}**. Its temporal test PR-AUC was **{top_model.test_pr_auc:.3f}**, ROC-AUC **{top_model.test_roc_auc:.3f}**, recall **{top_model.test_recall:.3f}** and precision **{top_model.test_precision:.3f}**.

These figures are generated from synthetic data and are not evidence of real customer behaviour or production model performance.

## Temporal validation design

| Partition | Rows | Date range | Churn prevalence |
|---|---:|---|---:|
| Training | {split['training']['rows']:,} | {split['training']['start']} to {split['training']['end']} | {split['training']['churn_rate']:.1%} |
| Validation | {split['validation']['rows']:,} | {split['validation']['start']} to {split['validation']['end']} | {split['validation']['churn_rate']:.1%} |
| Test | {split['test']['rows']:,} | {split['test']['start']} to {split['test']['end']} | {split['test']['churn_rate']:.1%} |

The training period precedes validation, and validation precedes the final test period. Model selection and threshold selection use validation data. The final test partition is reserved for holdout evaluation.

## Predictive model comparison

{comparison.to_markdown(index=False, floatfmt='.3f')}

The decision threshold for each model was selected on validation data to maximise F1 among thresholds achieving at least 0.75 recall. Thresholds are operational choices, not universal optima. Review precision, recall, expected intervention cost and available retention capacity before deployment.

## Adjusted statistical analysis

A binomial GLM was fitted on the training period. The explanatory variables were contract type, payment failures, late payments, support tickets, complaints, usage change and autopay. Controls included tenure, monthly charges, discount, customer segment, acquisition channel, region and age band. HC3 robust standard errors were used.

{association_lines}

These are adjusted associations in a synthetic dataset. They must not be described as causal effects. See `adjusted_logistic_regression.csv` for the full coefficient table.

## Exploratory findings

The EDA outputs include descriptive statistics, missingness checks, churn rates by contract and customer segment, monthly churn trend and numeric correlations. See the corresponding CSV and PNG files in this directory.

## Subgroup screening

{fairness.to_markdown(index=False, floatfmt=".3f")}

Subgroup metrics are descriptive screening diagnostics. They do not establish fairness or legal compliance. Small samples, uncertainty, base-rate differences and synthetic data limit interpretation.

## Limitations and responsible use

- All records and outcomes are synthetic.
- The target is a generated indicator for churn in the 90 days following the snapshot date.
- Results depend on the specified synthetic data-generating process.
- No external data, customer records or production systems were used.
- Statistical significance does not imply causality or practical importance.
- A churn score should not trigger an adverse customer decision; any intervention needs human review, fairness assessment and a validated business case.
- This portfolio pipeline is a demonstration and is not production-ready without privacy, security, drift, calibration and operational monitoring controls.
"""
    (OUTPUT_DIR / "analysis_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-customers", type=int, default=8_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-existing-data", action="store_true")
    args = parser.parse_args()
    summary = run_pipeline(args.n_customers, args.seed, force_generate=not args.use_existing_data)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
