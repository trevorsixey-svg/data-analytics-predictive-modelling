# Customer churn analytics — generated run report

## Executive summary

This report documents a reproducible synthetic customer churn analysis. The dataset contains **8,000** customer snapshots and an observed 90-day churn prevalence of **16.1%**. The best candidate was selected using validation PR-AUC: **Logistic Regression**. Its temporal test PR-AUC was **0.356**, ROC-AUC **0.738**, recall **0.779** and precision **0.228**.

These figures are generated from synthetic data and are not evidence of real customer behaviour or production model performance.

## Temporal validation design

| Partition | Rows | Date range | Churn prevalence |
|---|---:|---|---:|
| Training | 6,027 | 2024-01-01 to 2025-06-01 | 16.4% |
| Validation | 1,005 | 2025-07-01 to 2025-09-01 | 16.1% |
| Test | 968 | 2025-10-01 to 2025-12-01 | 14.0% |

The training period precedes validation, and validation precedes the final test period. Model selection and threshold selection use validation data. The final test partition is reserved for holdout evaluation.

## Predictive model comparison

| model               |   validation_pr_auc |   validation_roc_auc |   validation_f1 |   validation_recall |   test_roc_auc |   test_pr_auc |   test_accuracy |   test_precision |   test_recall |   test_f1 |   test_specificity |   test_brier_score |   decision_threshold |   test_true_positive |   test_false_positive |   test_true_negative |   test_false_negative |
|:--------------------|--------------------:|---------------------:|----------------:|--------------------:|---------------:|--------------:|----------------:|-----------------:|--------------:|----------:|-------------------:|-------------------:|---------------------:|---------------------:|----------------------:|---------------------:|----------------------:|
| Logistic Regression |               0.349 |                0.752 |           0.397 |               0.815 |          0.738 |         0.356 |           0.599 |            0.228 |         0.779 |     0.353 |              0.570 |              0.109 |                0.132 |                  106 |                   358 |                  474 |                    30 |
| Gradient Boosting   |               0.348 |                0.748 |           0.399 |               0.784 |          0.736 |         0.339 |           0.629 |            0.236 |         0.735 |     0.358 |              0.612 |              0.109 |                0.148 |                  100 |                   323 |                  509 |                    36 |
| Random Forest       |               0.330 |                0.728 |           0.407 |               0.753 |          0.718 |         0.297 |           0.642 |            0.242 |         0.728 |     0.363 |              0.627 |              0.145 |                0.332 |                   99 |                   310 |                  522 |                    37 |

The decision threshold for each model was selected on validation data to maximise F1 among thresholds achieving at least 0.75 recall. Thresholds are operational choices, not universal optima. Review precision, recall, expected intervention cost and available retention capacity before deployment.

## Adjusted statistical analysis

A binomial GLM was fitted on the training period. The explanatory variables were contract type, payment failures, late payments, support tickets, complaints, usage change and autopay. Controls included tenure, monthly charges, discount, customer segment, acquisition channel, region and age band. HC3 robust standard errors were used.

- `payment_failures_90d`: adjusted odds ratio 2.158 (95% CI 1.860–2.503; p=3.322e-24).
- `support_tickets_90d`: adjusted odds ratio 1.358 (95% CI 1.253–1.473; p=1e-13).
- `late_payments_6m`: adjusted odds ratio 1.402 (95% CI 1.267–1.553; p=7.812e-11).
- `C(contract_type, Treatment(reference='Annual'))[T.Month-to-month]`: adjusted odds ratio 1.686 (95% CI 1.423–1.998; p=1.544e-09).
- `C(autopay, Treatment(reference='Yes'))[T.No]`: adjusted odds ratio 1.442 (95% CI 1.241–1.675; p=1.741e-06).
- `C(contract_type, Treatment(reference='Annual'))[T.Two-year]`: adjusted odds ratio 0.554 (95% CI 0.416–0.736; p=4.789e-05).
- `complaints_90d`: adjusted odds ratio 1.420 (95% CI 1.169–1.724; p=0.0004071).
- `usage_change_pct`: adjusted odds ratio 0.993 (95% CI 0.989–0.997; p=0.0006032).

These are adjusted associations in a synthetic dataset. They must not be described as causal effects. See `adjusted_logistic_regression.csv` for the full coefficient table.

## Exploratory findings

The EDA outputs include descriptive statistics, missingness checks, churn rates by contract and customer segment, monthly churn trend and numeric correlations. The interactive dashboard renders charts from the committed tables and predictions. Running the complete pipeline locally regenerates the PNG figures.

## Subgroup screening

Subgroup metrics are available in `subgroup_performance.csv`. They are descriptive screening diagnostics, not a fairness certification. Small samples, uncertainty, base-rate differences and synthetic data limit interpretation.

## Limitations and responsible use

- All records and outcomes are synthetic.
- The target is a generated indicator for churn in the 90 days following the snapshot date.
- Results depend on the specified synthetic data-generating process.
- No external data, customer records or production systems were used.
- Statistical significance does not imply causality or practical importance.
- A churn score should not trigger an adverse customer decision; any intervention needs human review, fairness assessment and a validated business case.
- This portfolio pipeline is a demonstration and is not production-ready without privacy, security, drift, calibration and operational monitoring controls.
