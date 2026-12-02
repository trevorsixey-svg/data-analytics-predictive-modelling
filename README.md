# Advanced Data Analytics & Predictive Modelling


> **Access note:** Anonymous requests currently redirect to Streamlit Community Cloud sign-in. To make this application publicly viewable, change its Sharing setting to **This app is public and searchable** in Streamlit Community Cloud.

An end-to-end, reproducible analytics project demonstrating exploratory data analysis, adjusted statistical inference, temporal machine learning, model diagnostics and customer-level risk exploration.

<p align="center">
  <a href="https://github.com/trevorsixey-svg/data-analytics-predictive-modelling">
    <img src="https://img.shields.io/badge/SOURCE-CODE-315B91?style=for-the-badge&logo=github&logoColor=white" alt="Source code">
  </a>
  <a href="https://github.com/trevorsixey-svg/data-analytics-predictive-modelling/actions">
    <img src="https://img.shields.io/badge/CI-AUTOMATED-16877F?style=for-the-badge&logo=githubactions&logoColor=white" alt="Continuous integration">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Statistics-Statsmodels-4B8BBE" alt="Statsmodels">
  <img src="https://img.shields.io/badge/Tests-18%20passing-16877F" alt="18 tests passing">
  <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Data-Synthetic_only-64748B" alt="Synthetic data">
</p>

## Streamlit app URL (sign-in currently required)

**Application URL (sign-in currently required):** https://data-analytics-predictive-modelling-hujhha6c72unu37turjjf5.streamlit.app

The public dashboard loads the reproducible synthetic customer churn demonstration. Do not upload confidential, personal, regulated, client-owned or employer-owned data.

## Executive overview

The project investigates a synthetic subscription-business question: **which observable customer and account characteristics are associated with churn within the next 90 days, and how well can a model identify customers at elevated risk in a future period?**

The workflow separates explanatory analysis from predictive modelling. A binomial GLM estimates adjusted associations with HC3 robust standard errors, while three machine-learning pipelines are compared using a chronological train/validation/test design. The final dashboard makes the results explorable.

### Interactive visual analytics

When accessible, the dashboard renders churn segmentation, monthly trends, model comparisons, ROC curves, precision–recall curves, calibration diagnostics and validation-set permutation importance interactively. The reproducible pipeline also generates publication-ready PNG figures in the local `outputs/` directory.

> **Data notice:** The 8,000 customer records are synthetically generated for this portfolio demonstration. They are not real customers, a real company's records or evidence of production model performance.

## Project capabilities

| Workstream | Implementation |
|---|---|
| Data engineering | Reproducible data generation, schema validation, data-quality summaries |
| Exploratory analysis | Descriptive statistics, churn segmentation, monthly trend and correlation analysis |
| Statistical inference | Adjusted binomial GLM, explanatory variables, control variables, HC3 robust standard errors, odds ratios and confidence intervals |
| Predictive modelling | Logistic regression, Random Forest and Gradient Boosting |
| Validation | Chronological training, validation and final holdout test partitions |
| Evaluation | ROC-AUC, PR-AUC, precision, recall, F1, specificity, Brier score and confusion-matrix counts |
| Threshold selection | Validation-set threshold selected to maximise F1 subject to a recall target |
| Risk exploration | Contract, segment, region and customer-ID filters; threshold confusion matrix and probability distribution |
| Review-capacity analysis | Top-N probability ranking, precision/recall at review capacity and downloadable filtered cohorts |
| Explainability | Validation-set permutation importance and adjusted odds-ratio tables |
| Subgroup screening | Recall, precision, false-positive rate and calibration summaries across synthetic groups |
| Reporting | Reproducible CSV, JSON, Markdown and PNG outputs |
| Delivery | Streamlit dashboard, Pytest, Ruff and GitHub Actions |

## Demonstration run

The demonstration run uses seed `42` and 8,000 reproducibly generated synthetic customer snapshots. The raw dataset is generated locally or in the public dashboard rather than committed as a large data file.

### Temporal split

| Partition | Records | Period | Churn prevalence |
|---|---:|---|---:|
| Training | 6,027 | Jan 2024 – Jun 2025 | 16.4% |
| Validation | 1,005 | Jul 2025 – Sep 2025 | 16.1% |
| Test | 968 | Oct 2025 – Dec 2025 | 14.0% |

### Predictive model comparison

The candidate selected on validation PR-AUC was Logistic Regression. Its final temporal test results were:

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.738 |
| PR-AUC | 0.356 |
| Recall | 0.779 |
| Precision | 0.228 |
| F1 | 0.353 |
| Specificity | 0.570 |
| Brier score | 0.109 |

The decision threshold was selected on validation data to maximise F1 while meeting a minimum recall target of 0.75. This deliberately prioritises identifying a larger share of potential churners and produces a substantial false-positive workload. A real organisation would need to set thresholds using intervention capacity, expected costs, customer experience and validated business outcomes. PR-AUC is particularly relevant because the outcome is imbalanced; accuracy alone would be misleading.

All three candidate models and their metrics are available in `outputs/model_comparison.csv`.

## Statistical inference design

The explanatory model is a binomial GLM estimated on the training period. The explanatory variables are:

- Contract type
- Payment failures in the previous 90 days
- Late payments in the previous six months
- Support tickets in the previous 90 days
- Complaints in the previous 90 days
- Percentage change in usage
- Autopay status

The model adjusts for tenure, monthly charges, discount percentage, customer segment, acquisition channel, region and age band. HC3 robust standard errors are used. Results are reported as odds ratios with 95% confidence intervals and p-values.

The model is an explanatory association analysis, not a causal design. Controls do not eliminate all possible confounding, and statistical significance does not establish practical importance.

## Technology stack

- Python 3.11+
- Pandas and NumPy
- Statsmodels
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit and Plotly
- Pytest and Ruff
- GitHub Actions

## Repository structure

```text
data-analytics-predictive-modelling/
├── app.py
├── src/
│   ├── data.py
│   ├── eda.py
│   ├── inference.py
│   ├── modeling.py
│   ├── run_pipeline.py
│   ├── splitting.py
│   └── visuals.py
├── data/
│   └── customer_churn_synthetic.csv  (generated locally by the pipeline)
├── outputs/
│   ├── analysis_report.md
│   ├── adjusted_logistic_regression.csv
│   ├── model_comparison.csv
│   ├── test_predictions.csv.gz
│   └── diagnostic figures and supporting tables
├── tests/
├── docs/
├── requirements.txt
└── requirements-dev.txt
```

## Run locally

Requirements: Python 3.11 or newer.

```bash
git clone https://github.com/trevorsixey-svg/data-analytics-predictive-modelling.git
cd data-analytics-predictive-modelling
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and run the complete pipeline:

```bash
python -m pip install -r requirements-dev.txt
python -m src.run_pipeline --n-customers 8000 --seed 42
```

Launch the interactive dashboard:

```bash
streamlit run app.py
```

Run quality checks:

```bash
python -m pytest -q
ruff check .
```

To rerun the analysis using a previously generated local dataset rather than regenerating it:

```bash
python -m src.run_pipeline --use-existing-data
```

## Important methodological safeguards

1. Customer ID, snapshot date and the outcome are excluded from model predictors.
2. Features are defined as information available on the snapshot date; the target represents churn in the subsequent 90 days.
3. The split is chronological to reduce future-to-past leakage.
4. Preprocessing is fitted within each training pipeline.
5. Model and threshold selection use validation data; the final test partition is reserved for final evaluation.
6. Permutation importance is calculated on validation data, not the final test data.
7. The inference model explicitly lists explanatory variables and control variables.
8. Subgroup performance metrics are generated as screening diagnostics, not fairness certification.
9. No synthetic performance result is represented as a real-world business result.

## Limitations and responsible use

- The dataset and data-generating process are synthetic.
- Predictive performance depends on the artificial relationships embedded in the generator.
- Odds ratios are adjusted associations, not causal effects.
- Permutation importance is not a causal ranking.
- A high-recall threshold can create many false positives; operational costs must be considered.
- No fairness, privacy, security, drift or intervention-impact assessment has been completed for real deployment.
- The dashboard is a portfolio demonstration and is not intended for consequential customer decisions.

## Documentation

- [Methodology](docs/methodology.md)
- [Data dictionary](docs/data-dictionary.md)
- [Model card](docs/model-card.md)
- [Architecture](docs/architecture.md)
- [Deployment guide](docs/deployment.md)
- [Privacy and responsible use](docs/privacy-responsible-use.md)
- [Generated analysis report](outputs/analysis_report.md)

## License

MIT. See [LICENSE](LICENSE).
