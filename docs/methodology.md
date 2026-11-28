# Analytical methodology

## Research question

Which observable customer and account characteristics are associated with churn within the next 90 days, and how accurately can a model rank and classify customers at elevated risk in a future period?

## Unit of analysis and target

The unit is a synthetic customer snapshot. Predictors are measured on the snapshot date. `churn_90d` equals 1 when the synthetic customer is generated to churn within the subsequent 90 days and 0 otherwise.

## Exploratory analysis

The pipeline checks required fields, identifier uniqueness, date validity, target coding, numeric ranges and missingness. It generates descriptive statistics, churn rates by contract and customer segment, a monthly trend and a numeric correlation matrix.

## Statistical inference

A binomial generalised linear model is fitted on the training period. Explanatory variables are contract type, payment failures, late payments, support tickets, complaints, usage change and autopay. Controls are tenure, monthly charges, discount percentage, customer segment, acquisition channel, region and age band. HC3 robust standard errors are reported. Coefficients are exponentiated into adjusted odds ratios with 95% confidence intervals.

The analysis is associational. The presence of controls does not establish causal identification or remove all omitted-variable bias.

## Predictive modelling

The candidate algorithms are logistic regression, Random Forest and Gradient Boosting. Each candidate uses the same feature set and a preprocessing pipeline with median imputation and standardisation for numeric predictors, and most-frequent imputation plus one-hot encoding for categorical predictors.

## Temporal validation

- Training: snapshots on or before 30 June 2025.
- Validation: snapshots from 1 July through 30 September 2025.
- Test: snapshots after 30 September 2025.

The model is fitted on training data. Validation PR-AUC is used to select the candidate. The probability threshold is selected on validation data by maximising F1 among thresholds meeting a minimum recall target of 0.75. The final test set is used only for holdout performance reporting.

## Metrics

ROC-AUC measures ranking across thresholds. PR-AUC (average precision) is emphasised because churn is the minority class. Precision, recall, F1, specificity, accuracy and Brier score are also reported. Confusion-matrix counts make the false-positive and false-negative trade-off explicit.

## Explainability

Permutation importance is calculated on the validation set using average precision. It indicates how much the chosen model's predictive score changes when a feature is permuted. It is not a causal effect or an intrinsic measure of feature value.

## Reproducibility

The data generator and modelling pipeline use a fixed random seed by default. Generated data, split summaries, regression tables, model metrics, test predictions, feature importance, charts and a Markdown report are written to `data/` and `outputs/`.

## Subgroup screening

The pipeline reports recall, precision, false-positive rate, observed churn rate, predicted-positive rate and Brier score across synthetic age bands, regions, customer segments and contract types. A small-sample indicator is included. These metrics are intended to identify areas for further investigation; they do not establish fairness, legal compliance or equivalent treatment. A real evaluation would require a justified protected-group framework, uncertainty intervals, domain context, relevant legal review and a documented mitigation process.
