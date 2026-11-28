# Data dictionary

One row represents one synthetic customer snapshot. All predictors are defined as available on `snapshot_date`.

| Field | Type | Definition |
|---|---|---|
| customer_id | String | Synthetic unique customer identifier. Excluded from predictors. |
| snapshot_date | Date | Date at which predictor values are observed. Used for temporal partitioning, excluded from predictors. |
| tenure_months | Integer | Customer tenure in months at snapshot date. |
| monthly_charges | Numeric | Monthly subscription charge. |
| usage_change_pct | Numeric | Percentage change in usage over a recent comparison period; negative values indicate decline. |
| support_tickets_90d | Integer | Support tickets recorded in the prior 90 days. |
| payment_failures_90d | Integer | Payment failures recorded in the prior 90 days. |
| late_payments_6m | Integer | Late payments recorded in the prior six months. |
| complaints_90d | Integer | Complaints recorded in the prior 90 days. |
| discount_pct | Numeric | Discount percentage at snapshot date. |
| contract_type | Category | Month-to-month, Annual or Two-year. |
| autopay | Category | Whether automatic payment is enabled. |
| customer_segment | Category | Consumer, Small business or Enterprise. |
| acquisition_channel | Category | Online, Retail, Partner or Direct sales. |
| region | Category | Synthetic US region category. |
| age_band | Category | Synthetic age band. |
| churn_90d | Binary | Generated outcome: churn within the 90 days after the snapshot date. Target, never a predictor. |

The data are generated and contain no real customer records. Categories and distributions are illustrative only.
