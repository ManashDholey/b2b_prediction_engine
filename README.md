# B2B Sales Intelligence & Prediction Engine

## Run

Python 3.10+ recommended. Install the tested dependency versions and run:

```bash
pip install -r requirements.txt
python demo_prediction_engine.py
```

The script generates 800 synthetic snapshots, performs descriptive statistical tests, trains seven models, evaluates held-out predictions, persists the bundle, and reloads it to score three unseen accounts. No database or network is required.

## Inference only

Import `predict_new_accounts` from `demo_prediction_engine` and pass a pandas DataFrame with customer_id, territory, recency_days, order_count, avg_order_value and tenure_months. No target columns are required. The function reloads the fitted bundle without training.

## Design notes

- US-EAST is the reference territory; customer IDs and both targets are excluded from features.
- The scaler is fitted on the outer training set only. Internal regularization CV uses that pre-scaled training set; for strictly fold-local scaling in production, use a pipeline with nested tuning.
- Feasible GLS estimates diagonal error variances from an auxiliary regression on log AOV; Statsmodels receives variances, not inverse-variance weights.
- Statistical tests are descriptive and do not select features. F1 uses the same 0.60 threshold as inference.
- Linear predictions are not constrained to be positive; Gamma GLM is. The threshold is illustrative, not optimized for business costs. Expand means below the win-back threshold, not proven expansion propensity.
- Synthetic results do not establish real-world performance. Use only trusted joblib files and matching dependency versions. Running the script regenerates the included bundle.
