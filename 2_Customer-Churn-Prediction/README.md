# 2. Customer Churn Prediction

End-to-end classification portfolio project comparing **Logistic Regression**, **Random Forest**, and **XGBoost** on customer churn. Includes preprocessing, feature engineering, stratified holdout evaluation, cross-validation, threshold selection, model persistence, and batch prediction.

## Dataset
Use the public **IBM Telco Customer Churn** dataset (commonly distributed as `WA_Fn-UseC_-Telco-Customer-Churn.csv`). Download it from its official/public dataset page and place it at `data/telco_churn.csv`. The target is `Churn` (`Yes`/`No`). No real customer data is bundled.

For a quick smoke test only, generate a **synthetic demonstration dataset** with `python generate_demo_data.py`. Synthetic results are not evidence of real-world predictive performance.

## Quick start
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_demo_data.py             # optional demo; writes data/demo_churn.csv
python train.py --data data/demo_churn.csv
python predict.py --data data/demo_churn.csv --output outputs/demo_predictions.csv
```
For real data: `python train.py --data data/telco_churn.csv`.

## What it does
- Cleans `TotalCharges` numeric strings and missing values; drops identifier `customerID`.
- Engineers `avg_charge_per_month`, `service_count`, `is_new_customer` when their source columns exist.
- Uses `ColumnTransformer`: median imputation + scaling for numeric features, most-frequent imputation + one-hot encoding for categorical features.
- Splits 80/20 with stratification, then uses 5-fold stratified CV on training data only to compare ROC-AUC.
- Selects the best model using CV ROC-AUC, selects a decision threshold from out-of-fold training probabilities using F1, then evaluates once on the untouched test set.
- Writes metrics, confusion matrix, classification report, ROC and precision-recall curves, feature importances (permutation), and fitted pipeline.
- Predicts churn probabilities for new CSV rows with the same input columns.

## Files
- `train.py`: full reproducible training/evaluation workflow
- `predict.py`: batch inference with saved pipeline and threshold
- `generate_demo_data.py`: explicitly synthetic dataset generator
- `requirements.txt`: dependencies
- `data/`: place your CSV here
- `outputs/`: generated artifacts, excluded from Git

## Metrics and business interpretation
Focus on ROC-AUC and PR-AUC for ranking, recall for catching at-risk customers, precision for outreach efficiency, and F1 for balancing both. The default F1-selected threshold is a demonstration; in production choose a threshold using retention costs, intervention budget, and calibrated probabilities. Avoid interpreting permutation importance as causality.

## Portfolio discussion
- Explain leakage avoidance and why all preprocessing lives inside cross-validation pipelines.
- Compare interpretable linear baselines with nonlinear ensembles.
- Discuss class imbalance, threshold tuning, calibration, fairness, drift, and model monitoring.
- Extend with hyperparameter search, experiment tracking, SHAP, deployment, and business-cost simulation.

## Limitations
This is a learning project, not a production retention decision system. Validate dataset rights, privacy, fairness, temporal generalization, and actual intervention impact before deployment.
