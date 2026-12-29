"""Shared deterministic cleaning and feature engineering."""
import numpy as np
import pandas as pd

def make_features(df):
    x = df.copy()
    x = x.drop(columns=['Churn', 'customerID'], errors='ignore')
    for col in ['TotalCharges','MonthlyCharges','tenure']:
        if col in x:
            x[col] = pd.to_numeric(x[col], errors='coerce')
    if {'TotalCharges','tenure'}.issubset(x.columns):
        x['avg_charge_per_month'] = x['TotalCharges'] / x['tenure'].replace(0,np.nan)
    if 'tenure' in x:
        x['is_new_customer'] = (x['tenure'] <= 6).astype(int)
    service_cols = [c for c in ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies'] if c in x]
    if service_cols:
        x['service_count'] = sum(x[c].eq('Yes').astype(int) for c in service_cols)
    return x.replace([np.inf,-np.inf],np.nan)
