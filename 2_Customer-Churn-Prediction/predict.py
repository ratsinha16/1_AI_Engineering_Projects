"""Score a CSV using the saved churn pipeline."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from features import make_features

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--model',default='/content/drive/MyDrive/AI_PROJECTS/1_AI_Engineering_Projects/2_Customer-Churn-Prediction/outputs/churn_model.joblib')
    p.add_argument('--output',default='/content/drive/MyDrive/AI_PROJECTS/1_AI_Engineering_Projects/2_Customer-Churn-Prediction/outputs/predictions.csv')
    args=p.parse_args()
    bundle=joblib.load(args.model)  # Only load models from trusted sources.
    raw=pd.read_csv(args.data)
    X=make_features(raw)
    expected=bundle['feature_columns']
    missing=set(expected)-set(X.columns)
    if missing: raise ValueError(f'Missing required feature columns: {sorted(missing)}')
    prob=bundle['pipeline'].predict_proba(X[expected])[:,1]
    result=pd.DataFrame({'churn_probability':prob,'predicted_churn':(prob>=bundle['threshold']).astype(int)})
    if 'customerID' in raw: result.insert(0,'customerID',raw['customerID'])
    target=Path(args.output); target.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(target,index=False)
    print(f'Wrote {len(result)} predictions to {target}')

if __name__=='__main__': main()
