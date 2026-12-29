"""Generate synthetic demonstration data. Not actual customer records."""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    rng = np.random.default_rng(42)
    n = 1200
    tenure = rng.integers(0, 73, n)
    contract = rng.choice(['Month-to-month', 'One year', 'Two year'], n, p=[.55, .25, .20])
    internet = rng.choice(['DSL', 'Fiber optic', 'No'], n, p=[.38, .45, .17])
    monthly = np.clip(rng.normal(70, 24, n), 18, 125).round(2)
    support = rng.choice(['Yes', 'No'], n, p=[.42, .58])
    paperless = rng.choice(['Yes', 'No'], n, p=[.65, .35])
    logit = -1.3 + 1.25*(contract=='Month-to-month') + .6*(internet=='Fiber optic') - .028*tenure + .012*(monthly-70) - .4*(support=='Yes')
    prob = 1/(1+np.exp(-logit))
    churn = rng.binomial(1, prob)
    df = pd.DataFrame({'customerID':[f'DEMO{i:05d}' for i in range(n)], 'tenure':tenure, 'Contract':contract, 'InternetService':internet, 'MonthlyCharges':monthly, 'TotalCharges':(monthly*tenure).round(2), 'TechSupport':support, 'PaperlessBilling':paperless, 'Churn':np.where(churn==1,'Yes','No')})
    path=Path('/content/drive/MyDrive/AI_PROJECTS/1_AI_Engineering_Projects/2_Customer-Churn-Prediction/data/demo_churn.csv'); path.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(path,index=False)
    print(f'Created {path} ({n} synthetic rows).')

if __name__ == '__main__': main()
