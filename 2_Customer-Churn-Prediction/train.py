"""Train, compare and evaluate churn classifiers without test-set leakage."""
import argparse
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from features import make_features

RANDOM_STATE=42

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='/content/drive/MyDrive/AI_PROJECTS/1_AI_Engineering_Projects/2_Customer-Churn-Prediction/data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    parser.add_argument('--out', default='/content/drive/MyDrive/AI_PROJECTS/1_AI_Engineering_Projects/2_Customer-Churn-Prediction/outputs')
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(args.data)
    if 'Churn' not in df: raise ValueError('CSV must contain a Churn column')
    labels=df['Churn'].astype(str).str.strip().str.lower().map({'yes':1,'no':0,'1':1,'0':0})
    valid=labels.notna()
    df=df.loc[valid].copy(); y=labels.loc[valid].astype(int)
    if y.nunique()!=2 or y.value_counts().min()<10: raise ValueError('Need both classes with at least 10 rows each')
    X=make_features(df)
    if X.empty or X.shape[1]==0: raise ValueError('No usable input features')
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,stratify=y,random_state=RANDOM_STATE)
    numeric=X_train.select_dtypes(include=np.number).columns.tolist()
    categorical=X_train.columns.difference(numeric).tolist()
    transformers=[]
    if numeric:
        transformers.append(('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),numeric))
    if categorical:
        transformers.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),categorical))
    preprocess=ColumnTransformer(transformers)
    models={
        'Logistic Regression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=RANDOM_STATE),
        'Random Forest':RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight='balanced',random_state=RANDOM_STATE,n_jobs=-1),
        'XGBoost':XGBClassifier(n_estimators=250,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,eval_metric='logloss',random_state=RANDOM_STATE,n_jobs=2)
    }
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)
    comparison=[]
    for name,model in models.items():
        pipe=Pipeline([('preprocess',preprocess),('model',model)])
        scores=cross_val_score(pipe,X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
        comparison.append({'model':name,'cv_roc_auc_mean':float(scores.mean()),'cv_roc_auc_std':float(scores.std())})
        print(f'{name}: CV ROC-AUC {scores.mean():.4f} +/- {scores.std():.4f}')
    ranking=pd.DataFrame(comparison).sort_values('cv_roc_auc_mean',ascending=False)
    ranking.to_csv(out/'model_comparison.csv',index=False)
    best_name=ranking.iloc[0]['model']
    best=Pipeline([('preprocess',preprocess),('model',models[best_name])])
    oof=cross_val_predict(best,X_train,y_train,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    thresholds=np.linspace(.05,.95,181)
    scores=[f1_score(y_train,(oof>=t).astype(int),zero_division=0) for t in thresholds]
    threshold=float(thresholds[int(np.argmax(scores))])
    best.fit(X_train,y_train)
    proba=best.predict_proba(X_test)[:,1]
    pred=(proba>=threshold).astype(int)
    metrics={'best_model':best_name,'threshold':threshold,'test_roc_auc':float(roc_auc_score(y_test,proba)),'test_pr_auc':float(average_precision_score(y_test,proba)),'test_f1':float(f1_score(y_test,pred,zero_division=0)),'confusion_matrix':confusion_matrix(y_test,pred).tolist(),'classification_report':classification_report(y_test,pred,output_dict=True,zero_division=0),'train_rows':len(X_train),'test_rows':len(X_test)}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    joblib.dump({'pipeline':best,'threshold':threshold,'feature_columns':X.columns.tolist()},out/'churn_model.joblib')
    ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=['Stay','Churn'],cmap='Blues')
    plt.title('Test confusion matrix'); plt.tight_layout(); plt.savefig(out/'confusion_matrix.png',dpi=150); plt.close()
    fpr,tpr,_=roc_curve(y_test,proba)
    plt.plot(fpr,tpr,label=f'AUC={metrics["test_roc_auc"]:.3f}'); plt.plot([0,1],[0,1],'--',color='gray'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.title('Test ROC curve'); plt.legend(); plt.tight_layout(); plt.savefig(out/'roc_curve.png',dpi=150); plt.close()
    precision,recall,_=precision_recall_curve(y_test,proba)
    plt.plot(recall,precision); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Test precision-recall curve'); plt.tight_layout(); plt.savefig(out/'pr_curve.png',dpi=150); plt.close()
    importance=permutation_importance(best,X_test,y_test,n_repeats=5,random_state=RANDOM_STATE,scoring='roc_auc',n_jobs=1)
    pd.DataFrame({'feature':X.columns,'importance_mean':importance.importances_mean,'importance_std':importance.importances_std}).sort_values('importance_mean',ascending=False).to_csv(out/'feature_importance.csv',index=False)
    print(f'Best model: {best_name}; threshold: {threshold:.3f}; test ROC-AUC: {metrics["test_roc_auc"]:.3f}; test F1: {metrics["test_f1"]:.3f}')
    print(f'Saved results to {out.resolve()}')

if __name__=='__main__': main()
