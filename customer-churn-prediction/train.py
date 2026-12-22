"""EDA, preprocessing, model selection and final evaluation for churn."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)

ROOT = Path(__file__).resolve().parent
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["Contract", "InternetService", "TechSupport", "PaymentMethod"]
FEATURES = NUM + CAT
SEED = 42

def load_data(path):
    df = pd.read_csv(path)
    missing = set(FEATURES + ["Churn"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if "customerID" in df.columns and df["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected; resolve them before training.")
    df = df[FEATURES+["Churn"]].copy()
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    y = df.pop("Churn").astype(str).str.strip().str.lower().map({"yes":1,"no":0,"1":1,"0":0})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("Churn must contain both classes, Yes/No or 1/0.")
    return df, y.astype(int)

def preprocessing():
    return ColumnTransformer([
        ("number", Pipeline([("impute",SimpleImputer(strategy="median")),
                             ("scale",StandardScaler())]), NUM),
        ("category", Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                               ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]), CAT)
    ])

def candidates(include_xgb=False):
    models = {"Logistic Regression":LogisticRegression(max_iter=1000,random_state=SEED),
              "Random Forest":RandomForestClassifier(n_estimators=180,min_samples_leaf=5,random_state=SEED,n_jobs=-1),
              "Gradient Boosting":GradientBoostingClassifier(n_estimators=120,max_depth=3,random_state=SEED)}
    if include_xgb:
        try:
            from xgboost import XGBClassifier
        except ImportError as e:
            raise RuntimeError("Install xgboost to enable --xgboost.") from e
        models["XGBoost"] = XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,
                                          random_state=SEED,n_jobs=2,eval_metric="logloss")
    return {name:Pipeline([("preprocess",preprocessing()),("model",model)]) for name,model in models.items()}

def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)

def run(data, output, include_xgb=False):
    output.mkdir(parents=True,exist_ok=True)
    X,y = load_data(data)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    # Analyze training records only; the holdout never affects model selection.
    eda = Xtr.assign(churn=ytr)
    contract = eda.groupby("Contract",dropna=False)["churn"].agg(["count","mean"]).sort_values("mean")
    contract.to_csv(output/"churn_by_contract.csv")
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    counts = ytr.value_counts().sort_index()
    axes[0].bar(["Retained","Churned"],counts.values,color=["#399C9E","#E47658"])
    axes[0].set_title("Training customer outcomes"); axes[0].set_ylabel("Customers")
    axes[1].barh(contract.index.astype(str),100*contract["mean"],color="#517BA8")
    axes[1].set_title("Churn rate by contract"); axes[1].set_xlabel("Churn rate (%)")
    save_plot(fig,output/"eda.png")
    fig,ax=plt.subplots(figsize=(7,4))
    for label, color in [(0,"#399C9E"),(1,"#E47658")]:
        ax.hist(eda.loc[eda.churn==label,"tenure"],bins=12,alpha=.65,density=True,label=["Retained","Churned"][label],color=color)
    ax.set(xlabel="Tenure (months)",ylabel="Density",title="Tenure distribution by outcome")
    ax.legend(); save_plot(fig,output/"tenure.png")
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    models=candidates(include_xgb)
    scores=[]
    for name, model in models.items():
        results=cross_validate(model,Xtr,ytr,cv=cv,scoring=["roc_auc","accuracy","recall"])
        scores.append({"model":name,**{f"cv_{k}":float(np.mean(results[f"test_{k}"])) for k in ["roc_auc","accuracy","recall"]}})
    cv_scores=pd.DataFrame(scores).sort_values("cv_roc_auc",ascending=False)
    cv_scores.to_csv(output/"cross_validation.csv",index=False)
    best=cv_scores.iloc[0]["model"]
    metrics=[]
    fig,ax=plt.subplots(figsize=(7,5))
    for name,model in models.items():
        model.fit(Xtr,ytr)
        proba=model.predict_proba(Xte)[:,1]
        pred=(proba>=.5).astype(int)
        metrics.append({"model":name,"accuracy":accuracy_score(yte,pred),
            "recall":recall_score(yte,pred,zero_division=0),"precision":precision_score(yte,pred,zero_division=0),
            "f1":f1_score(yte,pred,zero_division=0),"roc_auc":roc_auc_score(yte,proba)})
        RocCurveDisplay.from_predictions(yte,proba,name=name,ax=ax)
    ax.plot([0,1],[0,1],"--",color="gray",label="Random baseline")
    ax.set_title("Holdout ROC curves"); ax.legend(loc="lower right")
    save_plot(fig,output/"roc_curves.png")
    table=pd.DataFrame(metrics)
    table.to_csv(output/"test_metrics.csv",index=False)
    selected=models[best]
    fig,ax=plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay.from_estimator(selected,Xte,yte,display_labels=["Retained","Churned"],cmap="Blues",ax=ax,colorbar=False)
    ax.set_title(f"Holdout confusion matrix\n{best}")
    save_plot(fig,output/"confusion_matrix.png")
    feat=selected.named_steps["preprocess"].get_feature_names_out()
    clf=selected.named_steps["model"]
    weight=np.abs(clf.coef_[0]) if hasattr(clf,"coef_") else clf.feature_importances_
    importance=pd.DataFrame({"feature":feat,"importance":weight}).sort_values("importance",ascending=False)
    importance.to_csv(output/"feature_importance.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    top=importance.head(10).sort_values("importance")
    ax.barh(top.feature.str.replace(r"^[^_]+__","",regex=True),top.importance,color="#517BA8")
    ax.set_title(f"Top features | {best}"); ax.set_xlabel("Absolute coefficient" if hasattr(clf,"coef_") else "Model feature importance")
    save_plot(fig,output/"feature_importance.png")
    joblib.dump(selected,output/"churn_model.joblib")
    summary={"data_file":data.name,"rows":len(X),"train_rows":len(Xtr),"test_rows":len(Xte),
             "overall_churn_rate":float(y.mean()),"selected_by_cv_roc_auc":best,
             "decision_threshold":.5,"majority_class_test_accuracy":float(yte.value_counts(normalize=True).max()),
             "selected_test_metrics":table.set_index("model").loc[best].to_dict()}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(cv_scores.round(3).to_string(index=False)); print(table.round(3).to_string(index=False)); print(json.dumps(summary,indent=2))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data"/"telecom_demo.csv")
    p.add_argument("--output",type=Path,default=ROOT/"outputs")
    p.add_argument("--xgboost",action="store_true")
    args=p.parse_args()
    run(args.data,args.output,args.xgboost)
