"""Score a CSV containing the required feature columns (no labels necessary)."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from train import FEATURES, NUM, ROOT

def predict(data, model, output):
    df=pd.read_csv(data)
    missing=set(FEATURES)-set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    X=df[FEATURES].copy()
    for c in NUM:
        X[c]=pd.to_numeric(X[c],errors="coerce")
    # Load only trusted, locally generated artifacts.
    pipeline=joblib.load(model)
    probability=pipeline.predict_proba(X)[:,1]
    result=pd.DataFrame({"customerID":df["customerID"] if "customerID" in df else df.index,
                         "churn_probability":probability.round(5),
                         "predicted_churn":(probability>=.5).astype(int)})
    output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(output,index=False)
    print(result.head().to_string(index=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=ROOT/"outputs"/"churn_model.joblib")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"predictions.csv")
    a=parser.parse_args()
    predict(a.data,a.model,a.output)
