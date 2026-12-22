"""Create a synthetic telecom sample; no real customer information is used."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.56,.24,.20])
    internet = rng.choice(["DSL","Fiber optic","No"], n, p=[.38,.48,.14])
    support = np.where(internet == "No", "No internet service", rng.choice(["Yes","No"], n, p=[.35,.65]))
    payment = rng.choice(["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"], n)
    monthly = np.round(np.clip(32 + 28*(internet=="Fiber optic") - 15*(internet=="No") +
                              8*(support=="Yes") + rng.normal(0,12,n), 18, 115), 2)
    log_odds = (-1.9 + 1.35*(contract=="Month-to-month") - .6*(contract=="Two year")
                - .033*(tenure-24) + .65*(internet=="Fiber optic")
                + .65*(support=="No") + .017*(monthly-50)
                + .48*(payment=="Electronic check") + rng.normal(0,.48,n))
    churn = rng.random(n) < 1/(1+np.exp(-log_odds))
    return pd.DataFrame({"customerID":[f"DEMO-{i+1:05}" for i in range(n)], "tenure":tenure,
      "Contract":contract, "InternetService":internet, "TechSupport":support,
      "PaymentMethod":payment, "MonthlyCharges":monthly,
      "TotalCharges":np.round(monthly*tenure,2), "Churn":np.where(churn,"Yes","No")})

if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "data" / "telecom_demo.csv"
    path.parent.mkdir(exist_ok=True)
    generate().to_csv(path,index=False)
    print(f"Created {path}")
