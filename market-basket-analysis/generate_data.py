"""Generate synthetic shopping baskets containing plausible product affinities."""
from pathlib import Path
import numpy as np
import pandas as pd

PRODUCTS=["Bread","Milk","Eggs","Butter","Coffee","Tea","Biscuits","Bananas","Apples",
          "Yogurt","Granola","Pasta","Tomato Sauce","Parmesan","Rice","Beans","Flour","Sugar",
          "Cheese","Crackers","Orange Juice","Cereal","Potatoes","Onions"]
BUNDLES=[["Bread","Milk","Eggs"],["Pasta","Tomato Sauce","Parmesan"],["Coffee","Biscuits"],
         ["Yogurt","Granola","Bananas"],["Cheese","Crackers"],["Rice","Beans","Onions"],
         ["Cereal","Milk","Orange Juice"]]

def generate(n=2400, seed=72):
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(n):
        basket=set(rng.choice(PRODUCTS,size=rng.integers(1,5),replace=False))
        if rng.random()<.76:
            bundle=BUNDLES[int(rng.choice(len(BUNDLES),p=[.23,.17,.13,.14,.11,.11,.11]))]
            basket.update(product for product in bundle if rng.random()<.88)
        rows.extend((f"B{i+1:05}",product) for product in sorted(basket))
    return pd.DataFrame(rows,columns=["transaction_id","item"])

if __name__=="__main__":
    p=Path(__file__).resolve().parent/"data"/"grocery_demo.csv"
    p.parent.mkdir(exist_ok=True)
    generate().to_csv(p,index=False)
    print(f"Created {p}")
