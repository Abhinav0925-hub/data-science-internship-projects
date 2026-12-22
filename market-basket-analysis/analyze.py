"""Find frequent itemsets and association rules with a from-scratch Apriori algorithm."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent

def load_baskets(path):
    data=pd.read_csv(path,dtype={"transaction_id":str,"item":str})
    if not {"transaction_id","item"}.issubset(data.columns):
        raise ValueError("CSV must contain transaction_id and item columns.")
    data=data.dropna(subset=["transaction_id","item"]).copy()
    data["transaction_id"]=data["transaction_id"].str.strip()
    data["item"]=data["item"].str.strip()
    data=data[(data.transaction_id!="")&(data.item!="")].drop_duplicates()
    baskets=[frozenset(group["item"]) for _,group in data.groupby("transaction_id",sort=True)]
    if not baskets:
        raise ValueError("No nonempty baskets found.")
    return baskets

def apriori(baskets, min_support=.04, max_size=3):
    """Return frequent itemsets and their fractional support using Apriori pruning."""
    if not 0<min_support<=1 or max_size<1:
        raise ValueError("Support must be in (0, 1]; max_size must be positive.")
    n=len(baskets)
    if not n:
        raise ValueError("At least one basket is required.")
    counts=Counter(item for basket in baskets for item in basket)
    previous={frozenset([i]) for i,c in counts.items() if c/n>=min_support}
    result={items:counts[next(iter(items))]/n for items in previous}
    k=2
    while previous and k<=max_size:
        # Join only frequent (k-1)-itemsets sharing a prefix, then prune candidates
        # if any (k-1)-subset was not frequent.
        sorted_prev=sorted(tuple(sorted(s)) for s in previous)
        groups={}
        for s in sorted_prev:
            groups.setdefault(s[:-1],[]).append(s[-1])
        candidates=set()
        for prefix, suffixes in groups.items():
            for a,b in itertools.combinations(suffixes,2):
                union=frozenset((*prefix,a,b))
                if all(frozenset(sub) in previous for sub in itertools.combinations(union,k-1)):
                    candidates.add(union)
        if not candidates:
            break
        previous=set()
        for candidate in candidates:
            support=sum(candidate.issubset(b) for b in baskets)/n
            if support>=min_support:
                previous.add(candidate)
                result[candidate]=support
        k+=1
    return result

def rules(frequent, min_confidence=.28, min_lift=1.15, n_baskets=None):
    if not 0<=min_confidence<=1 or min_lift<0:
        raise ValueError("Confidence must be between 0 and 1, lift nonnegative.")
    rows=[]
    for itemset,support in frequent.items():
        if len(itemset)<2:
            continue
        for size in range(1,len(itemset)):
            for subset in itertools.combinations(sorted(itemset),size):
                lhs=frozenset(subset)
                rhs=itemset-lhs
                confidence=support/frequent[lhs]
                lift=confidence/frequent[rhs]
                if confidence>=min_confidence and lift>=min_lift:
                    rows.append({"antecedent":" + ".join(sorted(lhs)),"consequent":" + ".join(sorted(rhs)),
                                 "support":support,"confidence":confidence,"lift":lift,
                                 "basket_count":round(support*n_baskets) if n_baskets is not None else None})
    return pd.DataFrame(rows,columns=["antecedent","consequent","support","confidence","lift","basket_count"]).sort_values(
        ["lift","confidence","support","antecedent","consequent"],ascending=[False,False,False,True,True]).reset_index(drop=True)

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)

def run(data,output,min_support=.04,min_confidence=.28,min_lift=1.15,max_size=3):
    output.mkdir(parents=True,exist_ok=True)
    baskets=load_baskets(data)
    frequent=apriori(baskets,min_support,max_size)
    itemsets=pd.DataFrame([{"itemset":" + ".join(sorted(k)),"size":len(k),"support":v,
                            "basket_count":round(v*len(baskets))} for k,v in frequent.items()],
                          columns=["itemset","size","support","basket_count"])
    itemsets=itemsets.sort_values(["support","itemset"],ascending=[False,True])
    itemsets.to_csv(output/"frequent_itemsets.csv",index=False)
    rules_df=rules(frequent,min_confidence,min_lift,len(baskets))
    rules_df.to_csv(output/"association_rules.csv",index=False)
    singles=itemsets[itemsets["size"]==1].head(10).sort_values("support")
    fig,ax=plt.subplots(figsize=(7,4))
    ax.barh(singles.itemset,100*singles.support,color="#438E9A")
    ax.set(xlabel="Baskets containing item (%)",title="Most frequent products")
    save(fig,output/"top_products.png")
    pairs=itemsets[itemsets["size"]>=2].head(10).sort_values("support")
    fig,ax=plt.subplots(figsize=(9,5))
    ax.barh(pairs.itemset,100*pairs.support,color="#5476A6")
    ax.set(xlabel="Baskets containing entire itemset (%)",title="Frequent multi-item combinations")
    save(fig,output/"frequent_combinations.png")
    fig,ax=plt.subplots(figsize=(7,5))
    dots=ax.scatter(100*rules_df.support,100*rules_df.confidence,c=rules_df.lift,cmap="viridis",
                    s=48,alpha=.75,edgecolors="white",linewidth=.3)
    if not rules_df.empty:
        fig.colorbar(dots,ax=ax,label="Lift")
    else:
        ax.text(.5,.5,"No rules meet these thresholds",ha="center",transform=ax.transAxes)
    ax.set(xlabel="Support (%)",ylabel="Confidence (%)",title="Association rules: support vs. confidence")
    save(fig,output/"rules_scatter.png")
    summary={"data_file":data.name,"transactions":len(baskets),"distinct_products":len(set().union(*baskets)),
             "mean_basket_size":sum(map(len,baskets))/len(baskets),"min_support":min_support,
             "min_confidence":min_confidence,"min_lift":min_lift,"max_itemset_size":max_size,
             "frequent_itemsets":len(itemsets),"association_rules":len(rules_df)}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2)); print(rules_df.head(10).round(3).to_string(index=False))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data"/"grocery_demo.csv")
    p.add_argument("--output",type=Path,default=ROOT/"outputs")
    p.add_argument("--min-support",type=float,default=.04)
    p.add_argument("--min-confidence",type=float,default=.28)
    p.add_argument("--min-lift",type=float,default=1.15)
    p.add_argument("--max-size",type=int,default=3)
    a=p.parse_args()
    run(a.data,a.output,a.min_support,a.min_confidence,a.min_lift,a.max_size)
