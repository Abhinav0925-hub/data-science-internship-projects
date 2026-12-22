# Data Science Internship Projects

Two end-to-end Python analytics projects, each including a dataset generator, analysis pipeline, saved figures, measured results and documentation.

| Project | Approach | Demonstration result |
| --- | --- | --- |
| [Customer Churn Prediction](customer-churn-prediction/) | Classification: logistic regression, random forest and gradient boosting | Selected model: 74.33% holdout accuracy, 51.27% recall, 0.767 ROC-AUC |
| [Market Basket Analysis](market-basket-analysis/) | Apriori frequent-itemset mining and association rules | 2,400 baskets, 50 frequent itemsets, 61 rules |

**Data transparency:** The included CSVs are generated synthetic datasets with fixed seeds. They demonstrate the entire workflow, not real customer or retail behavior. Both pipelines accept compatible replacement CSVs. Do not claim the results describe actual businesses.

## Quick start

Use Python 3.10 or newer. Open a terminal in the repository root.

```bash
python -m venv .venv
```

Activate the environment using the appropriate command:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- Windows Command Prompt: `.venv\Scripts\activate.bat`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python customer-churn-prediction/train.py
python customer-churn-prediction/predict.py --data customer-churn-prediction/examples/new_customers.csv
python market-basket-analysis/analyze.py
python -m unittest discover -s tests -v
```

The two projects' `outputs/` folders contain the regenerated results. The locally trained model is intentionally excluded from version control; run training to recreate it. See each project README for the detailed methodology, dataset format, interpretation and limitations.

## Repository structure

```text
data-science-internship-projects/
├── customer-churn-prediction/
│   ├── data/
│   ├── examples/
│   ├── outputs/
│   ├── generate_data.py
│   ├── train.py
│   ├── predict.py
│   └── README.md
├── market-basket-analysis/
│   ├── data/
│   ├── outputs/
│   ├── generate_data.py
│   ├── analyze.py
│   └── README.md
├── tests/test_projects.py
├── requirements.txt
└── README.md
```

Tested with Python 3.12, pandas 2.2, NumPy 2.3, scikit-learn 1.8 and Matplotlib 3.10. Seven unit tests passed.
