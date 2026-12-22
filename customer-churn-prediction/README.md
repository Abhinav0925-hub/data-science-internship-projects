# Customer Churn Prediction

## Problem statement

Identify telecom customers who are likely to discontinue their service and demonstrate how a retention team could prioritize follow-up. This is a supervised binary classification task: churned (1) or retained (0).

## Dataset

[`data/telecom_demo.csv`](data/telecom_demo.csv) contains 3,000 synthetic customer records; 985 (32.83%) are labeled as churned. Created with NumPy using seed 42; no real customer data is included.

| Column | Description |
| --- | --- |
| customerID | Fictional unique identifier (not used as a model input) |
| tenure | Months with the service |
| Contract | Month-to-month, one year or two year |
| InternetService | DSL, fiber optic or no internet |
| TechSupport | Whether technical support is included |
| PaymentMethod | Payment method |
| MonthlyCharges | Monthly service charge (simulated units) |
| TotalCharges | Cumulative service charge (simulated units) |
| Churn | Yes or No outcome |

To regenerate the dataset: `python customer-churn-prediction/generate_data.py`

The loader also accepts a compatible telecom CSV using these column names, such as the [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). Any additional columns are ignored. The IBM file is not bundled or used for the reported results. Obtain the data separately and review its usage terms.

## Methodology

1. **Clean data:** validate required columns and target labels, reject duplicate customer IDs, coerce numeric fields and retain missing feature values for imputation.
2. **Split:** stratified 80% training (2,400) / 20% test (600); seed 42. EDA uses the training partition.
3. **Preprocess:** median imputation and standard scaling for numeric columns; most-frequent imputation and one-hot encoding for categorical columns. Fit all preprocessing inside each model pipeline to avoid leakage.
4. **Train:** compare logistic regression, random forest and gradient boosting. Five-fold stratified cross-validation on the training partition selects the highest mean ROC-AUC model.
5. **Evaluate:** report holdout accuracy, recall, precision, F1 and ROC-AUC at a fixed decision threshold of 0.5 where applicable.
6. **Predict:** save the selected pipeline locally and score unseen rows with `predict.py`.

### Exploratory data analysis

![Customer outcome and churn by contract](outputs/eda.png)

Training customers with month-to-month contracts had a 45.0% churn rate compared with 19.6% for one-year contracts and 13.7% for two-year contracts. These patterns are deliberately built into the synthetic generator.

![Tenure distribution](outputs/tenure.png)

### Model comparison

| Model | Training CV ROC-AUC | Holdout accuracy | Holdout recall | Holdout precision | Holdout F1 | Holdout ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (selected) | 0.787 | 74.33% | 51.27% | 63.52% | 0.567 | 0.767 |
| Random Forest | 0.759 | 74.00% | 51.27% | 62.73% | 0.564 | 0.771 |
| Gradient Boosting | 0.768 | 74.83% | 52.79% | 64.20% | 0.579 | 0.766 |

The majority-class holdout accuracy baseline was 67.17%. Logistic regression was selected using training cross-validation—not the test set—even though random forest had a slightly higher holdout AUC.

![ROC curves](outputs/roc_curves.png)

![Selected model confusion matrix](outputs/confusion_matrix.png)

The selected model misses roughly half of the actual churn cases at threshold 0.5. In a real project, use training-validation data and business costs to choose a higher-recall threshold before final testing.

![Top model features](outputs/feature_importance.png)

The largest absolute coefficients include month-to-month contract, two-year contract and tenure. Feature weights represent predictive associations, not causal effects.

## Run the project

From the repository root after installing dependencies:

```bash
python customer-churn-prediction/train.py
python customer-churn-prediction/predict.py --data customer-churn-prediction/examples/new_customers.csv
```

To use your own compatible CSV:

```bash
python customer-churn-prediction/train.py --data path/to/telco.csv --output path/to/results
```

The optional XGBoost candidate can be enabled with `python -m pip install xgboost` and `python customer-churn-prediction/train.py --xgboost`. XGBoost was not installed in the test environment, so the reported results cover the three tested scikit-learn classifiers.

## Outputs and business interpretation

- [Cross-validation results](outputs/cross_validation.csv), [holdout metrics](outputs/test_metrics.csv), [feature importance](outputs/feature_importance.csv) and [summary](outputs/summary.json).
- [Example predictions](outputs/example_predictions.csv): fictional profiles scored using the selected pipeline.
- A retention team could validate whether newer or month-to-month customers benefit from support outreach or flexible longer-term plans.
- Avoid presenting model scores as certainties; use human review and monitor performance with new data.

**Limitations:** Synthetic records do not establish production accuracy, fairness, causal relationships or retention ROI. Real deployment requires consented or appropriately anonymized historical data, reliable outcome definitions, temporal validation, calibration and monitoring.
