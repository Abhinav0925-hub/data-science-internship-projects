# Market Basket Analysis

## Problem statement

Discover products frequently purchased together in a grocery store and use association rules to propose cross-selling, product placement and bundle experiments.

## Dataset

[`data/grocery_demo.csv`](data/grocery_demo.csv) is a reproducible synthetic dataset containing 2,400 transactions, 24 distinct products and 9,970 basket-item records (4.15 products per basket on average). It was generated with seed 72 and includes deliberately related product groups. No real customer information is included.

| Column | Description |
| --- | --- |
| transaction_id | Fictional basket identifier, shared by items in the same purchase |
| item | Product name |

To regenerate it: `python market-basket-analysis/generate_data.py`

For another dataset, export transaction data to a two-column CSV with one row per basket-item combination and these headers. Transaction quantities are treated as presence only; repeated items inside one basket are deduplicated.

## Apriori algorithm

1. Drop missing or blank transaction/product fields and duplicate basket-item rows.
2. Group all purchased items into unique sets per transaction.
3. Count frequent individual items meeting a 4% minimum support.
4. Join frequent itemsets to generate larger candidates, discarding any candidate with an infrequent subset (the Apriori principle).
5. Count candidate support and repeat up to three items per set.
6. Generate directional rules from frequent itemsets and retain confidence ≥ 28% and lift ≥ 1.15.

### Association rule metrics

For a rule A → B:

- **Support:** fraction of all baskets containing both A and B.
- **Confidence:** fraction of baskets containing A that also contain B.
- **Lift:** confidence divided by the overall support of B. Lift above 1 indicates a positive association, not causality.

## Results

| KPI | Actual demo output |
| --- | ---: |
| Transactions | 2,400 |
| Unique products | 24 |
| Average basket size | 4.15 |
| Frequent itemsets | 50 |
| Association rules | 61 |

![Most frequent products](outputs/top_products.png)

Milk occurs in 714 (29.75%) baskets, making it the most common item.

![Frequent product combinations](outputs/frequent_combinations.png)

![Rule support, confidence and lift](outputs/rules_scatter.png)

### Examples & business recommendations

| Rule | Support | Confidence | Lift | Proposed experiment |
| --- | ---: | ---: | ---: | --- |
| Onions + Rice → Beans | 6.50% | 83.42% | 4.53 | Offer beans alongside a rice-and-onion basket |
| Pasta → Tomato Sauce | 10.92% | 50.29% | 2.54 | Trial a pasta-and-sauce product bundle |
| Coffee → Biscuits | 8.96% | 49.43% | 2.73 | Show biscuits as an add-on for coffee |
| Bread → Milk | 15.25% | 64.44% | 2.17 | Test nearby shelf placement |

For example, 156 of 2,400 baskets contain onions, rice and beans. Of the baskets that contain onions and rice, approximately 83% also contain beans. The 4.53 lift compares that conditional frequency to the overall frequency of beans.

## Run the project

From the repository root after installing dependencies:

```bash
python market-basket-analysis/analyze.py
```

For a custom CSV and thresholds:

```bash
python market-basket-analysis/analyze.py --data path/to/transactions.csv --output path/to/results --min-support 0.04 --min-confidence 0.28 --min-lift 1.15 --max-size 3
```

Inspect the [frequent itemsets](outputs/frequent_itemsets.csv), [association rules](outputs/association_rules.csv) and [run summary](outputs/summary.json).

**Limitations:** Synthetic product associations are illustrative, not evidence of genuine purchasing behavior or increased profit. Validate rules on historical and future store data, check inventory and margins, and measure incremental sales with controlled tests. This educational implementation is intended for modest datasets; large catalogs require optimized mining and tighter thresholds.
