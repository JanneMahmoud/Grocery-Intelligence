# Grocery Intelligence: Big Data Analytics & Machine Learning
### Project Report — Instacart Market Basket Analysis

> **How to complete this report.** Everything here is written except the numbers that
> come from your run. Each `[fill: …]` tag names the file (in `outputs/tables/`,
> `outputs/figures/` or `models/`) that contains the value. The notebooks also print
> ready-to-paste findings (cells 6.3 and 9.5). Never type a number that is not in those files.

---

## 1. Problem

Online grocery customers buy many of the same products again and again. A retailer
that understands *what* is bought, *when*, *together with what*, and *which products a
customer will reorder next* can build a faster "buy it again" experience and better
recommendations.

**Questions**
- Big Data: most purchased products, demand by department/aisle, reorder rates, shopping
  times, basket sizes, products bought together.
- Machine Learning: can we predict which previously bought products a customer will
  include in their next order, which features matter, and how reliable is the model?

## 2. Dataset

| | |
|---|---|
| Name | Instacart Market Basket Analysis |
| Source | Zenodo record 2654444, DOI 10.5281/zenodo.2654444 (uploaded by Xiaoyu Wang, 2019) |
| Licence | CC BY 4.0 (Zenodo upload). Original data: Instacart, *The Instacart Online Grocery Shopping Dataset 2017*, released for non-commercial use |
| Files | aisles, departments, products, orders, order_products__prior, order_products__train |
| Size | [fill: `01_table_overview.csv` — rows per file] |

**Relationships.** `departments 1–* products *–1 aisles`; `products 1–* order_products *–1 orders`;
each order belongs to one anonymous `user_id`. `orders.eval_set` marks each customer's history
(`prior`), their latest order with products (`train`), or a latest order whose products are
hidden (`test`).

**Limitations.** No calendar dates, prices or demographics; `days_since_prior_order` is capped
at 30; every customer has 4–100 orders; day numbers 0–6 are undocumented.

## 3. Methodology

### 3.1 Data preprocessing (PySpark) — notebook 01, sections 1–2
- Loaded all six CSVs with **explicit schemas** (faster than schema inference and type-safe).
- **CSV parsing issue found and fixed:** Spark's default escape character mis-read product
  6816 (*Scotch Kids 5" Scissors*), leaving its aisle and department empty. Reading with
  `escape='"'` (standard CSV quoting) loads all 49,688 products exactly as in the file.
- Saved an unchanged Parquet copy of the raw data (columnar, compressed, faster to re-read).
- Checks: missing values, duplicates, validity rules, foreign keys with **Spark SQL**
  (`LEFT ANTI JOIN`), and one-train/test-order-per-customer.
  Results: [fill: `02_missing_values.csv`, `02_duplicates.csv`, `02_validity_checks.csv`,
  `02_relationship_checks.csv`].
- Cleaning decisions:
  - `days_since_prior_order` is missing exactly once per customer (first order). **Kept** and
    flagged with `is_first_order`; never imputed.
  - "missing" aisle/department kept as a labelled category.
  - Rows removed only when a rule was broken: [fill: `02_cleaning_log.csv`].
  - Before vs after: [fill: `02_quality_before_after.csv`].
- Analytical tables: `products_full`, `prior_order_details` (~32M rows, one per purchased
  item), `train_order_details`, `prior_orders_summary` (one row per order).

### 3.2 How Spark was used
| Spark feature | Where |
|---|---|
| DataFrames + explicit schemas | loading all files |
| Filters / `withColumn` / `when` | cleaning, validity rules, shopper groups |
| Joins (incl. broadcast joins) | building `prior_order_details`, ML feature table |
| `groupBy` aggregations | every statistic, all dashboard tables |
| Spark SQL | relationship checks, orders-without-items |
| Spark MLlib FP-Growth | Market Basket Analysis on all prior baskets |
| Sampling (`sample` with seed) | boxplot/correlation samples, ML customer sample |
| Parquet | all intermediate results |

Configuration for a 16 GB laptop: `local[*]`, 8 GB driver memory, 32 shuffle partitions.

### 3.3 Exploratory analysis — notebook 01, sections 3–6
Product demand, reorder analysis, customer behaviour, time analysis, correlation.
Figures: `outputs/figures/3_*` to `6_*`.

### 3.4 Market Basket Analysis
FP-Growth with `minSupport = 0.001` (≈ 3,200 orders) and `minConfidence = 0.05`.
Support, confidence and lift are reported for every rule.

### 3.5 Machine Learning — notebook 02
- **Task:** binary classification of (customer, product) pairs. Label = product appears in the
  customer's `train` order.
- **Features (18 numeric + department):** customer habits, product popularity/reorder rate,
  customer-product history (times bought, order rate, recency), next-order timing.
  All history comes from prior orders only; the next order contributes only its timing.
- **Sampling:** the feature table is built by Spark for all train customers; a reproducible
  sample of 12,000 customers (seed 42) is used for Spark MLlib training.
- **Split:** 70/15/15 **by customer** (Spark `randomSplit` on customer ids) — no customer in two sets.
- **Pipeline:** median/most-frequent imputation, standard scaling, one-hot encoding — fitted
  on training data only, saved together with the model.
- **Models (Spark MLlib):** Logistic Regression, Random Forest, Gradient-Boosted Trees. Default baselines,
  then randomised search (8 combinations, 3-fold customer-based CrossValidator, scoring = PR-AUC).
- **Imbalance:** no resampling; PR-AUC/F1 metrics, threshold chosen on validation,
  balanced class weights (`weightCol`) as a tuning option.
- **XAI:** SHAP (TreeExplainer / LinearExplainer), one-hot department contributions summed.

## 4. Results

### 4.1 Big Data findings
[fill: paste the findings printed by notebook 01, cell 6.3 (also in `kpis.json`)]

Key numbers: total orders, customers, average basket, reorder rate — [fill: `kpis.json`].
Top products [fill: `product_stats.csv` top 10]; departments [fill: `department_stats.csv`];
shopper groups [fill: `shopper_cadence_groups.csv`].

### 4.2 Market Basket Analysis
Frequent pairs [fill: `mba_itemsets.csv`, top 5]; strongest rules by lift
[fill: `mba_rules.csv`, top 5]; number of rules [fill: `kpis.json → mba`].

### 4.3 Machine Learning
| Model | Version | Val PR-AUC | Val F1 | Train time (s) | Size (MB) |
|---|---|---|---|---|---|
| [fill: `ml_model_comparison.csv`] | | | | | |

Selected model: [fill: `models/model_metadata.json → model_name`].
Test results (used once): [fill: `ml_val_vs_test.csv`]. Confusion matrix: `12_2_test_evaluation.png`.
Feature-set comparison: [fill: `ml_feature_ablation.csv`].
Error analysis: [fill: `ml_error_by_times_bought.csv`]. Reliability: Brier score and
calibration verdict [fill: `model_metadata.json`].

### 4.4 Explainability
Top features: [fill: `ml_shap_importance.csv`, top 5]. Summary plot `13_1_shap_summary.png`,
local examples `13_2_shap_local_examples.png`. Domain check: [fill: directions printed by
notebook 02 cell 13.3 — do they match grocery common sense?]. Limitation: the model can only
rank products the customer bought before.

## 5. Dashboard

Streamlit multipage app (`streamlit run app/app.py`):
- **Overview** — KPI cards, order activity, department donut, ML summary, basket pairs and
  network, shopper groups, product recommendations; filters: department, day, hours.
- **Big Data Analysis** — product demand (department/aisle filters), reorders, customer
  behaviour, day×hour heatmap, Market Basket explorer (lift/confidence filters, network,
  "frequently bought with"), data quality.
- **Machine Learning** — model comparison, test evaluation, calibration, error analysis, SHAP.
- **Predictions & Recommendations** — choose a test customer, rank their products,
  compare with the real next order, SHAP explanation, complementary products from FP-Growth.
- **About** — dataset attribution, methods, limitations.

The app reads only small prepared files and the saved pipeline (cached), so it stays fast.

## 6. Conclusion
[fill: 4–6 sentences — the main business findings, the selected model and its test F1 /
PR-AUC, what the explanations show, and future work.]

**Future work:** cold-start recommendations (products never bought), a model that predicts
"no reorder at all" baskets, probability calibration, deploying the app online.

---

## Appendix — Presentation / demo guide (10–12 minutes)

| Time | Show | Say |
|---|---|---|
| 0:00 | Overview page | The problem, the dataset (3.4M orders), the two parts |
| 1:30 | VS Code: notebook 01, cells 1.2 and 2.4 | Spark loads the raw files; quality and key checks with Spark SQL; the product 6816 parsing fix |
| 3:00 | Big Data page → Product Demand, Reorders | Change the department filter; 2–3 findings |
| 4:30 | Big Data page → Shopping Times, Market Basket | Heatmap; raise the lift slider; "frequently bought with" |
| 6:00 | Machine Learning page | Problem definition, leakage prevention, customer split, baseline vs tuned, test metrics |
| 8:00 | Explainability tab | Top SHAP features in plain words |
| 9:00 | Predictions page | Pick a customer → Generate → green cards = real reorders → explain one product → complementary products |
| 10:30 | About page | Limitations and future work |

**Likely questions.** Why PR-AUC and not accuracy? (imbalance) · How did you avoid leakage?
(prior-only features, customer split, untouched test set) · Why sample for ML? (training and tuning
have to fit a 16 GB laptop; Spark built features on all data) · Why these FP-Growth thresholds?
(frequent enough to be reliable, fast on a laptop) · Are scores probabilities? (see calibration).
