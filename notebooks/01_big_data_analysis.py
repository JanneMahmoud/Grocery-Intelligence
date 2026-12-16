# %% [markdown]
# # Grocery Intelligence — Part 1: Big Data Analysis with PySpark
#
# Run the cells from top to bottom in VS Code (click **Run Cell** above each `# %%`,
# or press **Shift+Enter**). Results appear in the Interactive Window.
#
# This file covers:
# 1. Data Collection        — load and inspect the six original CSV files
# 2. Data Preprocessing     — quality checks, cleaning, analytical tables
# 3. Product & Reorder Analysis
# 4. Customer Behaviour & Time Analysis
# 5. Market Basket Analysis (FP-Growth)
# 6. Relationships, Correlation & Key Findings
#
# Sections 3-6 read the Parquet files saved in section 2, so after the first full
# run you can restart from cell 0 + cell 3.0 without repeating the preprocessing.

# %% 0. Setup
# Find the project root (the folder that contains "src") so the imports work
# whether you run this file from VS Code or from a terminal.
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "src").exists() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.sql import functions as F

from src.config import RAW_FILES, TABLES_DIR, get_spark
from src import data_processing as dp

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 80)


def save_table(df, name):
    """Print a small pandas table and save it to outputs/tables/<name>.csv."""
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    print(df.to_string(index=False))


spark = get_spark()
print("Spark version:", spark.version)
print("Spark UI (watch jobs while they run):", spark.sparkContext.uiWebUrl)

# %% [markdown]
# ## 1. Data Collection
#
# **Dataset:** Instacart Market Basket Analysis
# **Source used:** Zenodo record 2654444 — https://zenodo.org/records/2654444
# (DOI 10.5281/zenodo.2654444, uploaded by Xiaoyu Wang, 30 April 2019, licence CC BY 4.0).
#
# **Original origin:** the data was first published by Instacart in 2017 as
# "The Instacart Online Grocery Shopping Dataset 2017" (used in the Kaggle competition
# *Instacart Market Basket Analysis*). Instacart's original release had its own
# terms of use (non-commercial); the Zenodo re-upload is CC BY 4.0. We cite both and
# use the data for non-commercial university work only.
#
# **Known limitations (to be confirmed below):**
# * No calendar dates — only day of week, hour and days since the previous order.
# * No prices, so no revenue/sales metrics are possible.
# * No customer demographics.
# * `days_since_prior_order` is capped at 30.
# * Every customer in the dataset has between 4 and 100 orders, so very new
#   customers are not represented.
# * The "test" orders have no product data (hidden for the Kaggle competition).

# %% 1.1 Load Dataset
# Spark reads lazily: this cell only records WHERE the data is and its schema.
# Nothing is read from disk until we ask for a result (count, show, ...).
tables = dp.load_raw_tables(spark)
for name, path in RAW_FILES.items():
    print(f"{name:<22} {path}")

# %% 1.2 Inspect Dataset — schemas and dimensions
for name, df in tables.items():
    print(f"\n===== {name} =====")
    df.printSchema()

overview = dp.table_overview(tables)
save_table(overview, "01_table_overview")

# %% 1.3 Save an unchanged Parquet copy of the raw data
# Takes a few minutes the first time (it reads the full 577 MB prior file).
# From here on we work with the Parquet copies — the CSVs stay untouched.
tables = dp.raw_to_parquet(spark, tables)
print("Raw tables saved as Parquet in data/processed/raw_*.parquet")

# %% 1.4 Sample Records
# .show() prints the first rows; .sample() picks RANDOM rows from the whole table.
for name, df in tables.items():
    print(f"\n===== {name}: first 5 rows =====")
    df.show(5, truncate=False)

print("===== orders: 5 random rows =====")
tables["orders"].sample(fraction=0.0001, seed=42).limit(5).show()

# %% 1.5 Statistics and unique values
print("Summary statistics of orders:")
tables["orders"].drop("order_id", "user_id").summary("count", "mean", "stddev", "min", "50%", "max").show()

print("Summary statistics of prior order items:")
tables["order_products_prior"].select("add_to_cart_order", "reordered").summary().show()

unique_counts = pd.DataFrame([
    {"what": "customers (user_id)", "unique": tables["orders"].select("user_id").distinct().count()},
    {"what": "orders (order_id)", "unique": tables["orders"].select("order_id").distinct().count()},
    {"what": "products in catalogue", "unique": tables["products"].count()},
    {"what": "products ever ordered (prior)",
     "unique": tables["order_products_prior"].select("product_id").distinct().count()},
    {"what": "aisles", "unique": tables["aisles"].count()},
    {"what": "departments", "unique": tables["departments"].count()},
])
save_table(unique_counts, "01_unique_counts")

print("\nOrders per eval_set:")
tables["orders"].groupBy("eval_set").count().orderBy("eval_set").show()

print("Orders per customer (min / median / max):")
(tables["orders"].groupBy("user_id").agg(F.max("order_number").alias("n_orders"))
    .agg(F.min("n_orders").alias("min"), F.percentile_approx("n_orders", 0.5).alias("median"),
         F.max("n_orders").alias("max"))
    .show())

# %% [markdown]
# ## 2. Data Preprocessing

# %% 2.1 Missing Values
missing = pd.concat([dp.missing_values_report(df, name) for name, df in tables.items()])
save_table(missing, "02_missing_values")

# %% 2.2 Duplicates
# For order_products, a duplicate means the SAME product twice in the SAME order.
# The same product in different orders is a normal repeat purchase.
duplicates = pd.DataFrame([dp.duplicate_report(df, name) for name, df in tables.items()])
save_table(duplicates, "02_duplicates")

# %% 2.3 Invalid or Inconsistent Values
validity = dp.validity_report(tables)
save_table(validity, "02_validity_checks")

# %% 2.4 Key Relationships (checked with Spark SQL)
# Relationships:  departments 1-* products *-1 aisles
#                 products 1-* order_products *-1 orders *-1 user_id
relationships = dp.relationship_report(spark, tables)
save_table(relationships, "02_relationship_checks")

print("\nOrders with no product rows, per eval_set:")
items_check = dp.orders_without_items(spark, tables)
save_table(items_check, "02_orders_without_items")

# %% 2.5 A closer look at two special cases
# (a) days_since_prior_order: is it really capped at 30?
print("Orders by days_since_prior_order (last values):")
(tables["orders"].groupBy("days_since_prior_order").count()
    .orderBy(F.col("days_since_prior_order").desc_nulls_last()).show(5))

# (b) The 'missing' aisle and department: how many products / purchases?
missing_dept_id = tables["departments"].filter(F.col("department") == "missing").first()["department_id"]
missing_products = tables["products"].filter(F.col("department_id") == missing_dept_id)
n_missing_items = (tables["order_products_prior"]
                   .join(missing_products.select("product_id"), "product_id", "left_semi").count())
print(f"Products in the 'missing' department: {missing_products.count():,}")
print(f"Prior purchases of those products:   {n_missing_items:,}")
missing_products.show(5, truncate=False)

# %% 2.6 Cleaning
# Rules (each removes rows ONLY if the problem actually exists):
#  * orders: drop impossible day/hour values and rows without ids
#  * orders: keep null days_since_prior_order (= first order) and add is_first_order
#  * products: trim names; keep 'missing' aisle/department as a labelled category
#  * order items: drop orphans and the same product twice in one order
clean_tables, cleaning_log = dp.clean_all(tables)
save_table(cleaning_log, "02_cleaning_log")

# %% 2.7 Build and Save Analytical Tables
products_full = dp.build_products_full(
    clean_tables["products"], clean_tables["aisles"], clean_tables["departments"])

dp.save_parquet(clean_tables["orders"], "orders")
dp.save_parquet(products_full, "products_full")
dp.save_parquet(clean_tables["order_products_prior"], "order_products_prior")
dp.save_parquet(clean_tables["order_products_train"], "order_products_train")

# The main joined table for analysis: ~32M rows (one per purchased item)
prior_details = dp.build_order_details(
    clean_tables["order_products_prior"], clean_tables["orders"], products_full)
dp.save_parquet(prior_details, "prior_order_details")

train_details = dp.build_order_details(
    clean_tables["order_products_train"], clean_tables["orders"], products_full)
dp.save_parquet(train_details, "train_order_details")
print("Saved cleaned tables to data/processed/")

# %% 2.8 Data Quality: Before vs After Cleaning
saved = {name: dp.load_parquet(spark, name) for name in
         ["orders", "order_products_prior", "order_products_train"]}
saved["products"] = dp.load_parquet(spark, "products_full")

before = dp.quality_summary(
    {k: tables[k] for k in ["orders", "products", "order_products_prior", "order_products_train"]},
    "before")
after = dp.quality_summary(saved, "after")
quality = pd.concat([before, after]).sort_values(["table", "stage"], ascending=[True, False])
save_table(quality, "02_quality_before_after")

# The joined table must have exactly as many rows as the cleaned prior items
n_details = dp.load_parquet(spark, "prior_order_details").count()
n_prior = saved["order_products_prior"].count()
print(f"\nprior_order_details rows: {n_details:,}  |  cleaned prior items: {n_prior:,}  "
      f"|  match: {n_details == n_prior}")

# %% 2.9 Data Dictionary
save_table(dp.data_dictionary(), "02_data_dictionary")

# %% 2.10 Preview of the main analytical table
dp.load_parquet(spark, "prior_order_details").show(5, truncate=False)

# %% [markdown]
# ## 3. Product & Reorder Analysis
# All statistics below are computed by Spark on the FULL ~32M prior items.
# Only the small results are brought into pandas for printing and plotting.

# %% 3.0 Load the processed tables
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from src import big_data_analysis as bda
from src import viz
from src.config import OTHER_GREY, SERIES

details = dp.load_parquet(spark, "prior_order_details")
orders = dp.load_parquet(spark, "orders")
products_full = dp.load_parquet(spark, "products_full")

# Order-level table (one row per prior order). Computed once and saved,
# because many analyses below reuse it.
dp.save_parquet(bda.order_level_table(details), "prior_orders_summary")
order_table = dp.load_parquet(spark, "prior_orders_summary")
print(f"Prior items: {details.count():,} | prior orders with items: {order_table.count():,}")

# %% 3.1 Product Demand — which products are bought most and least?
product_stats = bda.product_stats(details).toPandas()      # <= ~50K rows: safe for pandas
product_stats.to_csv(TABLES_DIR / "product_stats.csv", index=False)

print("Top 10 most purchased products:")
print(product_stats.head(10)[["product_name", "department", "purchases", "reorder_rate"]].to_string(index=False))
print("\nLeast purchased products (bought at least once):")
print(product_stats.tail(10)[["product_name", "department", "purchases"]].to_string(index=False))

top10 = product_stats.head(10).iloc[::-1]
fig, ax = viz.new_figure(9, 5)
ax.barh(top10["product_name"].map(viz.short), top10["purchases"], color=SERIES[0], height=0.6)
ax.xaxis.set_major_formatter(FuncFormatter(viz.thousands))
ax.set_title("Top 10 most purchased products")
ax.set_xlabel("Times purchased (prior orders)")
viz.save_figure(fig, "3_1_top_products")

# %% 3.1b Demand by department and aisle
dept_stats = bda.group_stats(details, ["department"]).toPandas()
aisle_stats = bda.group_stats(details, ["department", "aisle"]).toPandas()
save_table(dept_stats, "department_stats")
aisle_stats.to_csv(TABLES_DIR / "aisle_stats.csv", index=False)

d = dept_stats.iloc[::-1]
fig, ax = viz.new_figure(9, 6)
ax.barh(d["department"], d["purchases"], color=SERIES[0], height=0.6)
ax.xaxis.set_major_formatter(FuncFormatter(viz.thousands))
ax.set_title("Purchases by department")
ax.set_xlabel("Items purchased")
viz.save_figure(fig, "3_1_departments")

a = aisle_stats.head(15).iloc[::-1]
fig, ax = viz.new_figure(9, 5.5)
ax.barh(a["aisle"], a["purchases"], color=SERIES[2], height=0.6)
ax.xaxis.set_major_formatter(FuncFormatter(viz.thousands))
ax.set_title("Top 15 aisles by purchases")
viz.save_figure(fig, "3_1_aisles")

# %% 3.2 Reorder Analysis — how loyal are customers to products?
reorder_info = bda.reorder_overview(details)
print(f"Overall reorder rate (all prior items):     {reorder_info['reorder_rate_all']:.1%}")
print(f"Reorder rate excluding customers' 1st order: {reorder_info['reorder_rate_orders_2_plus']:.1%}")

# Rates are only meaningful for products bought often enough
MIN_PURCHASES = 1000
frequent = product_stats[product_stats["purchases"] >= MIN_PURCHASES]
print(f"\nMost reordered products (min {MIN_PURCHASES:,} purchases):")
print(frequent.nlargest(10, "reorder_rate")[["product_name", "purchases", "reorder_rate"]].to_string(index=False))
print("\nLeast reordered products (same minimum):")
print(frequent.nsmallest(10, "reorder_rate")[["product_name", "purchases", "reorder_rate"]].to_string(index=False))

d = dept_stats.sort_values("reorder_rate")
fig, ax = viz.new_figure(9, 6)
ax.barh(d["department"], d["reorder_rate"], color=SERIES[2], height=0.6)
ax.axvline(reorder_info["reorder_rate_all"], color=SERIES[0], linestyle="--", linewidth=1.5,
           label=f"Overall {reorder_info['reorder_rate_all']:.1%}")
ax.set_title("Reorder rate by department")
ax.set_xlabel("Share of items that were reorders")
ax.legend(loc="lower right")
viz.save_figure(fig, "3_2_reorder_by_department")

# %% 3.2b Reorder behaviour by shopping history and cart position
by_order_number = bda.reorder_by_order_number(details).toPandas()
by_cart_position = bda.reorder_by_cart_position(details).toPandas()
by_order_number.to_csv(TABLES_DIR / "reorder_by_order_number.csv", index=False)
by_cart_position.to_csv(TABLES_DIR / "reorder_by_cart_position.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(by_order_number["order_number"], by_order_number["reorder_rate"], color=SERIES[0], linewidth=2)
axes[0].set_title("Reorder rate vs. customer's order number")
axes[0].set_xlabel("Order number (1 = first order)")
axes[0].set_ylabel("Reorder rate")
axes[1].plot(by_cart_position["add_to_cart_order"], by_cart_position["reorder_rate"], color=SERIES[1], linewidth=2)
axes[1].set_title("Reorder rate vs. position in cart")
axes[1].set_xlabel("Add-to-cart position")
viz.save_figure(fig, "3_2_reorder_history_and_cart")

# %% [markdown]
# ## 4. Customer Behaviour & Time Analysis

# %% 4.1 Customers, orders and basket size
kpis = bda.basic_kpis(orders, order_table)
kpis.update(reorder_info)
for key, value in kpis.items():
    print(f"{key:<30} {value:,}" if isinstance(value, int) else f"{key:<30} {value}")

orders_per_user = bda.value_distribution(bda.orders_per_customer(orders), "n_orders").toPandas()
basket_dist = bda.value_distribution(order_table, "basket_size").toPandas()
days_dist = bda.value_distribution(orders.filter(F.col("days_since_prior_order").isNotNull()),
                                   "days_since_prior_order").toPandas()
orders_per_user.to_csv(TABLES_DIR / "orders_per_customer_distribution.csv", index=False)
basket_dist.to_csv(TABLES_DIR / "basket_size_distribution.csv", index=False)
days_dist.to_csv(TABLES_DIR / "days_between_orders_distribution.csv", index=False)

print("\nMost common basket sizes:")
print(basket_dist.nlargest(5, "count").to_string(index=False))

# Histograms built from Spark counts (no raw rows pulled into Python)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
b = basket_dist[basket_dist["basket_size"] <= 50]
axes[0].bar(b["basket_size"], b["count"], color=SERIES[0], width=0.8)
axes[0].set_title("Basket size distribution (≤ 50 items shown)")
axes[0].set_xlabel("Items in order")
axes[0].yaxis.set_major_formatter(FuncFormatter(viz.thousands))
axes[1].bar(orders_per_user["n_orders"], orders_per_user["count"], color=SERIES[1], width=0.8)
axes[1].set_title("Orders per customer")
axes[1].set_xlabel("Number of orders")
axes[1].yaxis.set_major_formatter(FuncFormatter(viz.thousands))
viz.save_figure(fig, "4_1_basket_and_orders_hist")

# %% 4.2 Boxplot and outliers of basket size (IQR rule)
# A boxplot needs individual values, so we use a reproducible 200,000-order sample.
order_sample = bda.sample_to_pandas(order_table, 200_000)
q1, q3 = order_sample["basket_size"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
share_out = (order_sample["basket_size"] > upper).mean()
print(f"Basket size Q1={q1:.0f}, Q3={q3:.0f}, IQR upper fence={upper:.1f}")
print(f"Orders above the fence (sample): {share_out:.1%} | skewness: {order_sample['basket_size'].skew():.2f}")
print("Decision: KEEP these orders. Large baskets are real shopping trips (e.g. a weekly stock-up), "
      "not data errors, and they matter for basket and reorder analysis.")

fig, ax = viz.new_figure(9, 3)
ax.boxplot(order_sample["basket_size"], vert=False, widths=0.5, patch_artist=True,
           boxprops=dict(facecolor=SERIES[0], color=SERIES[0]), medianprops=dict(color="#F4EBD5"),
           flierprops=dict(marker="o", markersize=3, markerfacecolor=OTHER_GREY, markeredgecolor="none"))
ax.set_title("Basket size boxplot (200K-order sample)")
ax.set_xlabel("Items in order")
ax.set_yticks([])
viz.save_figure(fig, "4_2_basket_boxplot")

# %% 4.3 Days between orders and shopper-frequency groups
fig, ax = viz.new_figure(10, 4.5)
ax.bar(days_dist["days_since_prior_order"], days_dist["count"], color=SERIES[1], width=0.8)
ax.yaxis.set_major_formatter(FuncFormatter(viz.thousands))
ax.set_title("Days since previous order (30 = '30 or more')")
ax.set_xlabel("Days")
viz.save_figure(fig, "4_3_days_between_orders")

user_cadence, cadence_summary = bda.shopper_cadence(orders, order_table)
dp.save_parquet(user_cadence, "user_cadence")
cadence_summary = cadence_summary.toPandas()
order_labels = [label for _, _, label in bda.CADENCE_GROUPS]
cadence_summary["order"] = cadence_summary["cadence_group"].map({l: i for i, l in enumerate(order_labels)})
cadence_summary = cadence_summary.sort_values("order").drop(columns="order")
save_table(cadence_summary, "shopper_cadence_groups")

fig, ax = viz.new_figure(9, 4)
ax.bar(cadence_summary["cadence_group"], cadence_summary["share_pct"], color=SERIES[0], width=0.6)
for x, y in zip(cadence_summary["cadence_group"], cadence_summary["share_pct"]):
    ax.text(x, y + 0.5, f"{y:.1f}%", ha="center", color="#F4EBD5")
ax.set_title("Customers by shopping frequency (rule-based groups)")
ax.set_ylabel("% of customers")
viz.save_figure(fig, "4_3_shopper_frequency_groups")

# %% 4.4 Time-based analysis — when do customers shop?
day_hour = bda.orders_by_day_hour(order_table).toPandas()
day_hour.to_csv(TABLES_DIR / "orders_by_day_hour.csv", index=False)
dept_day_hour = bda.items_by_department_day_hour(details).toPandas()
dept_day_hour.to_csv(TABLES_DIR / "items_by_department_day_hour.csv", index=False)

by_day = day_hour.groupby("order_dow")["orders"].sum()
by_hour = day_hour.groupby("order_hour_of_day")["orders"].sum()
print("Orders by day of week:\n", by_day.to_string())
print(f"\nBusiest day: Day {by_day.idxmax()} | busiest hour: {by_hour.idxmax()}:00")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].bar([f"Day {d}" for d in by_day.index], by_day.values, color=SERIES[0], width=0.6)
axes[0].set_title("Orders by day of week")
axes[0].yaxis.set_major_formatter(FuncFormatter(viz.thousands))
axes[1].plot(by_hour.index, by_hour.values, color=SERIES[1], linewidth=2, marker="o", markersize=4)
axes[1].set_title("Orders by hour of day")
axes[1].set_xlabel("Hour")
axes[1].yaxis.set_major_formatter(FuncFormatter(viz.thousands))
viz.save_figure(fig, "4_4_orders_by_day_and_hour")

grid = day_hour.pivot(index="order_dow", columns="order_hour_of_day", values="orders")
fig, ax = viz.new_figure(12, 4)
im = ax.imshow(grid.values, aspect="auto", cmap=viz.BRASS_CMAP)
ax.set_yticks(range(7), [f"Day {d}" for d in grid.index])
ax.set_xticks(range(0, 24, 2), range(0, 24, 2))
ax.set_xlabel("Hour of day")
ax.grid(False)
ax.set_title("Orders by day and hour")
fig.colorbar(im, ax=ax, label="Orders")
viz.save_figure(fig, "4_4_day_hour_heatmap")

# %% [markdown]
# ## 5. Market Basket Analysis (FP-Growth)
#
# **Question:** which products are bought together in the same order?
#
# * **Support** = share of all orders that contain the item combination
# * **Confidence (A → B)** = of the orders containing A, the share that also contain B
# * **Lift (A → B)** = confidence ÷ (share of orders containing B).
#   Lift > 1 means A and B appear together MORE than chance.
#
# **Thresholds.** `MIN_SUPPORT = 0.001` keeps combinations found in at least 0.1% of
# orders (about 3,200 of the ~3.2M baskets) — frequent enough to be a real pattern, and it
# keeps FP-Growth fast and within laptop memory. Lower values (e.g. 0.0001) create
# far more, mostly rare, combinations and much longer run times.
# `MIN_CONFIDENCE = 0.05` keeps rules where B appears in at least 5% of A's orders.

# %% 5.1 Build the baskets (one set of products per order) — all prior orders
MIN_SUPPORT = 0.002
MIN_CONFIDENCE = 0.05

baskets = bda.build_baskets(dp.load_parquet(spark, "order_products_prior")).cache()
n_baskets = baskets.count()
print(f"Baskets: {n_baskets:,} | an itemset needs >= {int(MIN_SUPPORT * n_baskets):,} orders")

# %% 5.2 Run FP-Growth (the slowest cell of this notebook - a few minutes)
import time

start = time.time()
freq_itemsets, rules = bda.run_fpgrowth(baskets, MIN_SUPPORT, MIN_CONFIDENCE)
freq_itemsets = freq_itemsets.cache()
print(f"Frequent itemsets: {freq_itemsets.count():,} | rules: {rules.count():,} "
      f"| time: {time.time() - start:.0f}s")

# %% 5.3 Frequent product combinations
names = dict(products_full.select("product_id", "product_name").toPandas().values)
itemsets = bda.itemsets_table(freq_itemsets, names, n_baskets)
itemsets.to_csv(TABLES_DIR / "mba_itemsets.csv", index=False)
print("Top 15 product combinations (2+ products):")
print(itemsets.head(15)[["products", "freq", "support"]].to_string(index=False))

# %% 5.4 Association rules
rules_pdf = bda.rules_table(rules, freq_itemsets, names, n_baskets)
rules_pdf.to_csv(TABLES_DIR / "mba_rules.csv", index=False)
print(f"Rules with lift > 1: {(rules_pdf['lift'] > 1).sum()} of {len(rules_pdf)}")
print("\nStrongest rules by lift:")
print(rules_pdf.head(15)[["antecedent_names", "consequent_names", "support", "confidence", "lift"]]
      .to_string(index=False))

# %% 5.5 Visualise the strongest pairs
top_pairs = itemsets[itemsets["size"] == 2].head(12).iloc[::-1]
fig, ax = viz.new_figure(10, 5.5)
ax.barh(top_pairs["products"].map(lambda t: viz.short(t, 60)), top_pairs["support"] * 100, color=SERIES[0], height=0.6)
ax.set_title("Most frequent product pairs")
ax.set_xlabel("Support (% of all orders)")
viz.save_figure(fig, "5_top_pairs")

top_rules = rules_pdf.head(12).iloc[::-1]
labels = top_rules["antecedent_names"].map(viz.short) + "  →  " + top_rules["consequent_names"].map(viz.short)
fig, ax = viz.new_figure(11, 5.5)
ax.barh(labels, top_rules["lift"], color=SERIES[2], height=0.6)
ax.axvline(1, color=OTHER_GREY, linestyle="--")
ax.set_title("Association rules with the highest lift")
ax.set_xlabel("Lift (1 = no association)")
viz.save_figure(fig, "5_top_rules_lift")
baskets.unpersist()

# %% [markdown]
# ## 6. Relationships, Correlation & Key Findings

# %% 6.1 Correlation between order-level features (200K-order sample)
corr_cols = ["basket_size", "reorder_ratio", "order_number", "days_since_prior_order",
             "order_hour_of_day", "order_dow"]
corr = order_sample[corr_cols].corr(method="spearman").round(2)
corr.to_csv(TABLES_DIR / "order_feature_correlation.csv")
print(corr.to_string())

fig, ax = viz.new_figure(7.5, 6)
im = ax.imshow(corr.values, cmap="BrBG", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=45, ha="right")
ax.set_yticks(range(len(corr_cols)), corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=9, color="#20201E")
ax.grid(False)
ax.set_title("Spearman correlation (order level)")
fig.colorbar(im, ax=ax)
viz.save_figure(fig, "6_1_correlation_heatmap")

# %% 6.2 Relationship: experienced customers reorder more (scatter on a sample)
s = order_sample.sample(5000, random_state=42)
fig, ax = viz.new_figure(9, 4.5)
ax.scatter(s["order_number"], s["reorder_ratio"], s=8, alpha=0.35, color=SERIES[1])
grp = order_sample.groupby("order_number")["reorder_ratio"].mean()
ax.plot(grp.index, grp.values, color=SERIES[0], linewidth=2.5, label="Average")
ax.set_xlabel("Order number")
ax.set_ylabel("Share of reordered items in the order")
ax.set_title("Reorder share grows with customer experience")
ax.legend()
viz.save_figure(fig, "6_2_order_number_vs_reorder")

# %% 6.3 Key findings (generated from the computed results — no hard-coded numbers)
top_dept = dept_stats.iloc[0]
top_two_share = dept_stats.head(2)["share_pct"].sum()
best_reorder_dept = dept_stats.sort_values("reorder_rate", ascending=False).iloc[0]
worst_reorder_dept = dept_stats.sort_values("reorder_rate").iloc[0]
# Compare position 1 with position 10 (later positions have few items, so rates get noisy)
first_pos = by_cart_position.iloc[0]
last_pos = by_cart_position[by_cart_position["add_to_cart_order"] <= 10].iloc[-1]
best_rule = rules_pdf.iloc[0] if len(rules_pdf) else None
top_pair = itemsets[itemsets["size"] == 2].iloc[0] if (itemsets["size"] == 2).any() else None

findings = [
    f"{top_dept['department'].title()} is the largest department with {top_dept['share_pct']:.1f}% of all "
    f"purchases; the top two departments together account for {top_two_share:.1f}%.",
    f"{kpis['reorder_rate_all']:.1%} of purchased items are reorders "
    f"({kpis['reorder_rate_orders_2_plus']:.1%} when customers' first orders are excluded).",
    f"Reorder rates range from {best_reorder_dept['reorder_rate']:.1%} ({best_reorder_dept['department']}) to "
    f"{worst_reorder_dept['reorder_rate']:.1%} ({worst_reorder_dept['department']}).",
    f"Items added first to the cart are reorders {first_pos['reorder_rate']:.1%} of the time, versus "
    f"{last_pos['reorder_rate']:.1%} at position {int(last_pos['add_to_cart_order'])}: habitual products are "
    f"added first.",
    f"The busiest time is Day {by_day.idxmax()} and {by_hour.idxmax()}:00; the average basket has "
    f"{kpis['avg_basket_size']:.1f} items (median {kpis['median_basket_size']}).",
]
if top_pair is not None:
    findings.append(f"The most frequent pair is {top_pair['products']}, in {top_pair['support']:.2%} of orders.")
if best_rule is not None:
    findings.append(f"Strongest association: {best_rule['antecedent_names']} → {best_rule['consequent_names']} "
                    f"(lift {best_rule['lift']:.1f}, confidence {best_rule['confidence']:.0%}).")

for i, text in enumerate(findings, 1):
    print(f"{i}. {text}")

# Save headline numbers + findings for the dashboard
with open(TABLES_DIR / "kpis.json", "w") as f:
    json.dump({"kpis": kpis, "findings": findings,
               "mba": {"min_support": MIN_SUPPORT, "min_confidence": MIN_CONFIDENCE,
                       "n_baskets": n_baskets, "n_rules": len(rules_pdf)}}, f, indent=2, default=int)
print("\nSaved outputs/tables/kpis.json")
