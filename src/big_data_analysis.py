"""
big_data_analysis.py
--------------------
Stage 2 and 3 of the project: Exploratory analysis and Market Basket Analysis
with PySpark.

Every function receives Spark DataFrames, does the heavy grouping inside Spark,
and returns a SMALL result (at most ~50,000 rows) that is safe to convert to
pandas for charts and for the dashboard.

Main input tables (created in Stage 1, data/processed/):
  prior_order_details : one row per purchased item in a prior order (~32M rows)
  orders              : one row per order (~3.4M rows)
"""

from pyspark.ml.fpm import FPGrowth
from pyspark.sql import functions as F

# Instacart did not document which number is Sunday, so we keep neutral labels.
DOW_LABELS = {i: f"Day {i}" for i in range(7)}


# ===========================================================================
# 3.1 PRODUCT DEMAND
# ===========================================================================
def product_stats(details):
    """Purchases, distinct buyers and reorder rate for every product."""
    return (details
            .groupBy("product_id", "product_name", "aisle", "department")
            .agg(F.count("*").alias("purchases"),
                 F.sum("reordered").alias("reorders"),
                 F.countDistinct("user_id").alias("buyers"))
            .withColumn("reorder_rate", F.round(F.col("reorders") / F.col("purchases"), 4))
            .orderBy(F.desc("purchases")))


def group_stats(details, group_cols):
    """Purchases, share of all purchases, reorder rate and product count per group."""
    total = details.count()
    return (details.groupBy(group_cols)
            .agg(F.count("*").alias("purchases"),
                 F.round(F.avg("reordered"), 4).alias("reorder_rate"),
                 F.countDistinct("product_id").alias("products"))
            .withColumn("share_pct", F.round(100 * F.col("purchases") / total, 2))
            .orderBy(F.desc("purchases")))


# ===========================================================================
# 3.2 REORDER ANALYSIS
# ===========================================================================
def reorder_overview(details):
    """
    Overall reorder rate. A customer's FIRST order can never contain a reorder,
    so we also report the rate for orders 2+ (the fairer number).
    """
    row = details.agg(
        F.avg("reordered").alias("all_items"),
        F.avg(F.when(F.col("order_number") > 1, F.col("reordered"))).alias("orders_2_plus"),
    ).first()
    return {"reorder_rate_all": round(row["all_items"], 4),
            "reorder_rate_orders_2_plus": round(row["orders_2_plus"], 4)}


def reorder_by_order_number(details):
    """How the reorder rate changes as a customer places more orders."""
    return (details.groupBy("order_number")
            .agg(F.count("*").alias("items"), F.round(F.avg("reordered"), 4).alias("reorder_rate"))
            .orderBy("order_number"))


def reorder_by_cart_position(details, max_position=30):
    """Are items added to the cart first more likely to be reorders?"""
    return (details.filter(F.col("add_to_cart_order") <= max_position)
            .groupBy("add_to_cart_order")
            .agg(F.count("*").alias("items"), F.round(F.avg("reordered"), 4).alias("reorder_rate"))
            .orderBy("add_to_cart_order"))


# ===========================================================================
# 3.3 CUSTOMER SHOPPING BEHAVIOUR
# ===========================================================================
def order_level_table(details):
    """
    One row per prior order: basket size and share of reordered items,
    plus the order's timing. (~3.2M rows - stays in Spark.)
    """
    return (details.groupBy("order_id", "user_id", "order_number", "order_dow",
                            "order_hour_of_day", "days_since_prior_order")
            .agg(F.count("*").alias("basket_size"),
                 F.round(F.avg("reordered"), 4).alias("reorder_ratio")))


def value_distribution(df, column):
    """Counts of each value of one column (for histograms built from big data)."""
    return df.groupBy(column).count().orderBy(column)


def orders_per_customer(orders):
    """Number of orders each customer placed (all eval sets)."""
    return orders.groupBy("user_id").agg(F.max("order_number").alias("n_orders"))


def basic_kpis(orders, order_table):
    """Headline numbers for the dashboard and the report."""
    per_user = orders_per_customer(orders)
    b = order_table.agg(F.avg("basket_size").alias("avg"),
                        F.percentile_approx("basket_size", 0.5).alias("median"),
                        F.sum("basket_size").alias("items")).first()
    u = per_user.agg(F.count("*").alias("users"), F.avg("n_orders").alias("avg")).first()
    return {
        "total_orders": orders.count(),
        "prior_orders_with_items": order_table.count(),
        "prior_items": int(b["items"]),
        "unique_customers": u["users"],
        "avg_orders_per_customer": round(u["avg"], 2),
        "avg_basket_size": round(b["avg"], 2),
        "median_basket_size": int(b["median"]),
    }


# Shopper-frequency groups: a simple RULE-BASED grouping of customers by their
# average number of days between orders. It is descriptive, not a learned model.
CADENCE_GROUPS = [
    (0, 7, "Weekly (≤ 7 days)"),
    (7, 14, "Every 1–2 weeks"),
    (14, 21, "Every 2–3 weeks"),
    (21, 31, "Every 3+ weeks"),
]


def cadence_label_column(avg_days_col):
    """Spark expression that turns average days between orders into a group label."""
    expr = None
    for low, high, label in CADENCE_GROUPS:
        condition = (avg_days_col > low) & (avg_days_col <= high) if low > 0 else (avg_days_col <= high)
        expr = F.when(condition, label) if expr is None else expr.when(condition, label)
    return expr


def shopper_cadence(orders, order_table):
    """
    1. average days between orders per customer (first order excluded - it has no gap)
    2. assign each customer to a frequency group
    3. profile each group with real numbers
    """
    user_gaps = (orders.groupBy("user_id")
                 .agg(F.avg("days_since_prior_order").alias("avg_days_between"),
                      F.max("order_number").alias("n_orders")))
    user_baskets = (order_table.groupBy("user_id")
                    .agg(F.avg("basket_size").alias("avg_basket"),
                         F.avg("reorder_ratio").alias("avg_reorder_ratio")))
    users = (user_gaps.join(user_baskets, "user_id", "left")
             .withColumn("cadence_group", cadence_label_column(F.col("avg_days_between"))))

    total_users = users.count()
    summary = (users.groupBy("cadence_group")
               .agg(F.count("*").alias("customers"),
                    F.round(F.avg("avg_days_between"), 1).alias("avg_days_between"),
                    F.round(F.avg("n_orders"), 1).alias("avg_orders"),
                    F.round(F.avg("avg_basket"), 1).alias("avg_basket_size"),
                    F.round(F.avg("avg_reorder_ratio"), 3).alias("avg_reorder_ratio"))
               .withColumn("share_pct", F.round(100 * F.col("customers") / total_users, 1)))
    return users, summary


# ===========================================================================
# 3.4 TIME-BASED ANALYSIS
# ===========================================================================
def orders_by_day_hour(order_table):
    """Orders, items and average basket for each (day, hour) - 168 rows."""
    return (order_table.groupBy("order_dow", "order_hour_of_day")
            .agg(F.count("*").alias("orders"),
                 F.sum("basket_size").alias("items"),
                 F.round(F.avg("basket_size"), 2).alias("avg_basket_size"))
            .orderBy("order_dow", "order_hour_of_day"))


def items_by_department_day_hour(details):
    """Items and reorders per (department, day, hour) - ~3,500 rows.
    This table lets the dashboard filters (department / day / hour) work instantly."""
    return (details.groupBy("department", "order_dow", "order_hour_of_day")
            .agg(F.count("*").alias("items"), F.sum("reordered").alias("reorders")))


# ===========================================================================
# 3.5 SAMPLES FOR PLOTS THAT NEED INDIVIDUAL VALUES
# ===========================================================================
def sample_to_pandas(df, n_rows, seed=42):
    """
    Boxplots, scatter plots and correlations need individual values, not counts.
    We take a reproducible random sample (Spark does the sampling) so we never
    pull millions of rows into Python. Statistics like counts and averages are
    always computed on the FULL data in Spark.
    """
    total = df.count()
    fraction = min(1.0, n_rows / total) if total else 1.0
    return df.sample(withReplacement=False, fraction=fraction, seed=seed).toPandas()


# ===========================================================================
# 5. MARKET BASKET ANALYSIS (FP-Growth)
# ===========================================================================
def build_baskets(order_products):
    """One row per order with the SET of products in it (FP-Growth input)."""
    return order_products.groupBy("order_id").agg(F.collect_set("product_id").alias("items"))


def run_fpgrowth(baskets, min_support, min_confidence):
    """
    FP-Growth finds item combinations that appear in at least
    `min_support` x (number of baskets) orders, without testing every
    possible combination (it builds a compact prefix tree instead).
    """
    fp = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=min_confidence)
    model = fp.fit(baskets)
    return model.freqItemsets, model.associationRules


def name_items(id_list, names):
    return " + ".join(names.get(i, str(i)) for i in id_list)


def itemsets_table(freq_itemsets, names, n_baskets, min_size=2):
    """Frequent combinations (2+ products) with product names and support."""
    pdf = freq_itemsets.filter(F.size("items") >= min_size).toPandas()
    pdf["products"] = pdf["items"].apply(lambda ids: name_items(sorted(ids), names))
    pdf["size"] = pdf["items"].apply(len)
    pdf["support"] = (pdf["freq"] / n_baskets).round(5)
    pdf["items"] = pdf["items"].apply(lambda ids: "|".join(str(i) for i in sorted(ids)))
    return pdf.sort_values("freq", ascending=False)[["products", "size", "freq", "support", "items"]]


def rules_table(rules, freq_itemsets, names, n_baskets):
    """
    Association rules  A -> B  with:
      support    = share of all baskets containing A and B together
      confidence = P(B in basket | A in basket)
      lift       = confidence / P(B)   (> 1 means A and B appear together
                   more often than if they were independent)
    """
    pdf = rules.toPandas()
    if "support" not in pdf.columns:   # older Spark versions do not return it
        freq = {tuple(sorted(r["items"])): r["freq"] for r in freq_itemsets.collect()}
        pdf["support"] = pdf.apply(
            lambda r: freq.get(tuple(sorted(list(r["antecedent"]) + list(r["consequent"]))), 0) / n_baskets,
            axis=1)
    pdf["antecedent_names"] = pdf["antecedent"].apply(lambda ids: name_items(ids, names))
    pdf["consequent_names"] = pdf["consequent"].apply(lambda ids: name_items(ids, names))
    pdf["antecedent_ids"] = pdf["antecedent"].apply(lambda ids: "|".join(map(str, ids)))
    pdf["consequent_ids"] = pdf["consequent"].apply(lambda ids: "|".join(map(str, ids)))
    pdf = pdf.round({"support": 5, "confidence": 4, "lift": 3})
    return pdf.sort_values("lift", ascending=False)[
        ["antecedent_names", "consequent_names", "support", "confidence", "lift",
         "antecedent_ids", "consequent_ids"]]
