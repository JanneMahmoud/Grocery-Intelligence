"""
feature_engineering.py
----------------------
Builds the Machine Learning table with PySpark.

ONE ROW = one (customer, product) pair, for every product the customer bought
in their PRIOR orders.
LABEL  = 1 if that product is in the customer's next order ("train" order),
         0 otherwise.

Leakage rules followed here:
  * All history features come from PRIOR orders only.
  * From the target ("train") order we use only its TIMING (day, hour, days
    since previous order) - this is known when the customer starts the order.
    Its products are used ONLY to create the label.
  * Customers whose last order is "test" are excluded: their products are
    hidden, so no label exists.

Limitation: only products the customer bought before can be predicted
(no "cold-start" recommendations of brand-new products).
"""

from pyspark.sql import functions as F

# Features used by the models (documented in 02_machine_learning.py, section 10)
USER_FEATURES = [
    "u_total_orders",        # number of prior orders
    "u_avg_days_between",    # average days between the customer's orders
    "u_avg_basket_size",     # average items per order
    "u_reorder_ratio",       # share of the customer's items (orders 2+) that were reorders
    "u_distinct_products",   # how many different products the customer has bought
]
PRODUCT_FEATURES = [
    "p_purchases",           # popularity: times bought by everyone
    "p_buyers",              # number of different customers who bought it
    "p_reorder_rate",        # how often the product is a reorder
    "p_avg_cart_position",   # usually added early (staple) or late?
    "aisle_reorder_rate",    # reorder rate of the product's aisle
]
USER_PRODUCT_FEATURES = [
    "up_times_bought",       # how many of the customer's orders contained this product
    "up_order_rate",         # up_times_bought / u_total_orders
    "up_orders_since_last",  # how many orders ago the customer last bought it (recency)
    "up_rate_since_first",   # purchase rate since the customer first bought it
    "up_avg_cart_position",  # average add-to-cart position for this customer
]
TARGET_ORDER_FEATURES = [
    "t_order_dow",           # day of the next order
    "t_order_hour",          # hour of the next order
    "t_days_since_prior",    # days since the previous order
]
NUMERIC_FEATURES = USER_FEATURES + PRODUCT_FEATURES + USER_PRODUCT_FEATURES + TARGET_ORDER_FEATURES
CATEGORICAL_FEATURES = ["department"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# A "raw counts only" set, used to test whether the engineered features help
BASIC_FEATURES = ["up_times_bought", "u_total_orders", "p_purchases"]


def user_features(order_table, details):
    """order_table = one row per prior order (prior_orders_summary)."""
    per_order = (order_table.groupBy("user_id")
                 .agg(F.max("order_number").alias("u_total_orders"),
                      F.avg("days_since_prior_order").alias("u_avg_days_between"),
                      F.avg("basket_size").alias("u_avg_basket_size")))
    per_item = (details.groupBy("user_id")
                .agg(F.avg(F.when(F.col("order_number") > 1, F.col("reordered"))).alias("u_reorder_ratio"),
                     F.countDistinct("product_id").alias("u_distinct_products")))
    return per_order.join(per_item, "user_id")


def product_features(details):
    products = (details.groupBy("product_id", "department", "aisle_id")
                .agg(F.count("*").alias("p_purchases"),
                     F.countDistinct("user_id").alias("p_buyers"),
                     F.avg("reordered").alias("p_reorder_rate"),
                     F.avg("add_to_cart_order").alias("p_avg_cart_position")))
    aisles = details.groupBy("aisle_id").agg(F.avg("reordered").alias("aisle_reorder_rate"))
    return products.join(aisles, "aisle_id").drop("aisle_id")


def user_product_features(details):
    return (details.groupBy("user_id", "product_id")
            .agg(F.count("*").alias("up_times_bought"),
                 F.min("order_number").alias("up_first_order"),
                 F.max("order_number").alias("up_last_order"),
                 F.avg("add_to_cart_order").alias("up_avg_cart_position")))


def target_orders(orders):
    """The customer's next order (eval_set = 'train'): only its timing."""
    return (orders.filter(F.col("eval_set") == "train")
            .select("user_id",
                    F.col("order_id").alias("target_order_id"),
                    F.col("order_dow").alias("t_order_dow"),
                    F.col("order_hour_of_day").alias("t_order_hour"),
                    F.col("days_since_prior_order").alias("t_days_since_prior")))


def build_feature_table(details, order_table, orders, order_products_train):
    """Join everything into the (customer, product) table with the label."""
    up = user_product_features(details)
    users = user_features(order_table, details)
    products = product_features(details)
    targets = target_orders(orders)

    table = (up.join(targets, "user_id", "inner")          # keeps only customers with a train order
               .join(users, "user_id", "inner")
               .join(products, "product_id", "inner"))

    # Ratio features (built after the joins because they combine sources)
    table = (table
             .withColumn("up_order_rate", F.col("up_times_bought") / F.col("u_total_orders"))
             .withColumn("up_orders_since_last", F.col("u_total_orders") - F.col("up_last_order"))
             .withColumn("up_rate_since_first",
                         F.col("up_times_bought") / (F.col("u_total_orders") - F.col("up_first_order") + 1)))

    # Label: was this product in the target order?
    in_target = order_products_train.select(
        F.col("order_id").alias("target_order_id"), "product_id", F.lit(1).alias("label"))
    table = (table.join(in_target, ["target_order_id", "product_id"], "left")
                  .fillna({"label": 0}))

    return table.select("user_id", "product_id", *ALL_FEATURES, "label")


def sample_customers(feature_table, n_customers, seed=42):
    """
    The models are trained with Spark MLlib on a laptop, so we keep a
    reproducible random sample of CUSTOMERS (all their candidate products
    are kept together). Sampling customers - not rows - keeps every
    customer's history complete and makes the user-based split possible.
    The raw data used for the Big Data analysis is NOT sampled.
    """
    users = feature_table.select("user_id").distinct()
    fraction = min(1.0, n_customers / users.count())
    chosen = users.sample(withReplacement=False, fraction=fraction, seed=seed)
    return feature_table.join(chosen, "user_id", "left_semi")
