"""
data_processing.py
------------------
Stage 1 of the project: load the six raw Instacart CSV files with PySpark,
check their quality, clean them (only where there is a real reason), and save
analysis-ready Parquet tables.

All heavy work runs inside Spark. Only SMALL summary tables (a few rows each)
are converted to pandas for printing and saving.
"""

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType, IntegerType, StringType, StructField, StructType,
)

from src.config import PROCESSED_DIR, RAW_FILES

# ===========================================================================
# 1. SCHEMAS
# ===========================================================================
# We give Spark the exact column types instead of using inferSchema=True.
# Why? inferSchema would read the 577 MB prior file TWICE (once to guess the
# types, once to load), and it could guess wrong. These types were checked
# against the real file headers and sample rows.

ORDER_PRODUCTS_SCHEMA = StructType([
    StructField("order_id", IntegerType()),
    StructField("product_id", IntegerType()),
    StructField("add_to_cart_order", IntegerType()),
    StructField("reordered", IntegerType()),
])

SCHEMAS = {
    "aisles": StructType([
        StructField("aisle_id", IntegerType()),
        StructField("aisle", StringType()),
    ]),
    "departments": StructType([
        StructField("department_id", IntegerType()),
        StructField("department", StringType()),
    ]),
    "products": StructType([
        StructField("product_id", IntegerType()),
        StructField("product_name", StringType()),
        StructField("aisle_id", IntegerType()),
        StructField("department_id", IntegerType()),
    ]),
    "orders": StructType([
        StructField("order_id", IntegerType()),
        StructField("user_id", IntegerType()),
        StructField("eval_set", StringType()),
        StructField("order_number", IntegerType()),
        StructField("order_dow", IntegerType()),
        StructField("order_hour_of_day", IntegerType()),   # stored as "08", "07"... -> 8, 7
        StructField("days_since_prior_order", DoubleType()),
    ]),
    "order_products_prior": ORDER_PRODUCTS_SCHEMA,
    "order_products_train": ORDER_PRODUCTS_SCHEMA,
}

# The column(s) that should uniquely identify one row in each table
PRIMARY_KEYS = {
    "aisles": ["aisle_id"],
    "departments": ["department_id"],
    "products": ["product_id"],
    "orders": ["order_id"],
    "order_products_prior": ["order_id", "product_id"],
    "order_products_train": ["order_id", "product_id"],
}


# ===========================================================================
# 2. LOADING
# ===========================================================================
def load_raw_tables(spark):
    """Read the six original CSV files into Spark DataFrames (nothing is modified)."""
    missing = [str(path) for path in RAW_FILES.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "These raw files were not found. Put the original CSVs in data/raw/:\n  "
            + "\n  ".join(missing)
        )

    tables = {}
    for name, path in RAW_FILES.items():
        # escape='"' : the files use standard CSV quoting, where a quote inside
        # a text field is written twice (""). Spark's default escape is a
        # backslash, which mis-reads product 6816 'Scotch Kids 5" Scissors' and
        # leaves its aisle/department empty. With escape='"' all 49,688
        # products are read exactly as in the original file.
        tables[name] = spark.read.csv(str(path), header=True, schema=SCHEMAS[name], escape='"')
    return tables


def raw_to_parquet(spark, tables):
    """
    Save an UNCHANGED copy of every raw table as Parquet (data/processed/raw_<name>.parquet)
    and return DataFrames that read from those copies.

    Why: CSV is plain text, so Spark must re-parse all 577 MB of the prior file
    every time we run a check. Parquet is a compressed, column-based format:
    it is smaller, and Spark reads only the columns a query needs. The CSV
    files in data/raw/ are never touched.
    """
    parquet_tables = {}
    for name, df in tables.items():
        path = save_parquet(df, f"raw_{name}")
        parquet_tables[name] = spark.read.parquet(str(path))
    return parquet_tables


def file_size_mb(path):
    return round(path.stat().st_size / 1024 ** 2, 1)


def table_overview(tables):
    """Rows, columns and file size of every table (one small pandas table)."""
    rows = []
    for name, df in tables.items():
        rows.append({
            "table": name,
            "rows": df.count(),
            "columns": len(df.columns),
            "file_size_mb": file_size_mb(RAW_FILES[name]),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# 3. DATA QUALITY CHECKS
# ===========================================================================
def missing_values_report(df, table_name):
    """Count missing (null) values in every column with ONE pass over the data."""
    counts = df.select([
        F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns
    ]).first().asDict()

    total = df.count()
    return pd.DataFrame([
        {
            "table": table_name,
            "column": col,
            "missing": int(counts[col] or 0),
            "missing_pct": round(100 * (counts[col] or 0) / total, 3) if total else 0,
        }
        for col in df.columns
    ])


def duplicate_report(df, table_name):
    """
    Count duplicates in two ways:
      * exact_duplicate_rows : the whole row appears more than once
      * duplicate_keys       : the primary key appears more than once
    For order_products the key is (order_id, product_id): the same product
    twice in the SAME order would be suspicious. The same product in
    DIFFERENT orders is normal repeat shopping and is never a duplicate.
    """
    key_cols = PRIMARY_KEYS[table_name]
    total = df.count()

    key_dups = (
        df.groupBy(key_cols).count()
        .filter(F.col("count") > 1)
        .agg(F.sum(F.col("count") - 1).alias("extra_rows"))
        .first()["extra_rows"]
    ) or 0

    # An exact duplicate row always has a duplicate key too, so if there are
    # no duplicate keys we can skip this (expensive) full-row comparison.
    exact_dups = total - df.dropDuplicates().count() if key_dups > 0 else 0

    return {
        "table": table_name,
        "primary_key": " + ".join(key_cols),
        "rows": total,
        "exact_duplicate_rows": int(exact_dups),
        "duplicate_keys": int(key_dups),
    }


# Rules that every row must follow. Each rule is written as the INVALID
# condition, so "invalid_rows" should be 0 if the data is healthy.
# (It is a function because Spark column expressions can only be created
# after the Spark session has started.)
def validity_rules():
    return {
        "orders": {
            "eval_set not in (prior, train, test)": ~F.col("eval_set").isin("prior", "train", "test"),
            "order_number < 1": F.col("order_number") < 1,
            "order_dow outside 0-6": ~F.col("order_dow").between(0, 6),
            "order_hour_of_day outside 0-23": ~F.col("order_hour_of_day").between(0, 23),
            "days_since_prior_order outside 0-30": ~F.col("days_since_prior_order").between(0, 30),
            "first order but days_since_prior is NOT null":
                (F.col("order_number") == 1) & F.col("days_since_prior_order").isNotNull(),
            "later order but days_since_prior IS null":
                (F.col("order_number") > 1) & F.col("days_since_prior_order").isNull(),
        },
        "order_products_prior": {
            "add_to_cart_order < 1": F.col("add_to_cart_order") < 1,
            "reordered not 0/1": ~F.col("reordered").isin(0, 1),
        },
        "order_products_train": {
            "add_to_cart_order < 1": F.col("add_to_cart_order") < 1,
            "reordered not 0/1": ~F.col("reordered").isin(0, 1),
        },
        "products": {
            "empty product_name": F.trim(F.col("product_name")) == "",
        },
    }


def validity_report(tables):
    """Apply every rule from validity_rules() and count the rows that break it."""
    rows = []
    for table_name, rules in validity_rules().items():
        df = tables[table_name]
        # One aggregation per table: sum(1 if rule broken else 0) for every rule
        counts = df.select([
            F.sum(F.coalesce(condition, F.lit(False)).cast("int")).alias(f"r{i}")
            for i, condition in enumerate(rules.values())
        ]).first()
        for i, rule_name in enumerate(rules):
            rows.append({"table": table_name, "rule": rule_name,
                         "invalid_rows": int(counts[f"r{i}"] or 0)})
    return pd.DataFrame(rows)


# Relationship (foreign key) checks written in Spark SQL.
# Each query returns ONE number: how many rows break the relationship.
RELATIONSHIP_QUERIES = {
    "prior items whose order_id is not in orders": """
        SELECT COUNT(*) FROM order_products_prior op
        LEFT ANTI JOIN orders o ON op.order_id = o.order_id""",
    "prior items linked to an order that is NOT eval_set='prior'": """
        SELECT COUNT(*) FROM order_products_prior op
        JOIN orders o ON op.order_id = o.order_id
        WHERE o.eval_set <> 'prior'""",
    "train items whose order_id is not in orders": """
        SELECT COUNT(*) FROM order_products_train op
        LEFT ANTI JOIN orders o ON op.order_id = o.order_id""",
    "train items linked to an order that is NOT eval_set='train'": """
        SELECT COUNT(*) FROM order_products_train op
        JOIN orders o ON op.order_id = o.order_id
        WHERE o.eval_set <> 'train'""",
    "prior items whose product_id is not in products": """
        SELECT COUNT(*) FROM order_products_prior op
        LEFT ANTI JOIN products p ON op.product_id = p.product_id""",
    "train items whose product_id is not in products": """
        SELECT COUNT(*) FROM order_products_train op
        LEFT ANTI JOIN products p ON op.product_id = p.product_id""",
    "products whose aisle_id is not in aisles": """
        SELECT COUNT(*) FROM products p
        LEFT ANTI JOIN aisles a ON p.aisle_id = a.aisle_id""",
    "products whose department_id is not in departments": """
        SELECT COUNT(*) FROM products p
        LEFT ANTI JOIN departments d ON p.department_id = d.department_id""",
    "users without exactly one train/test order": """
        SELECT COUNT(*) FROM (
            SELECT user_id, SUM(CASE WHEN eval_set <> 'prior' THEN 1 ELSE 0 END) AS n_target
            FROM orders GROUP BY user_id) t
        WHERE n_target <> 1""",
    "users whose train/test order is NOT their latest order": """
        SELECT COUNT(*) FROM (
            SELECT user_id,
                   MAX(order_number) AS last_order,
                   MAX(CASE WHEN eval_set <> 'prior' THEN order_number END) AS target_order
            FROM orders GROUP BY user_id) t
        WHERE last_order <> target_order""",
    "prior items marked reordered=1 in the user's FIRST order": """
        SELECT COUNT(*) FROM order_products_prior op
        JOIN orders o ON op.order_id = o.order_id
        WHERE o.order_number = 1 AND op.reordered = 1""",
}


def register_views(tables):
    """Make every DataFrame available to Spark SQL under its table name."""
    for name, df in tables.items():
        df.createOrReplaceTempView(name)


def relationship_report(spark, tables):
    register_views(tables)
    rows = []
    for check, query in RELATIONSHIP_QUERIES.items():
        rows.append({"check": check, "violations": int(spark.sql(query).first()[0])})
    return pd.DataFrame(rows)


def orders_without_items(spark, tables):
    """
    Informational: how many orders of each eval_set have NO product rows?
    'test' orders are expected to have none - their products were hidden by
    Instacart for the original Kaggle competition.
    """
    register_views(tables)
    query = """
        SELECT o.eval_set, COUNT(*) AS orders,
               SUM(CASE WHEN p.order_id IS NULL AND t.order_id IS NULL THEN 1 ELSE 0 END)
                   AS orders_without_items
        FROM orders o
        LEFT JOIN (SELECT DISTINCT order_id FROM order_products_prior) p ON o.order_id = p.order_id
        LEFT JOIN (SELECT DISTINCT order_id FROM order_products_train) t ON o.order_id = t.order_id
        GROUP BY o.eval_set ORDER BY o.eval_set"""
    return spark.sql(query).toPandas()


# ===========================================================================
# 4. CLEANING
# ===========================================================================
def drop_rows(df, condition, reason, log):
    """
    Remove rows matching `condition`, but ONLY if any exist, and write the
    reason and the number of removed rows into `log` (a list).
    """
    n_bad = df.filter(F.coalesce(condition, F.lit(False))).count()
    if n_bad > 0:
        df = df.filter(~F.coalesce(condition, F.lit(False)))
    log.append({"step": reason, "rows_removed": n_bad})
    return df


def clean_orders(df, log):
    # Text tidy-up: make sure eval_set has no stray spaces / capitals
    df = df.withColumn("eval_set", F.lower(F.trim("eval_set")))

    # Remove only rows that are impossible (out-of-range values).
    df = drop_rows(df, ~F.col("order_dow").between(0, 6), "orders: invalid order_dow", log)
    df = drop_rows(df, ~F.col("order_hour_of_day").between(0, 23), "orders: invalid order_hour_of_day", log)
    df = drop_rows(df, F.col("order_id").isNull() | F.col("user_id").isNull(),
                   "orders: missing order_id or user_id", log)

    # Missing days_since_prior_order is NOT an error: a customer's first
    # order has no previous order. We KEEP these rows and the null, and add a
    # clear flag so later analyses can exclude first orders from gap statistics.
    df = df.withColumn("is_first_order", (F.col("order_number") == 1).cast("int"))
    return df.dropDuplicates(["order_id"])


def clean_products(df, log):
    # Trim spaces from names. "missing" aisles/departments are real
    # categories in the source data, so we keep them (and label them later).
    df = df.withColumn("product_name", F.trim("product_name"))
    df = drop_rows(df, F.col("product_id").isNull(), "products: missing product_id", log)
    return df.dropDuplicates(["product_id"])


def clean_order_products(df, name, valid_orders, valid_products, log):
    """
    Cleaning rules for prior/train item rows:
      * drop rows with a missing id or invalid reordered flag
      * drop orphan rows whose order or product does not exist (only if any)
      * drop a product repeated inside the SAME order (only if any)
    Repeated products across DIFFERENT orders are kept - they are real
    repeat purchases and the heart of the reorder analysis.
    """
    df = drop_rows(df, F.col("order_id").isNull() | F.col("product_id").isNull(),
                   f"{name}: missing order_id or product_id", log)
    df = drop_rows(df, ~F.col("reordered").isin(0, 1), f"{name}: invalid reordered flag", log)

    # Orphan check (semi join keeps only rows that have a match)
    n_before = df.count()
    df = (df.join(valid_orders.select("order_id"), "order_id", "left_semi")
            .join(F.broadcast(valid_products.select("product_id")), "product_id", "left_semi"))
    log.append({"step": f"{name}: orphan order_id/product_id", "rows_removed": n_before - df.count()})

    n_before = df.count()
    df = df.dropDuplicates(["order_id", "product_id"])
    log.append({"step": f"{name}: same product twice in one order", "rows_removed": n_before - df.count()})
    return df.select("order_id", "product_id", "add_to_cart_order", "reordered")


def clean_all(tables):
    """Run every cleaning step and return (clean_tables, cleaning_log_dataframe)."""
    log = []
    orders = clean_orders(tables["orders"], log)
    products = clean_products(tables["products"], log)
    clean = {
        "aisles": tables["aisles"].dropDuplicates(["aisle_id"]),
        "departments": tables["departments"].dropDuplicates(["department_id"]),
        "products": products,
        "orders": orders,
        "order_products_prior": clean_order_products(
            tables["order_products_prior"], "order_products_prior", orders, products, log),
        "order_products_train": clean_order_products(
            tables["order_products_train"], "order_products_train", orders, products, log),
    }
    return clean, pd.DataFrame(log)


# ===========================================================================
# 5. ANALYTICAL TABLES
# ===========================================================================
def build_products_full(products, aisles, departments):
    """Products with their aisle and department NAMES (49,688 rows - small)."""
    return (products
            .join(aisles, "aisle_id", "left")
            .join(departments, "department_id", "left")
            .select("product_id", "product_name", "aisle_id", "aisle",
                    "department_id", "department"))


def build_order_details(order_products, orders, products_full):
    """
    One row per (order, product) with the order's timing and the product's
    names attached. This is the main table for the Big Data analysis.
    products_full is small, so we broadcast it (Spark copies it to every task
    instead of shuffling the 32M-row table).
    """
    order_cols = orders.select("order_id", "user_id", "order_number", "order_dow",
                               "order_hour_of_day", "days_since_prior_order")
    return (order_products
            .join(order_cols, "order_id", "inner")
            .join(F.broadcast(products_full), "product_id", "inner"))


def save_parquet(df, name):
    """Save a Spark DataFrame to data/processed/<name>.parquet (overwrites)."""
    path = PROCESSED_DIR / f"{name}.parquet"
    df.write.mode("overwrite").parquet(str(path))
    return path


def load_parquet(spark, name):
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the preprocessing cells first.")
    return spark.read.parquet(str(path))


# ===========================================================================
# 6. BEFORE / AFTER QUALITY SUMMARY
# ===========================================================================
def quality_summary(tables, stage):
    """One row per table: rows, missing cells and duplicate keys."""
    rows = []
    for name, df in tables.items():
        missing = missing_values_report(df, name)["missing"].sum()
        dups = duplicate_report(df, name)
        rows.append({"stage": stage, "table": name, "rows": dups["rows"],
                     "columns": len(df.columns), "missing_cells": int(missing),
                     "duplicate_keys": dups["duplicate_keys"]})
    return pd.DataFrame(rows)


# ===========================================================================
# 7. DATA DICTIONARY
# ===========================================================================
DATA_DICTIONARY = [
    ("orders", "order_id", "int", "Unique ID of an order"),
    ("orders", "user_id", "int", "Anonymous customer ID"),
    ("orders", "eval_set", "string", "prior = order history; train = the customer's latest order WITH products "
                                      "(our ML target); test = latest order with products hidden (not usable)"),
    ("orders", "order_number", "int", "Sequence of the order for that customer (1 = first order)"),
    ("orders", "order_dow", "int", "Day of week 0-6. Instacart did not publish which number is Sunday"),
    ("orders", "order_hour_of_day", "int", "Hour the order was placed, 0-23"),
    ("orders", "days_since_prior_order", "double", "Days since the customer's previous order. Null for the first "
                                                    "order; values are capped at 30 (30 means '30 or more')"),
    ("orders", "is_first_order", "int", "ADDED in cleaning: 1 if order_number = 1"),
    ("order_products_*", "order_id", "int", "Order the item belongs to"),
    ("order_products_*", "product_id", "int", "Product in the order"),
    ("order_products_*", "add_to_cart_order", "int", "Position in which the item was added to the cart (1 = first)"),
    ("order_products_*", "reordered", "int", "1 if this customer had bought this product in an earlier order"),
    ("products", "product_id", "int", "Unique product ID"),
    ("products", "product_name", "string", "Product name"),
    ("products", "aisle_id", "int", "Aisle of the product (links to aisles)"),
    ("products", "department_id", "int", "Department of the product (links to departments)"),
    ("aisles", "aisle", "string", "Aisle name (134 aisles, including 'missing')"),
    ("departments", "department", "string", "Department name (21 departments, including 'missing')"),
]


def data_dictionary():
    return pd.DataFrame(DATA_DICTIONARY, columns=["table", "column", "type", "description"])
