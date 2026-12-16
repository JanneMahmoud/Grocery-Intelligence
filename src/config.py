"""
config.py
---------
One place for project paths and the Spark session.

Every notebook and script imports from here, so if you move the project
folder you never need to edit file paths anywhere else.
"""

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------------------------
# This file lives in <project>/src/config.py, so the project root is one level up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"              # original CSVs (never modified)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"  # Spark Parquet outputs
OUTPUTS_DIR = PROJECT_ROOT / "outputs"               # small tables + figures for the report/app
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# The six original files of the Instacart dataset
RAW_FILES = {
    "aisles": RAW_DIR / "aisles.csv",
    "departments": RAW_DIR / "departments.csv",
    "products": RAW_DIR / "products.csv",
    "orders": RAW_DIR / "orders.csv",
    "order_products_prior": RAW_DIR / "order_products__prior.csv",
    "order_products_train": RAW_DIR / "order_products__train.csv",
}

# Make sure the output folders exist
for folder in [PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Brand + chart colours (shared by the notebook figures and the Streamlit app)
# ---------------------------------------------------------------------------
BRAND = {
    "soft_black": "#20201E",
    "surface": "#262622",      # card / chart background
    "cream": "#F4EBD5",        # main text
    "brass": "#A88A52",        # accents, borders
    "olive": "#879477",
    "muted": "#A49C8A",        # secondary text, grid labels
}
# Categorical chart colours, ALWAYS used in this order. Checked with a
# colour-blindness validator against the dark surface (all checks pass).
SERIES = ["#B8892D", "#337AB0", "#68A859", "#9C5EAA", "#AD472E"]
OTHER_GREY = "#6B675E"       # for an "Other" group
# One-hue ramp (dark -> light brass) for heatmaps and magnitudes
SEQUENTIAL = ["#2E2B24", "#5A4A2C", "#8A6E35", "#B8892D", "#E3C27A", "#F4EBD5"]


# ---------------------------------------------------------------------------
# 2. Spark settings (tuned for a 16 GB RAM laptop)
# ---------------------------------------------------------------------------
# In "local" mode the whole of Spark runs inside ONE Java process (the driver),
# so driver memory is the memory Spark gets. 8 GB leaves ~8 GB for Windows,
# VS Code and Python. You can override it without editing code, e.g.
#   set SPARK_DRIVER_MEMORY=6g      (Windows cmd)
SPARK_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "5g")

# Number of partitions Spark uses after a shuffle (groupBy / join).
# The default (200) is designed for clusters; on one laptop it just creates
# hundreds of tiny tasks. 32 is a good fit for 4-16 CPU cores.
SHUFFLE_PARTITIONS = 16


def get_spark(app_name="GroceryIntelligence"):
    """Create (or reuse) a local Spark session configured for this project."""
    from pyspark.sql import SparkSession

    # Tell Spark to use the SAME Python as this notebook/venv.
    # Without this, Windows often picks up a different Python and crashes.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[2]")                                   # 4 parallel tasks (fits 16 GB RAM)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.driver.maxResultSize", "2g")          # limit on data returned to Python
        .config("spark.sql.shuffle.partitions", SHUFFLE_PARTITIONS)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")  # faster toPandas()
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")  # hide noisy INFO/WARN logs
    return spark
