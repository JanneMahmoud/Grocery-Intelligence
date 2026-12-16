"""About - project, dataset attribution, methods and limitations."""

import streamlit as st

import utils
from utils import html

utils.page_header("About Grocery Intelligence",
                  "A university project combining Big Data Analytics and Machine Learning")
html('<div class="gold-rule"></div>')

kpis = utils.load_kpis()["kpis"]
col1, col2 = st.columns(2)

with col1, st.container(border=True):
    utils.section_title("The project", "bulb")
    st.markdown("""
**Goal.** Turn millions of real grocery orders into answers a retailer can use:
what sells, what customers reorder, when they shop, which products go together —
and *which products a customer will buy again in their next order*.

**Two connected parts**
1. **Big Data Analytics (PySpark)** — cleaning, joining and analysing the full
   dataset; Market Basket Analysis with FP-Growth.
2. **Machine Learning** — a classifier that ranks each customer's previously bought
   products for the next order, explained with SHAP.

**Who benefits.** Customers get a faster "buy it again" basket; the retailer gets
better recommendations and demand insight.
""")

with col2, st.container(border=True):
    utils.section_title("Dataset", "shield")
    st.markdown(f"""
**Instacart Market Basket Analysis** — {utils.fmt_num(kpis['total_orders'])} orders from
{utils.fmt_num(kpis['unique_customers'])} anonymous customers, about 50,000 products
in 134 aisles and 21 departments.

- **Source used:** Zenodo record 2654444 — [zenodo.org/records/2654444](https://zenodo.org/records/2654444)
  (DOI 10.5281/zenodo.2654444), uploaded by Xiaoyu Wang, 2019, licence **CC BY 4.0**.
- **Original publisher:** Instacart, *The Instacart Online Grocery Shopping Dataset 2017*
  (released for non-commercial use). This project is non-commercial university work.

**Limitations**
- No calendar dates (only day of week, hour and days since previous order) → no monthly trends.
- No prices → no revenue or sales metrics.
- No demographics → no age/gender/location analysis.
- `days_since_prior_order` is capped at 30; every customer has 4–100 orders.
- Day numbers 0–6 are not documented, so days are shown as "Day 0"…"Day 6".
""")

with st.container(border=True):
    utils.section_title("How it works", "network")
    c1, c2, c3 = st.columns(3)
    c1.markdown("""
**1 · PySpark processing**
- Six CSVs loaded with explicit schemas
- Quality checks: missing values, duplicates, valid ranges, keys (Spark SQL)
- Cleaned tables + joined ~32M-row item table saved as Parquet
- Aggregations for every chart (groupBy, joins, filters)
- FP-Growth (Spark MLlib) on all prior baskets
""")
    c2.markdown("""
**2 · Machine Learning**
- Spark builds one row per (customer, product) with 18 features + department
- Reproducible sample of customers; 70/15/15 split **by customer**
- Logistic Regression, Random Forest, Gradient Boosting — baseline vs tuned
- Threshold chosen on validation; test set used once
- SHAP for global and local explanations
""")
    c3.markdown("""
**3 · This dashboard**
- Streamlit multipage app with cached data and model
- Reads small prepared tables — no Spark needed while browsing
- Filters (department, day, hour, product, customer) change real results
- The saved pipeline scores test customers it never saw in training
""")

with st.container(border=True):
    utils.section_title("Technology", "chart")
    st.markdown("Python 3.11 · Apache Spark / PySpark 3.5 · Spark MLlib · SHAP · pandas · "
                "Plotly · Streamlit · VS Code")
    st.markdown("**Images:** grocery photographs from Unsplash / Pexels (free licences) — see "
                "`app/assets/IMAGE_CREDITS.md`. Logo and icons drawn for this project.")
