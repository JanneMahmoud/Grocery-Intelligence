# Update report — notebooks, code clean-up and dashboard emojis

**Date:** 3 December 2026
**Starting point:** the Grocery Intelligence project ZIP delivered earlier (`Grocery-Intelligence.zip`), plus the
two laptop fixes already applied on the team's machine: `.master("local[4]")` in `src/config.py` and
`MIN_SUPPORT = 0.002` in notebook 01. The original ZIP was never modified (its SHA-256 checksum was verified
before and after the work).

---

## 1. What changed

### 1.1 Python files converted to Jupyter notebooks

| Original file (kept, unchanged) | New notebook |
|---|---|
| `notebooks/01_big_data_analysis.py` | `notebooks/01_big_data_analysis.ipynb` (37 cells: 28 code, 9 markdown) |
| `notebooks/02_machine_learning.py` | `notebooks/02_machine_learning.ipynb` (37 cells: 27 code, 10 markdown) |

* Every section of the `.py` files (1–6 and 7–14) is in the notebooks in the same order; markdown cells
  carry the explanations (dataset source, cleaning rules, MBA definitions, feature table, imbalance handling).
* The notebooks import the same `src/` modules as before, so the calculations are the same code.
* Notebook outputs are cleared in the ZIP: run them on the full dataset to fill them.
* The `src/` modules and `app/app.py` are not notebooks: they are imported by the notebooks and by the
  dashboard, so they stay `.py` files.

### 1.2 Code simplification (notebooks only)

The project was already modular (all heavy logic lives in `src/`), so the savings are modest:
code lines (without comments and blank lines) went from 363 → 345 in notebook 01 and 391 → 374 in notebook 02.

| Change | Where | Why it is safe |
|---|---|---|
| `barh_chart()` helper for the six horizontal bar charts | NB 01: 3.1, 3.1b, 3.2, 5.5 | Same matplotlib calls in the same order; figures verified pixel-identical |
| One `save_table(df, name, show=False)` instead of repeated `.to_csv(...)` lines | both | Same `index=False` CSV output |
| Loops for paired sub-plots (reorder history/cart, basket/orders histograms, ROC/PR panels, model comparison) | NB 01 3.2b, 4.1, 4.4; NB 02 11.3, 12.2 | Pixel-identical figures |
| Shorter unique-counts table, cadence sorting with `key=`, loops for parquet saves | NB 01 1.5, 2.7, 4.3 | Identical CSV/parquet results |
| `fit_and_record()` helper shared by baselines and tuned models | NB 02 11.1–11.2 | Same fit/evaluate order, so identical metrics and model |
| VIF computed inline (the one-use `vif_table` function removed) | NB 02 9.3 | Identical `ml_vif.csv` |
| `explain_row()` computed once per example instead of twice | NB 02 13.2 | Same values |
| Loop that saves ROC and PR curves; loop that prints FN/FP examples | NB 02 12.2–12.3 | Identical CSVs and printout |

**Nothing required was removed.** Every table, figure, check, model, metric, explanation and saved file of
the original is still produced. Two simplifications were tried and **reverted** because they could change
results in edge cases: dropping NaN cells in the correlation heatmap labels, and picking the best/worst
reorder department with a single sort (ties could pick a different department).

### 1.3 Dashboard visual improvements (presentation only)

* **Product emojis.** `app/utils.py` has a `product_emoji(name, department)` helper: 🍌 Banana,
  🥛 Organic Whole Milk, 🍓 Organic Strawberries, 🥑 Organic Hass Avocado, 🥬 Organic Baby Spinach,
  🍋 Limes, 💧 Sparkling Water Grapefruit, 🥣 Greek Yogurt, 🧻 Paper Towel Rolls, and so on.
  * "Type" words win over flavour words, so *Strawberry Yogurt* → 🥣, *Apple Juice* → 🧃, *Banana Bread* → 🍞.
  * Words before " with " name the product (*Tomato Sauce with Sea Salt* → 🥫).
  * Products with no matching word get their **department** emoji (e.g. household → 🧽, pets → 🐾).
  * On the real top-selling products, 92% of all purchases match a product-specific rule; the rest use the
    department emoji.
* **Product cards** (Overview recommendations, Predictions, "often bought together"): the grey photo
  placeholder is replaced by a large emoji tile; green tint when the product was in the real next order.
* **Charts and tables:** product-name bar labels (Big Data and Predictions pages), the "least purchased" and
  "previously purchased" tables, the explanation selector and its title, the frequent-pairs list, the mini
  network and the department donut legend show emojis. Department bar charts show department emojis.
* No data was changed: emojis are added only to the text that is displayed. Filters, selections and the
  product chosen for the SHAP explanation still use the real product names.

### 1.4 Second update: What-if Predictor, sidebar picture, model settings

* **New page "What-if Predictor"** (`app/views/what_if.py`, added to the menu in `app/app.py`). It covers
  every input check named in ML requirement 08:
  * **required fields** (marked *), **types** (numbers only; whole numbers where needed),
    **ranges** (e.g. hour 0–23, rates 0–1);
  * **missing entries** (optional fields may be left empty; the pipeline's median imputer fills them,
    and the page says which ones);
  * **unknown categories** (a department not seen in training is accepted with a clear warning; the
    encoder ignores it);
  * **impossible combinations** (e.g. "first bought" after "last bought", or more purchases than orders).

  Invalid input shows a clear list of messages and nothing is sent to the model. The page uses the same saved
  pipeline and SHAP explainer as the Predictions page. The three ratio features are calculated from the
  inputs exactly as Spark calculates them, so they can never contradict each other.
* **Sidebar picture:** `app/assets/sidebar_produce.jpg` (a produce illustration in the project colours)
  replaces the "Fresh produce" placeholder. Any JPG with the same name can replace it.
* **"Selected model" panel fix** (Machine Learning page → Model Comparison): when the selected model is the
  *baseline* version, the panel used to list the best *tuned* settings, which were not the settings of the
  saved model. It now reads the settings from the saved pipeline itself (scikit-learn defaults for a baseline
  model) and shows the best tuned settings separately, in a collapsed box labelled "not selected". No model,
  metric or output file changed.

### 1.5 Other files

* `README.md`: how to run the `.ipynb` notebooks, the emoji note, and the `local[4]` Spark setting.
* `original_files_backup/`: the exact original versions of every file changed above (rollback copy).

---

## 2. Requirements check

| Requirement (Big Data spec + ML spec) | Status after the update |
|---|---|
| Data collection with documented source | ✓ unchanged (NB 01 section 1) |
| Preprocessing: inspection, missing values, duplicates, validity, keys, before/after | ✓ all 10 quality tables identical |
| Meaningful Spark use (DataFrames, joins, groupBy, Spark SQL, FP-Growth, Parquet) | ✓ same `src/` code |
| EDA with patterns and figures | ✓ all 27 figures produced (17 Big Data, 10 ML) |
| Project-specific analysis: Market Basket Analysis + ML with evaluation | ✓ itemsets, rules, 3 models, baselines vs tuned, test metrics identical |
| ML spec 01–08 (problem, cleaning, EDA, preprocessing, models, evaluation, XAI, app) | ✓ every section still present and producing the same outputs; input validation for 08 shown in full on the What-if Predictor page |
| Jupyter notebook demonstrating PySpark (Phase 2 deliverable) | ✓ now provided as real `.ipynb` files |
| Interactive dashboard: title, KPIs, charts, filters, findings, model results | ✓ all 6 pages work; filters tested |
| README with setup and running instructions | ✓ updated |

---

## 3. Testing report

All tests ran in a Linux cloud workspace with Python 3.11, PySpark 3.5.7 and Java 17.

**Test data.** The full `order_products__prior.csv` (550 MB) is not available in this workspace (it stays on
the team's laptop). Both versions were therefore run on the same test copy of the data: the five original CSV
files plus a 2,306,525-row prior file. Both runs used identical inputs and settings, so their outputs can be
compared exactly; the *numbers themselves* are not the real project results.

| # | Check | Result |
|---|---|---|
| 1 | Original `.py` notebooks run end to end (baseline) | ✓ NB 01: 0 errors (≈4 min); NB 02: 0 errors (≈16 min) |
| 2 | New `.ipynb` notebooks executed in order (01 → 02) with a Jupyter kernel | ✓ 28 + 27 code cells, 0 errors |
| 3 | 38 output tables (`outputs/tables/*.csv`) | ✓ 38/38 identical (exact comparison) |
| 4 | `kpis.json` and `models/model_metadata.json` | ✓ identical |
| 5 | Dashboard data: `app_customers.parquet`, `shap_background.parquet` | ✓ identical |
| 6 | Spark tables: prior_order_details, prior_orders_summary, user_cadence, ml_features, ml_sample | ✓ identical |
| 7 | Saved model `reorder_pipeline.joblib` | ✓ identical scores on all 90,776 dashboard rows (max difference 0) |
| 8 | 27 figures | ✓ 25 pixel-identical; 2 differ for expected reasons (see below) |
| 9 | Dashboard launches; all 5 pages load | ✓ 0 exceptions on every page (original and updated) |
| 10 | Dashboard interactions | ✓ department filter, all 6 Big Data tabs, invalid customer ID message, Generate predictions (8 cards), switching the explained product |
| 11 | Same numbers on screen | ✓ visible text of all 5 pages compared with the original app: identical apart from emojis and the photo placeholder text they replace |
| 12 | Emoji matches | ✓ checked on the top 120 real products and 13 edge cases (e.g. Red Bell Pepper → 🫑, Black Pepper → 🧂, Peanut Butter → 🥜, Chocolate Milk → 🥛, Milk Chocolate → 🍫) |
| 13 | Original ZIP untouched | ✓ SHA-256 identical before and after |
| 14 | All `.py` files compile; notebooks are valid nbformat 4 | ✓ |
| 15 | What-if Predictor: typical values give a score + SHAP explanation | ✓ 0 exceptions |
| 16 | What-if checks: letters, empty required field, decimal in a whole-number field, out-of-range hour, impossible combination | ✓ each shows its own clear message; nothing reaches the model |
| 17 | What-if: optional fields left empty; unknown department "toys" | ✓ score shown, with a note on what was filled automatically / a warning about the unknown department |
| 18 | "Selected model" panel for both cases (tuned model, and a baseline model) | ✓ shows the saved model's real settings in both cases |
| 19 | All 6 pages after the second update (filters, tabs, predictions, explanation selector) | ✓ 0 exceptions |

**Differences that are expected (not caused by the update):**
* `11_3_model_comparison.png`: only the right panel differs, which plots **training time in seconds**. Run
  times change on every run. The `train_seconds` column of `ml_model_comparison.csv` differs for the same
  reason; every other column is identical.
* `13_1_shap_summary.png`: the SHAP beeswarm plot places dots with random jitter (SHAP calls
  `np.random` without a seed). Drawing it twice with the **original** code also gives two different images.
  The SHAP values themselves are identical (`ml_shap_importance.csv` matches exactly).

**Not verified here:**
* A run on the full 32.4M-row prior file (not available in this workspace). The code paths are the same,
  and the comparison above shows identical behaviour on identical inputs.
* Windows-specific behaviour (paths, winutils). No path or Spark settings were changed.
* If your laptop copy contains changes that were not in the earlier ZIP (other than `local[4]` and
  `MIN_SUPPORT = 0.002`), they are not in this version; compare before replacing your folder.
