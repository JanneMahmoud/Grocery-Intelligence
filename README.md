# Grocery Intelligence: Big Data Analytics & Machine Learning

University project on the **Instacart Market Basket Analysis** dataset:
PySpark for Big Data processing, Spark MLlib + SHAP for an explainable
"next-order reorder" model, and a grocery-themed Streamlit dashboard.

**Run order:** setup → `check_setup.py` → notebook 01 → notebook 02 → `streamlit run app/app.py`

---

## 1. Dataset

| | |
|---|---|
| Name | Instacart Market Basket Analysis |
| Source used | Zenodo record 2654444 — https://zenodo.org/records/2654444 (DOI 10.5281/zenodo.2654444) |
| Uploaded by | Xiaoyu Wang, 30 April 2019 |
| Licence (Zenodo upload) | CC BY 4.0 |
| Original publisher | Instacart, "The Instacart Online Grocery Shopping Dataset 2017" (original non-commercial terms) |

Download the six CSV files and put them in `data/raw/` **unchanged**:

```
data/raw/aisles.csv
data/raw/departments.csv
data/raw/products.csv
data/raw/orders.csv
data/raw/order_products__prior.csv     (~578 MB, ~32M rows)
data/raw/order_products__train.csv
```

The raw files are never modified. All processed data is written to `data/processed/`.

---

## 2. One-time setup on Windows

> Put the project in a folder **without spaces and outside OneDrive**,
> e.g. `C:\Projects\Grocery-Intelligence`. Spark on Windows often fails on
> paths with spaces or on synced OneDrive folders.

### Step 1 — Python 3.11
Install Python **3.11** from https://www.python.org/downloads/ (tick *"Add python.exe to PATH"*).
PySpark 3.5 is not tested with newer Python versions.

### Step 2 — Java 17
1. Install **Eclipse Temurin JDK 17** (MSI installer) from https://adoptium.net/temurin/releases/?version=17
2. In the installer, enable **"Set JAVA_HOME variable"** and **"Add to PATH"**.
3. Open a **new** terminal and check: `java -version` should print `17.x`.

### Step 3 — Hadoop winutils (needed for Spark to write Parquet on Windows)
1. Open https://github.com/cdarlint/winutils and download the folder **`hadoop-3.3.6/bin`**
   (at least `winutils.exe` and `hadoop.dll`).
2. Put them in `C:\hadoop\bin\`.
3. Set the environment variables (Start → "Edit the system environment variables" → Environment Variables):
   - New user variable: `HADOOP_HOME` = `C:\hadoop`
   - Edit `Path` → New → `C:\hadoop\bin`
4. Close and reopen VS Code so it sees the new variables.

### Step 4 — Project environment in VS Code
1. Install the VS Code extensions **Python** and **Jupyter** (both by Microsoft).
2. Open the project folder in VS Code, then open a terminal (**Ctrl+`**) and run:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Press **Ctrl+Shift+P → "Python: Select Interpreter"** and choose `.venv`.

### Step 5 — Check everything
```bat
python check_setup.py
```
Every line should say `[OK]`. Any `[FIX]` line tells you exactly what is missing.

---

## 3. Running the project

**Two equivalent formats.** Each notebook exists twice in `notebooks/`:
* `*.ipynb` — Jupyter notebooks (recommended). Open in VS Code (choose the `.venv` kernel) or
  Jupyter and press **Run All**. They contain the same logic as the `.py` files, organised into
  cells with a few small helper functions to remove repeated code.
* `*.py` — the original `# %%` cell scripts, kept unchanged. Run them cell by cell in VS Code or
  with `python notebooks/01_big_data_analysis.py`.

Use **one** of the two formats; both write the same files to `data/processed`, `outputs/` and `models/`.

### 3.1 Notebook 01 — Big Data Analysis (PySpark)
Open `notebooks/01_big_data_analysis.ipynb` and run all cells **in order**
(or run `notebooks/01_big_data_analysis.py` cell by cell). Figures are also saved to `outputs/figures/`.

| Section | What it does | Time on a 16 GB laptop (approx.) |
|---|---|---|
| 0 – 1 | Start Spark, load the six CSVs, schemas, Parquet copy, samples, statistics | 5–10 min |
| 2 | Quality checks, cleaning, joined tables, before/after | 5–10 min |
| 3 – 4 | Product demand, reorders, customers, shopping times | 5–10 min |
| 5 | Market Basket Analysis with FP-Growth (slowest cell: 5.2) | 5–15 min |
| 6 | Correlation and key findings (`outputs/tables/kpis.json`) | < 1 min |

After the first full run you can restart from cell **0** and jump to cell **3.0** —
sections 3–6 read the saved Parquet files.

### 3.2 Notebook 02 — Machine Learning & XAI
Run `notebooks/02_machine_learning.ipynb` (or `.py`) top to bottom (needs notebook 01's outputs).

| Section | What it does | Time (approx.) |
|---|---|---|
| 7 | Spark builds the (customer, product) feature table; customer sample | 5–10 min |
| 8 – 10 | Cleaning checks, EDA, customer-based split | 1–3 min |
| 11 | Baselines + tuning of 3 models (Random Forest is the slowest) | 20–40 min |
| 12 – 14 | Test evaluation, error analysis, SHAP, save the pipeline | 2–5 min |

Settings at the top of the notebook (`N_CUSTOMERS`, `TUNE_ROWS`, `N_ITER`) control the run time.
Halve them if training is too slow.

Outputs: `models/reorder_pipeline/` (saved Spark ML pipeline: preprocessing + model), `models/model_metadata.json`,
`models/app_customers.parquet` (test customers for the app), and `outputs/tables/ml_*.csv`.

### 3.3 The dashboard
```bat
streamlit run app/app.py
```
Open http://localhost:8501. The app only reads the small files created by the two notebooks.
The model pages start a local Spark session (Java 17, as in Step 2) to load the saved Spark ML pipeline. If a file is missing it tells you which notebook to run.

**What-if Predictor page:** type your own customer and product values and get a reorder score
with a SHAP explanation. Every input is validated first (required fields, numbers only, whole
numbers, allowed ranges, impossible combinations such as "last bought" after the customer's last
order, empty optional fields filled by the pipeline's imputer, and unknown departments), and clear
messages are shown instead of errors.

**Product emojis:** every product card, chart label and product table shows an emoji that matches
the product (🍌 Banana, 🥛 Organic Whole Milk, 🥑 Organic Hass Avocado …). The matching rules are in
`app/utils.py` (`product_emoji`); products without a rule get their department's emoji. Emojis are
presentation only — product names and all numbers are unchanged.

**Sidebar picture:** `app/assets/sidebar_produce.jpg` (a produce illustration). To use your own photo,
replace that file with any JPG of the same name (portrait works best, about 600 × 660 px).
Other optional photos are described in `app/assets/IMAGE_GUIDE.md`.

While a notebook cell runs you can watch Spark at the **Spark UI** link printed by cell 0
(usually http://localhost:4040).

### Spark configuration (in `src/config.py`)
| Setting | Value | Why |
|---|---|---|
| `master` | `local[4]` | 4 parallel tasks: enough speed while keeping FP-Growth within 16 GB RAM |
| `spark.driver.memory` | `8g` | In local mode the driver *is* Spark; leaves ~8 GB for Windows + VS Code |
| `spark.sql.shuffle.partitions` | `32` | Default 200 is meant for clusters; 32 suits one machine |
| `spark.driver.maxResultSize` | `2g` | Safety limit on data returned to Python |

If your laptop struggles, lower the memory without editing code:
`set SPARK_DRIVER_MEMORY=6g` before starting VS Code from the same terminal.

---

## 4. Troubleshooting

| Error message contains | Fix |
|---|---|
| `JAVA_HOME is not set` / `Java gateway process exited` | Step 2; reopen VS Code |
| `winutils` / `HADOOP_HOME` / `UnsatisfiedLinkError ... NativeIO` | Step 3. If it persists, also copy `hadoop.dll` into `C:\Windows\System32` |
| `Python worker failed to connect back` | Make sure VS Code uses the `.venv` interpreter (Step 4.3) |
| `java.lang.OutOfMemoryError` | Close other programs, or `set SPARK_DRIVER_MEMORY=6g` |
| `FileNotFoundError ... data/raw` | Put the six CSVs in `data/raw/` with their original names |
| A warning about deleting a temp folder when Spark stops | Harmless on Windows; ignore it |

---

## 5. Project structure

```
Grocery-Intelligence/
├── data/raw/                  original CSVs (never modified)
├── data/processed/            Parquet outputs from Spark
├── notebooks/
│   ├── 01_big_data_analysis.ipynb Jupyter notebook: sections 1–6
│   ├── 01_big_data_analysis.py    original # %% version (unchanged)
│   ├── 02_machine_learning.ipynb  Jupyter notebook: sections 7–14
│   └── 02_machine_learning.py     original # %% version (unchanged)
├── src/
│   ├── config.py              paths, colours, Spark session
│   ├── data_processing.py     loading, quality checks, cleaning, joined tables
│   ├── big_data_analysis.py   EDA aggregations + FP-Growth
│   ├── feature_engineering.py ML feature table (Spark)
│   ├── model_training.py      split, pipeline, models, tuning, metrics
│   ├── explainability.py      SHAP helpers
│   └── viz.py                 notebook figure style
├── app/
│   ├── app.py                 entry point + navigation
│   ├── utils.py               cached loading, theme, cards, images
│   ├── style.css              grocery dark theme
│   ├── views/        overview, big_data, machine_learning, predictions, about
│   └── assets/                logo + photos (see IMAGE_GUIDE.md)
├── outputs/tables/            small CSV/JSON results (used by the app and the report)
├── outputs/figures/           PNG figures for the report
├── models/                    saved pipeline + metadata + app data
├── .streamlit/config.toml     app theme
├── check_setup.py             environment checker
├── report.md                  project report (+ presentation guide in the appendix)
└── requirements.txt
```

## 6. Presentation / demo

See the appendix of `report.md` for a 10–12 minute demo script and likely questions.
