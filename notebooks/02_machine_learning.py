# %% [markdown]
# # Grocery Intelligence — Part 2: Machine Learning & Explainable AI
#
# **Run `01_big_data_analysis.py` first** (it creates the Parquet tables used here).
# Run the cells from top to bottom in VS Code.
#
# 7. Problem definition & data understanding
# 8. Data cleaning
# 9. EDA for the ML table
# 10. Preprocessing (X, y, customer-based split, pipeline)
# 11. Models: baselines, tuning, comparison
# 12. Final evaluation on the untouched test set + error analysis + reliability
# 13. Explainable AI (SHAP)
# 14. Save the pipeline and the data used by the dashboard

# %% 0. Setup
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "src").exists() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyspark
import shap
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression

from src import data_processing as dp
from src import explainability as xai
from src import feature_engineering as fe
from src import model_training as mt
from src import viz
from src.config import MODELS_DIR, OTHER_GREY, SERIES, TABLES_DIR, get_spark

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

# ---- Settings (sized for a 16 GB laptop) ---------------------------------------
N_CUSTOMERS = 12_000    # customers sampled for model training (~800K candidate rows)
TUNE_ROWS = 150_000     # rows (whole customers) used for the hyper-parameter search
N_ITER = 8              # random parameter combinations tried per model
SEED = mt.RANDOM_STATE  # 42 everywhere -> reproducible results


def save_table(df, name, show=True):
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    if show:
        print(df.to_string(index=False))


spark = get_spark()

# %% [markdown]
# ## 7. Problem Definition & Data Understanding
#
# **Real-world problem.** A grocery app wants to pre-fill a customer's next basket
# ("Buy it again") with the products they are most likely to reorder.
# **Users:** online grocery customers (faster checkout) and the retailer (better
# recommendations, demand planning).
#
# **ML task:** binary classification on (customer, product) pairs.
# * **Input:** the customer's history with the product, the customer's habits,
#   the product's popularity and the timing of the next order.
# * **Target `label`:** 1 if a previously bought product appears in the customer's
#   next order (`eval_set = train`), else 0.
# * **Output:** a score between 0 and 1 used to RANK products. It is not presented as a
#   probability unless the reliability check (section 12.4) supports that.
#
# **Success criteria:** beat a simple baseline on F1 and PR-AUC on the untouched test
# set, and give explanations a customer or analyst can understand.
#
# **Limitations:** only previously bought products are candidates (no cold-start);
# customers whose next order is in the hidden `test` set have no label and are excluded.

# %% 7.1 Build the feature table with Spark (full data, all ~131K train customers)
start = time.time()
details = dp.load_parquet(spark, "prior_order_details")
order_table = dp.load_parquet(spark, "prior_orders_summary")
orders = dp.load_parquet(spark, "orders")
train_items = dp.load_parquet(spark, "order_products_train")

feature_table = fe.build_feature_table(details, order_table, orders, train_items)
dp.save_parquet(feature_table, "ml_features")
feature_table = dp.load_parquet(spark, "ml_features")
n_rows, n_users = feature_table.count(), feature_table.select("user_id").distinct().count()
print(f"Feature table: {n_rows:,} candidate rows for {n_users:,} customers ({time.time() - start:.0f}s)")
feature_table.groupBy("label").count().show()

# %% 7.2 Reproducible customer sample for model training
sample_sdf = fe.sample_customers(feature_table, N_CUSTOMERS, seed=SEED)
dp.save_parquet(sample_sdf, "ml_sample")
data = dp.load_parquet(spark, "ml_sample").toPandas()

# Names are added only for display (they are NOT model features)
names = dp.load_parquet(spark, "products_full").select("product_id", "product_name", "aisle").toPandas()
data = data.merge(names, on="product_id", how="left")
print(f"Sample: {len(data):,} rows | {data['user_id'].nunique():,} customers | "
      f"positive rate {data['label'].mean():.2%}  (full table: "
      f"{feature_table.filter('label = 1').count() / n_rows:.2%})")

# %% 7.3 Shape, data types, random records, statistics
print("Shape:", data.shape)
print(data.dtypes.to_string())
print("\nRandom records:")
print(data.sample(5, random_state=SEED)[["user_id", "product_name"] + fe.ALL_FEATURES[:8] + ["label"]].to_string())
print("\nSummary statistics:")
print(data[fe.NUMERIC_FEATURES].describe().T.round(2).to_string())
print("\nUnique values:")
print(data[["user_id", "product_id", "department"]].nunique().to_string())

# %% 7.4 Target balance, IDs and leakage check
balance = data["label"].value_counts().rename_axis("label").reset_index(name="rows")
balance["share_pct"] = (100 * balance["rows"] / len(data)).round(2)
save_table(balance, "ml_target_balance")
print("""
* user_id / product_id are identifiers: kept for grouping and display, NOT used as features.
* No personal data exists (customers are anonymous numbers).
* Leakage check: no feature uses the products of the target order (they only form the label);
  target-order timing (t_*) is known when the order starts.""")

# %% [markdown]
# ## 8. Data Cleaning

# %% 8.1 Missing values and duplicates
missing = data[fe.ALL_FEATURES].isna().sum()
print("Missing values per feature:\n", missing[missing > 0].to_string() if missing.any() else "none")
dups = data.duplicated(["user_id", "product_id"]).sum()
print(f"Duplicate (user_id, product_id) rows: {dups}")
print("Decision: the pipeline still contains a median/most-frequent imputer as a safety net "
      "for new inputs in the app.")

# %% 8.2 Invalid values
checks = {
    "negative counts": (data[["up_times_bought", "p_purchases", "u_total_orders"]] < 0).any(axis=1).sum(),
    "rates outside 0-1": (~data[["up_order_rate", "p_reorder_rate", "u_reorder_ratio",
                                 "aisle_reorder_rate"]].stack().between(0, 1)).sum(),
    "orders_since_last < 0": (data["up_orders_since_last"] < 0).sum(),
    "times bought > total orders": (data["up_times_bought"] > data["u_total_orders"]).sum(),
}
for name, n in checks.items():
    print(f"{name:<30} {n}")

# %% 8.3 Outliers (IQR rule)
outlier_rows = []
for col in fe.NUMERIC_FEATURES:
    q1, q3 = data[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((data[col] < q1 - 1.5 * iqr) | (data[col] > q3 + 1.5 * iqr)).sum()
    outlier_rows.append({"feature": col, "q1": round(q1, 2), "q3": round(q3, 2),
                         "outliers": int(n_out), "outlier_pct": round(100 * n_out / len(data), 2),
                         "skewness": round(data[col].skew(), 2)})
outliers = pd.DataFrame(outlier_rows)
save_table(outliers, "ml_feature_outliers")
print("""
Decision: KEEP outliers. They are real behaviour (very loyal customers, best-selling
products), not data errors, and removing them would hide the most habitual purchases. Tree models are not affected by extreme values; Logistic Regression uses
standard scaling and regularisation.""")

# %% [markdown]
# ## 9. EDA for the ML Table

# %% 9.1 Distributions (histograms) of key features
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col, color in zip(axes, ["up_times_bought", "up_order_rate", "up_orders_since_last"], SERIES):
    ax.hist(data[col], bins=40, color=color)
    ax.set_title(xai.friendly(col), fontsize=10)
viz.save_figure(fig, "9_1_feature_histograms")

# %% 9.2 Feature vs target (boxplots) and target rate by group
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["up_order_rate", "up_orders_since_last", "p_reorder_rate"]):
    groups = [data.loc[data["label"] == k, col] for k in (0, 1)]
    ax.boxplot(groups, tick_labels=["Not reordered", "Reordered"], showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=SERIES[1]), medianprops=dict(color="#F4EBD5"))
    ax.set_title(xai.friendly(col), fontsize=10)
viz.save_figure(fig, "9_2_features_vs_target")

by_times = data.assign(times=data["up_times_bought"].clip(upper=20)).groupby("times")["label"].mean()
by_dept = data.groupby("department")["label"].agg(["mean", "size"]).sort_values("mean")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(by_times.index, by_times.values, color=SERIES[0], marker="o", markersize=4)
axes[0].set_title("Reorder rate by times bought before (20 = 20+)")
axes[0].set_xlabel("Times the customer bought the product")
axes[0].set_ylabel("Share in next order")
axes[1].barh(by_dept.index, by_dept["mean"], color=SERIES[2], height=0.6)
axes[1].set_title("Share in next order by department")
viz.save_figure(fig, "9_2_target_rate_by_group")

# Count plot of the most important categorical feature
fig, ax = viz.new_figure(10, 4.5)
counts = data["department"].value_counts()
ax.bar(counts.index, counts.values, color=SERIES[1])
ax.set_title("Candidate rows per department")
ax.tick_params(axis="x", rotation=60)
viz.save_figure(fig, "9_2_department_counts")

# %% 9.3 Correlation heatmap and multicollinearity (VIF)
corr = data[fe.NUMERIC_FEATURES + ["label"]].corr(method="spearman").round(2)
corr.to_csv(TABLES_DIR / "ml_feature_correlation.csv")
fig, ax = viz.new_figure(11, 9)
im = ax.imshow(corr.values, cmap="BrBG", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
ax.grid(False)
ax.set_title("Spearman correlation of features (and label)")
fig.colorbar(im, ax=ax)
viz.save_figure(fig, "9_3_feature_correlation")


def vif_table(df, columns):
    """VIF = 1 / (1 - R²) when one feature is predicted from all the others."""
    rows = []
    for col in columns:
        others = [c for c in columns if c != col]
        sdf = VectorAssembler(inputCols=others, outputCol="X").transform(spark.createDataFrame(df))
        r2 = LinearRegression(featuresCol="X", labelCol=col).fit(sdf).summary.r2
        rows.append({"feature": col, "vif": round(1 / max(1 - r2, 1e-6), 1)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False)


vif = vif_table(data[fe.NUMERIC_FEATURES].sample(50_000, random_state=SEED).fillna(0), fe.NUMERIC_FEATURES)
save_table(vif, "ml_vif")
print("\nVIF > 10 means a feature is largely explained by others. Tree models handle this; "
      "for Logistic Regression it can make single coefficients unstable, but L2 "
      "regularisation (parameter regParam) limits the effect. We keep all features and compare models.")

# %% 9.4 Relationship between two key numeric features (scatter)
s = data.sample(6000, random_state=SEED)
fig, ax = viz.new_figure(9, 5)
for label, color, name in [(0, OTHER_GREY, "Not in next order"), (1, SERIES[0], "In next order")]:
    part = s[s["label"] == label]
    ax.scatter(part["up_orders_since_last"], part["up_order_rate"], s=8, alpha=0.5, color=color, label=name)
ax.set_xlabel("Orders since last bought")
ax.set_ylabel("Share of orders with the product")
ax.set_title("Frequently and recently bought products are reordered")
ax.legend()
viz.save_figure(fig, "9_4_scatter_rate_vs_recency")

# %% 9.5 EDA findings (computed)
corr_label = corr["label"].drop("label").sort_values(key=abs, ascending=False)
ml_findings = [
    f"Only {data['label'].mean():.1%} of candidate products are in the next order: the classes are "
    f"imbalanced, so accuracy alone would be misleading (predicting 'no' always gives "
    f"{1 - data['label'].mean():.1%} accuracy).",
    f"The strongest single signal is '{xai.friendly(corr_label.index[0])}' "
    f"(Spearman correlation {corr_label.iloc[0]:+.2f} with the label).",
    f"Products bought once are in the next order {by_times.iloc[0]:.1%} of the time; products bought "
    f"{int(by_times.index[-1])}+ times: {by_times.iloc[-1]:.1%}.",
    f"Department matters: {by_dept.index[-1]} has the highest next-order share ({by_dept['mean'].iloc[-1]:.1%}), "
    f"{by_dept.index[0]} the lowest ({by_dept['mean'].iloc[0]:.1%}).",
]
for i, f in enumerate(ml_findings, 1):
    print(f"{i}. {f}")

# %% [markdown]
# ## 10. Preprocessing
#
# | Feature group | Features | Why |
# |---|---|---|
# | Customer | u_total_orders, u_avg_days_between, u_avg_basket_size, u_reorder_ratio, u_distinct_products | loyal, frequent shoppers reorder more |
# | Product | p_purchases, p_buyers, p_reorder_rate, p_avg_cart_position, aisle_reorder_rate, department | staples (milk, bananas) are reordered more |
# | Customer × product | up_times_bought, up_order_rate, up_orders_since_last, up_rate_since_first, up_avg_cart_position | the customer's own habit with this product |
# | Next order timing | t_order_dow, t_order_hour, t_days_since_prior | a long gap can mean a bigger stock-up order |
#
# **Removed / not used:** user_id, product_id (identifiers), product_name and aisle name
# (text, display only; aisle information enters through aisle_reorder_rate), the
# helper columns up_first_order / up_last_order (replaced by the ratio features).

# %% 10.1 Define X and y, split by customer
X_cols = fe.ALL_FEATURES
train_df, val_df, test_df = mt.split_by_customer(data)
for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
    print(f"{name:<11} rows {len(part):>8,} | customers {part['user_id'].nunique():>6,} | "
          f"positive rate {part['label'].mean():.2%}")

overlap = (set(train_df.user_id) & set(test_df.user_id)) | (set(train_df.user_id) & set(val_df.user_id))
print(f"Customers in more than one set: {len(overlap)}  (must be 0)")

X_train, y_train, g_train = train_df[X_cols], train_df["label"], train_df["user_id"]
X_val, y_val = val_df[X_cols], val_df["label"]
X_test, y_test = test_df[X_cols], test_df["label"]

# %% 10.2 Class imbalance
print(f"Positive rate in training data: {y_train.mean():.2%}")
print("""Handling: we do NOT oversample. Instead (1) we evaluate with F1, PR-AUC and ROC-AUC,
(2) we choose the decision threshold on the validation set, and (3) the tuning step can
choose balanced class weights (weightCol). All of these use training/validation data only.""")

# %% [markdown]
# ## 11. Model Development

# %% 11.1 Baselines (default hyper-parameters)
tune_df = mt.subsample_customers(train_df, TUNE_ROWS)
X_tune, y_tune, g_tune = tune_df[X_cols], tune_df["label"], tune_df["user_id"]
print(f"Tuning/CV subset: {len(tune_df):,} rows from {tune_df['user_id'].nunique():,} customers")

results, fitted = [], {}
for name, model in mt.default_models().items():
    pipe = mt.make_pipeline(model, fe.NUMERIC_FEATURES, fe.CATEGORICAL_FEATURES)
    cv = mt.cv_score(pipe, X_tune, y_tune, g_tune)
    pipe, seconds = mt.fit_timed(pipe, X_train, y_train)
    metrics, _ = mt.evaluate_on(pipe, X_val, y_val)
    results.append({"model": name, "version": "baseline", "cv_pr_auc": cv.mean(), **metrics,
                    "train_seconds": seconds, "size_mb": mt.model_size_mb(pipe),
                    "complexity": mt.describe_complexity(pipe)})
    fitted[(name, "baseline")] = pipe
    print(f"{name:<20} CV PR-AUC {cv.mean():.4f} | val F1 {metrics['f1']:.4f} | {seconds:.0f}s")

# %% 11.2 Hyper-parameter tuning (randomised search, 3-fold customer-based CV on the tuning subset)
best_params = {}
for name, model in mt.default_models().items():
    start = time.time()
    pipe = mt.make_pipeline(model, fe.NUMERIC_FEATURES, fe.CATEGORICAL_FEATURES)
    search = mt.tune(pipe, mt.SEARCH_SPACES[name], X_tune, y_tune, g_tune, n_iter=N_ITER)
    best_params[name] = search.best_params_
    print(f"{name:<20} best CV PR-AUC {search.best_score_:.4f} in {time.time() - start:.0f}s")
    print("   ", {k.replace('model__', ''): v for k, v in search.best_params_.items()})

    # Refit the best settings on the FULL training set
    tuned = mt.set_params(mt.make_pipeline(model, fe.NUMERIC_FEATURES, fe.CATEGORICAL_FEATURES), search.best_params_)
    tuned, seconds = mt.fit_timed(tuned, X_train, y_train)
    metrics, _ = mt.evaluate_on(tuned, X_val, y_val)
    results.append({"model": name, "version": "tuned", "cv_pr_auc": search.best_score_, **metrics,
                    "train_seconds": seconds, "size_mb": mt.model_size_mb(tuned),
                    "complexity": mt.describe_complexity(tuned)})
    fitted[(name, "tuned")] = tuned

# %% 11.3 Compare default vs tuned on the VALIDATION set
comparison = pd.DataFrame(results).round(4)
save_table(comparison[["model", "version", "cv_pr_auc", "pr_auc", "roc_auc", "f1", "precision",
                       "recall", "accuracy", "threshold", "train_seconds", "size_mb", "complexity"]],
           "ml_model_comparison")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
pivot = comparison.pivot(index="model", columns="version", values="pr_auc")
pivot.plot.bar(ax=axes[0], color=[OTHER_GREY, SERIES[0]], rot=0)
axes[0].set_title("Validation PR-AUC: baseline vs tuned")
pivot_t = comparison.pivot(index="model", columns="version", values="train_seconds")
pivot_t.plot.bar(ax=axes[1], color=[OTHER_GREY, SERIES[1]], rot=0)
axes[1].set_title("Training time (seconds)")
viz.save_figure(fig, "11_3_model_comparison")

# %% 11.4 Select the final model (by validation PR-AUC)
best_row = comparison.sort_values("pr_auc", ascending=False).iloc[0]
final_name, final_version = best_row["model"], best_row["version"]
final_pipe = fitted[(final_name, final_version)]
threshold = float(best_row["threshold"])
print(f"Selected: {final_name} ({final_version}) - highest validation PR-AUC {best_row['pr_auc']:.4f}")
print(f"Decision threshold (best F1 on validation): {threshold:.3f}")

# %% 11.5 Do the engineered features help? (same model type, with vs without)
ablation = []
for label, num_cols, cat_cols in [("Basic counts only", fe.BASIC_FEATURES, []),
                                  ("All engineered features", fe.NUMERIC_FEATURES, fe.CATEGORICAL_FEATURES)]:
    model = mt.default_models()[final_name]
    pipe = mt.make_pipeline(model, num_cols, cat_cols)
    if final_version == "tuned":
        pipe = mt.set_params(pipe, best_params[final_name])
    pipe, _ = mt.fit_timed(pipe, train_df[num_cols + cat_cols], y_train)
    m, _ = mt.evaluate_on(pipe, val_df[num_cols + cat_cols], y_val)
    ablation.append({"feature_set": label, "n_features": len(num_cols + cat_cols),
                     "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"], "f1": m["f1"]})
save_table(pd.DataFrame(ablation).round(4), "ml_feature_ablation")

# %% [markdown]
# ## 12. Final Evaluation (test set used ONCE)

# %% 12.1 Test metrics and validation vs test
val_metrics, val_scores = mt.evaluate_on(final_pipe, X_val, y_val, threshold)
test_metrics, test_scores = mt.evaluate_on(final_pipe, X_test, y_test, threshold)
val_vs_test = pd.DataFrame([{"set": "validation", **val_metrics}, {"set": "test", **test_metrics}]).round(4)
save_table(val_vs_test, "ml_val_vs_test")

# %% 12.2 Confusion matrix, ROC and precision-recall curves (test)
cm = mt.confusion(y_test, test_scores, threshold)
pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(
    TABLES_DIR / "ml_confusion_matrix.csv")
fpr, tpr, _ = mt.roc_points(y_test, test_scores)
prec, rec, _ = mt.precision_recall_points(y_test, test_scores)
step = max(1, len(fpr) // 300)          # keep ~300 points for the dashboard
pd.DataFrame({"fpr": fpr[::step], "tpr": tpr[::step]}).to_csv(TABLES_DIR / "ml_roc_curve.csv", index=False)
step = max(1, len(prec) // 300)
pd.DataFrame({"recall": rec[::step], "precision": prec[::step]}).to_csv(TABLES_DIR / "ml_pr_curve.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
axes[0].imshow(cm, cmap=viz.BRASS_CMAP)
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="#20201E", fontsize=12)
axes[0].set_xticks([0, 1], ["Pred: no", "Pred: yes"])
axes[0].set_yticks([0, 1], ["Actual: no", "Actual: yes"])
axes[0].grid(False)
axes[0].set_title("Confusion matrix (test)")
axes[1].plot(fpr, tpr, color=SERIES[0], linewidth=2, label=f"AUC {test_metrics['roc_auc']:.3f}")
axes[1].plot([0, 1], [0, 1], color=OTHER_GREY, linestyle="--")
axes[1].set_title("ROC curve (test)")
axes[1].set_xlabel("False positive rate")
axes[1].set_ylabel("True positive rate")
axes[1].legend()
axes[2].plot(rec, prec, color=SERIES[1], linewidth=2, label=f"PR-AUC {test_metrics['pr_auc']:.3f}")
axes[2].axhline(y_test.mean(), color=OTHER_GREY, linestyle="--", label="Random")
axes[2].set_title("Precision-recall curve (test)")
axes[2].set_xlabel("Recall")
axes[2].set_ylabel("Precision")
axes[2].legend()
viz.save_figure(fig, "12_2_test_evaluation")

# %% 12.3 Error analysis - where does the model fail?
test_pred = (test_scores >= threshold).astype(int)
err_times = mt.error_breakdown(test_df, y_test.values, test_pred, "up_times_bought",
                               bins=[0, 1, 2, 3, 5, 10, 20, 100])
err_dept = mt.error_breakdown(test_df, y_test.values, test_pred, "department")
save_table(err_times, "ml_error_by_times_bought")
save_table(err_dept.sort_values("false_negatives", ascending=False), "ml_error_by_department", show=False)

errors = test_df.assign(score=test_scores, predicted=test_pred)
fn = errors[(errors["label"] == 1) & (errors["predicted"] == 0)]
fp = errors[(errors["label"] == 0) & (errors["predicted"] == 1)]
print(f"\nFalse negatives: {len(fn):,} | median times bought {fn['up_times_bought'].median():.0f}")
print(f"False positives: {len(fp):,} | median times bought {fp['up_times_bought'].median():.0f}")
print("\nExamples of missed reorders (false negatives):")
print(fn.nlargest(5, "score")[["product_name", "up_times_bought", "up_orders_since_last", "score"]].to_string(index=False))
print("\nExamples of wrong predictions (false positives):")
print(fp.nlargest(5, "score")[["product_name", "up_times_bought", "up_orders_since_last", "score"]].to_string(index=False))

# %% 12.4 Reliability: are the scores calibrated probabilities?
frac_pos, mean_score, brier = mt.calibration(y_test, test_scores, n_bins=10)
calib = pd.DataFrame({"mean_score": mean_score.round(4), "observed_rate": frac_pos.round(4)})
save_table(calib, "ml_calibration")
max_gap = float(np.abs(frac_pos - mean_score).max())
scores_are_calibrated = max_gap < 0.05
print(f"\nBrier score {brier:.4f} | largest gap between score and observed rate: {max_gap:.3f}")
print("Conclusion:", "scores are close to observed rates." if scores_are_calibrated else
      "scores are NOT calibrated probabilities - the dashboard shows them as ranking SCORES.")

fig, ax = viz.new_figure(6, 5)
ax.plot([0, 1], [0, 1], color=OTHER_GREY, linestyle="--", label="Perfect calibration")
ax.plot(mean_score, frac_pos, color=SERIES[0], marker="o", linewidth=2, label="Model")
ax.set_xlabel("Average model score")
ax.set_ylabel("Observed share reordered")
ax.set_title("Reliability (calibration) curve - test")
ax.legend()
viz.save_figure(fig, "12_4_calibration")

# %% [markdown]
# ## 13. Explainable AI (SHAP)

# %% 13.1 Global explanation - which features drive the predictions?
shap_sample = X_test.sample(min(3000, len(X_test)), random_state=SEED)
background = X_train.sample(min(500, len(X_train)), random_state=SEED)
explainer = xai.make_explainer(final_pipe, background)
shap_df = xai.shap_table(explainer, final_pipe, shap_sample)
importance = xai.global_importance(shap_df)
save_table(importance, "ml_shap_importance")

top = importance.head(12).iloc[::-1]
fig, ax = viz.new_figure(9, 5.5)
ax.barh(top["description"], top["mean_abs_shap"], color=SERIES[0], height=0.6)
ax.set_title("Global feature importance (mean |SHAP|)")
ax.set_xlabel("Average impact on the model score")
viz.save_figure(fig, "13_1_shap_importance")

# SHAP summary (beeswarm): each dot = one prediction; colour = feature value
display_X = shap_sample.copy()
display_X["department"] = display_X["department"].astype("category").cat.codes
shap.summary_plot(shap_df[importance["feature"]].values, display_X[importance["feature"]],
                  feature_names=list(importance["description"]), max_display=12, show=False)
plt.title("SHAP summary plot (test sample)")
viz.save_figure(plt.gcf(), "13_1_shap_summary")

# %% 13.2 Local explanation - why this prediction?
sample_scores = mt.positive_scores(final_pipe, shap_sample)
examples = {"likely to be reordered": shap_sample.index[np.argmax(sample_scores)],
            "unlikely to be reordered": shap_sample.index[np.argmin(sample_scores)]}
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, (title, idx) in zip(axes, examples.items()):
    expl = xai.explain_row(shap_df.loc[idx], shap_sample.loc[idx]).head(8).iloc[::-1]
    colors = [SERIES[2] if c > 0 else SERIES[4] for c in expl["contribution"]]
    ax.barh(expl["description"], expl["contribution"], color=colors, height=0.6)
    ax.axvline(0, color=OTHER_GREY)
    product = test_df.loc[idx, "product_name"]
    ax.set_title(f"{viz.short(product, 35)}\nscore {mt.positive_scores(final_pipe, shap_sample.loc[[idx]])[0]:.2f}"
                 f" ({title})", fontsize=10)
    print(f"\n{product} - {title}:")
    for sentence in xai.plain_language(xai.explain_row(shap_df.loc[idx], shap_sample.loc[idx])):
        print("  •", sentence)
viz.save_figure(fig, "13_2_shap_local_examples")

# %% 13.3 Do the explanations make sense? (domain check)
# Write your interpretation in the report AFTER looking at these results.
top3 = importance.head(3)
print("The three most influential features are:")
for _, r in top3.iterrows():
    direction = np.corrcoef(shap_sample[r["feature"]].astype(float), shap_df[r["feature"]])[0, 1] \
        if r["feature"] != "department" else np.nan
    trend = ("higher values RAISE the score" if direction > 0.1 else
             "higher values LOWER the score" if direction < -0.1 else "mixed / non-linear effect")
    print(f"  • {r['description']} ({r['feature']}): {trend}")
print("""
Questions for the report: Do these directions match grocery common sense (e.g. habitual,
frequently bought products being reordered)? Which customers/products could the model treat
unfairly (occasional shoppers, rare products)? Remember: it cannot suggest never-bought products.""")

# %% [markdown]
# ## 14. Save the Final Pipeline and Dashboard Data

# %% 14.1 Save model + metadata
final_pipe.write().overwrite().save(str(MODELS_DIR / "reorder_pipeline"))
metadata = {
    "model_name": final_name,
    "model_version": final_version,
    "best_params": {k.replace("model__", ""): v for k, v in best_params.get(final_name, {}).items()},
    "numeric_features": fe.NUMERIC_FEATURES,
    "categorical_features": fe.CATEGORICAL_FEATURES,
    "threshold": threshold,
    "scores_are_calibrated": bool(scores_are_calibrated),
    "brier_score": round(brier, 4),
    "validation_metrics": {k: round(float(v), 4) for k, v in val_metrics.items()},
    "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
    "n_customers_sampled": int(data["user_id"].nunique()),
    "n_rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
    "positive_rate": round(float(data["label"].mean()), 4),
    "ml_findings": ml_findings,
    "spark_version": pyspark.__version__,
}
with open(MODELS_DIR / "model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2, default=str)
print(json.dumps(metadata["test_metrics"], indent=2))

# %% 14.2 Data for the Predictions page: TEST customers only (never seen in training)
cadence = dp.load_parquet(spark, "user_cadence").select("user_id", "cadence_group").toPandas()
app_rows = test_df.merge(cadence, on="user_id", how="left")
app_rows[["user_id", "product_id", "product_name", "aisle", "cadence_group"] + X_cols + ["label"]] \
    .to_parquet(MODELS_DIR / "app_customers.parquet", index=False)
background.to_parquet(MODELS_DIR / "shap_background.parquet", index=False)
print(f"Saved {app_rows['user_id'].nunique():,} test customers for the dashboard")

# %% 14.3 Re-load check: the saved pipeline gives identical scores
reloaded = mt.load_pipeline(MODELS_DIR / "reorder_pipeline")
same = np.allclose(mt.positive_scores(reloaded, X_test.head(1000)), test_scores[:1000])
print("Reloaded pipeline gives identical scores:", same)
