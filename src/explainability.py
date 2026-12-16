"""
explainability.py
-----------------
SHAP explanations for the final model (global and local).

SHAP gives every feature a contribution for one prediction:
  positive value -> pushes the model score UP   (more likely to be reordered)
  negative value -> pushes the model score DOWN
For tree models the contributions are in "log-odds" units of the score;
we only use their sign and size to explain, never as probabilities.

The 'department' column is one-hot encoded into many 0/1 columns by the
pipeline. To keep explanations readable we add those columns back together
into ONE 'department' contribution (SHAP values can be summed this way).
"""

import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from pyspark.ml import PipelineModel
from pyspark.ml.classification import GBTClassificationModel, LogisticRegressionModel

from src import model_training as mt

FRIENDLY_NAMES = {
    "u_total_orders": "Customer's number of past orders",
    "u_avg_days_between": "Customer's average days between orders",
    "u_avg_basket_size": "Customer's average basket size",
    "u_reorder_ratio": "Customer's overall reorder habit",
    "u_distinct_products": "Different products the customer has bought",
    "p_purchases": "Product popularity (all customers)",
    "p_buyers": "Number of customers who buy the product",
    "p_reorder_rate": "Product's reorder rate (all customers)",
    "p_avg_cart_position": "Product's usual cart position",
    "aisle_reorder_rate": "Aisle's reorder rate",
    "up_times_bought": "Times this customer bought the product",
    "up_order_rate": "Share of the customer's orders with this product",
    "up_orders_since_last": "Orders since the customer last bought it",
    "up_rate_since_first": "Purchase rate since first buying it",
    "up_avg_cart_position": "Customer's usual cart position for it",
    "t_order_dow": "Day of the next order",
    "t_order_hour": "Hour of the next order",
    "t_days_since_prior": "Days since the previous order",
    "department": "Product department",
}


def friendly(name):
    return FRIENDLY_NAMES.get(name, name)


def transform(pipeline, X):
    """Apply the fitted preprocessing stages and return a dense array + clean names."""
    prep = PipelineModel(stages=pipeline.stages[:-1])
    out = prep.transform(mt.to_spark(X)).select("_row", "features").toPandas().sort_values("_row")
    Xt = np.vstack([v.toArray() for v in out["features"]])
    numeric = [s.getInputCols() for s in pipeline.stages if type(s).__name__ == "ImputerModel"][0]
    names = list(numeric) + [f"{s.getInputCol()}_{label}" for s in pipeline.stages     # one-hot columns
                             if type(s).__name__ == "StringIndexerModel" for label in s.labels]
    return Xt, names


def tree_dict(model):
    """
    Spark tree ensemble -> SHAP's dictionary format, read from the node table Spark
    writes when it saves the model. Same values as SHAP's built-in Spark support, which
    visits every node through the JVM and is far too slow for large forests.
    """
    gbt = isinstance(model, GBTClassificationModel)
    with tempfile.TemporaryDirectory() as tmp:
        model.write().overwrite().save(tmp)
        nodes = pq.read_table(tmp + "/data").flatten().flatten().to_pandas()
    weights = np.asarray(model.treeWeights)
    trees = []
    for tree_id, t in nodes.sort_values(["treeID", "nodeData.id"]).groupby("treeID"):
        stats = np.vstack(t["nodeData.impurityStats"].to_numpy())
        if gbt:   # regression trees on the log-odds, scaled by the learning rate
            value, count = t[["nodeData.prediction"]].to_numpy() * weights[tree_id], stats[:, 0]
        else:     # class shares, averaged over the trees
            value, count = stats / stats.sum(1, keepdims=True) * weights[tree_id] / weights.sum(), stats.sum(1)
        left = t["nodeData.leftChild"].to_numpy()        # -1 = leaf
        trees.append({
            "children_left": left, "children_right": t["nodeData.rightChild"].to_numpy(), "children_default": left,
            "feature": t["nodeData.split.featureIndex"].to_numpy(),
            "threshold": np.array([a[0] if len(a) else 0.0 for a in t["nodeData.split.leftCategoriesOrThreshold"]]),
            "value": value, "node_sample_weight": count,
        })
    return {"trees": trees, "tree_output": "raw_value" if gbt else "probability",
            **({"objective": "squared_error"} if gbt else {})}


def make_explainer(pipeline, background_X):
    """TreeExplainer for tree models, LinearExplainer for Logistic Regression."""
    model = pipeline.stages[-1]
    if isinstance(model, LogisticRegressionModel):
        background, _ = transform(pipeline, background_X)
        return shap.LinearExplainer((model.coefficients.toArray(), model.intercept), background)
    return shap.TreeExplainer(tree_dict(model))


def shap_table(explainer, pipeline, X):
    """
    SHAP values for the POSITIVE class, one column per ORIGINAL feature
    (the one-hot department columns are summed into 'department').
    """
    Xt, names = transform(pipeline, X)
    values = explainer.shap_values(Xt)
    if isinstance(values, list):          # some models return [class0, class1]
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                  # (rows, features, classes)
        values = values[:, :, 1]

    df = pd.DataFrame(values, columns=names, index=X.index)
    dept_cols = [c for c in df.columns if c.startswith("department_")]
    df["department"] = df[dept_cols].sum(axis=1)
    return df.drop(columns=dept_cols)


def base_value(explainer):
    value = np.asarray(explainer.expected_value).ravel()
    return float(value[-1])


def global_importance(shap_df):
    """Average absolute contribution of each feature (bigger = more influential)."""
    importance = shap_df.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": importance.index,
                         "description": [friendly(f) for f in importance.index],
                         "mean_abs_shap": importance.values.round(4)})


def explain_row(shap_row, x_row):
    """Contributions for ONE prediction, largest effect first."""
    out = pd.DataFrame({
        "feature": shap_row.index,
        "description": [friendly(f) for f in shap_row.index],
        "value": [x_row[f] for f in shap_row.index],
        "contribution": shap_row.values,
    })
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def format_value(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}" if abs(value) < 10 else f"{value:,.0f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def plain_language(explanation, top=3):
    """Turn the strongest contributions into short sentences."""
    sentences = []
    for _, r in explanation.head(top).iterrows():
        direction = "raises" if r["contribution"] > 0 else "lowers"
        sentences.append(f"{r['description']} = {format_value(r['value'])} → {direction} the score.")
    return sentences
