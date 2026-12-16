"""
model_training.py
-----------------
Spark MLlib part of the ML workflow: splitting, preprocessing pipeline,
the three models, tuning, evaluation and saving.

Everything that learns from data (imputer, scaler, encoder, model) lives in ONE
Spark ML Pipeline, so it is fitted on the training data only and the exact same
steps are re-used by the Streamlit app.

The notebook keeps the sampled data in pandas (for EDA and tables); the
functions below turn it into Spark DataFrames before training or scoring.
"""

import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (
    GBTClassificationModel, GBTClassifier, LogisticRegression, LogisticRegressionModel,
    RandomForestClassificationModel, RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import (
    Imputer, OneHotEncoder, QuantileDiscretizer, StandardScaler, StringIndexer, VectorAssembler,
)
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RANDOM_STATE = 42


def _spark():
    """The Spark session already started by the notebook / app (src.config.get_spark)."""
    return SparkSession.builder.getOrCreate()


def to_spark(X, y=None, groups=None):
    """
    pandas -> Spark DataFrame for MLlib. Adds:
      label      the target (if y is given)
      w_none / w_balanced   row weights (the Spark version of class_weight None / 'balanced')
      fold       customer-based fold 0-2 for cross-validation (if groups is given)
      _row       original row order, so scores come back in the same order
    """
    pdf = X.copy()
    if y is not None:
        pdf["label"] = np.asarray(y, dtype=float)
        positive = pdf["label"].mean()
        pdf["w_none"] = 1.0
        pdf["w_balanced"] = np.where(pdf["label"] == 1, 0.5 / positive, 0.5 / (1 - positive))
    if groups is not None:
        pdf["user_id"] = np.asarray(groups)
    pdf["_row"] = np.arange(len(pdf))
    # repartition: data stays in Spark partitions instead of a driver-side local table
    # (otherwise every cross-validation query copies all rows in the driver -> out of memory)
    sdf = _spark().createDataFrame(pdf.reset_index(drop=True)).repartition(2)
    if groups is not None:   # all rows of one customer in the same fold (like GroupKFold)
        sdf = sdf.withColumn("fold", F.pmod(F.xxhash64("user_id", F.lit(RANDOM_STATE)), F.lit(3)).cast("int"))
    return sdf


# ===========================================================================
# Splitting
# ===========================================================================
def split_by_customer(df, test_size=0.15, val_size=0.15, seed=RANDOM_STATE):
    """
    70% / 15% / 15% split by CUSTOMER: all rows of one customer go to the same
    set. Otherwise the model could see a customer's other products in training
    and look better than it really is on new customers.
    """
    users = _spark().createDataFrame(df[["user_id"]].drop_duplicates().sort_values("user_id"))
    parts = users.randomSplit([1 - test_size - val_size, val_size, test_size], seed=seed)
    ids = [set(p.toPandas()["user_id"]) for p in parts]
    return tuple(df[df["user_id"].isin(s)].reset_index(drop=True) for s in ids)


def subsample_customers(df, max_rows, seed=RANDOM_STATE):
    """Smaller set of whole customers (used to keep hyperparameter search fast)."""
    users = df["user_id"].drop_duplicates().sample(frac=1, random_state=seed)
    rows_per_user = df.groupby("user_id").size().loc[users]
    keep = users[rows_per_user.cumsum().values <= max_rows]
    return df[df["user_id"].isin(keep)].reset_index(drop=True)


# ===========================================================================
# Pipeline
# ===========================================================================
def build_preprocessor(numeric_features, categorical_features):
    """List of Spark ML stages; the last one writes the 'features' vector."""
    stages = [
        Imputer(strategy="median", inputCols=numeric_features,           # safety net for missing values
                outputCols=[f"{c}_imp" for c in numeric_features]),
        VectorAssembler(inputCols=[f"{c}_imp" for c in numeric_features], outputCol="num_vec"),
        StandardScaler(inputCol="num_vec", outputCol="num_scaled",        # needed by Logistic Regression
                       withMean=True, withStd=True),
    ]
    vector_cols = ["num_scaled"]
    for c in categorical_features:
        stages += [
            # handleInvalid="keep" puts unknown values in an extra last index, and dropLast
            # removes that index -> unknown category = all zeros (like handle_unknown="ignore")
            StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep"),
            OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe", dropLast=True),
        ]
        vector_cols.append(f"{c}_ohe")
    stages += [
        VectorAssembler(inputCols=vector_cols, outputCol="assembled"),
        # Identity step (no centring, no scaling) that drops the one-hot "categorical" metadata,
        # so tree models treat every column as a plain number, as in the original pipeline
        StandardScaler(inputCol="assembled", outputCol="features", withMean=False, withStd=False),
    ]
    return stages


def make_pipeline(model, numeric_features, categorical_features):
    return Pipeline(stages=build_preprocessor(numeric_features, categorical_features) + [model])


def set_params(pipeline, params):
    """Copy of the pipeline with the given model settings ("model__" = parameter of the model step)."""
    stages = pipeline.getStages()
    model = stages[-1].copy()
    model.setParams(**{k.replace("model__", ""): v for k, v in params.items()})
    return Pipeline(stages=stages[:-1] + [model])


def input_features(pipeline):
    """Columns a fitted pipeline was trained on (numeric first, then categorical)."""
    stages = pipeline.stages
    numeric = [s.getInputCols() for s in stages if type(s).__name__ == "ImputerModel"][0]
    categorical = [s.getInputCol() for s in stages if type(s).__name__ == "StringIndexerModel"]
    return list(numeric) + categorical


# The three algorithms (all left at their Spark MLlib defaults for the baseline)
def default_models():
    return {
        # Linear model: fast, easy to interpret, assumes a straight-line effect
        "Logistic Regression": LogisticRegression(maxIter=1000),
        # Many independent decision trees, averaged (bagging)
        "Random Forest": RandomForestClassifier(seed=RANDOM_STATE),
        # Trees built one after another, each fixing the previous errors (boosting).
        # GBTClassifier is Spark MLlib's Gradient Boosted Trees.
        "Gradient Boosting": GBTClassifier(seed=RANDOM_STATE),
    }


# Small, documented search spaces ("model__" = parameter of the model step).
# weightCol "w_balanced" = Spark version of class_weight="balanced".
SEARCH_SPACES = {
    "Logistic Regression": {
        "model__regParam": [0.0, 0.001, 0.01],
        "model__weightCol": ["w_none", "w_balanced"],
    },
    "Random Forest": {
        "model__numTrees": [50, 100],
        "model__maxDepth": [5, 8, 12],
        "model__minInstancesPerNode": [20, 50],
        "model__featureSubsetStrategy": ["sqrt"],
        "model__weightCol": ["w_none", "w_balanced"],
    },
    "Gradient Boosting": {
        "model__stepSize": [0.05, 0.1],
        "model__maxIter": [30, 50],
        "model__maxDepth": [2, 3, 4],
        "model__minInstancesPerNode": [50, 100],
        "model__weightCol": ["w_none", "w_balanced"],
    },
}


def _pr_auc_evaluator():
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                         metricName="areaUnderPR", numBins=0)


def tune(pipeline, search_space, X, y, groups, n_iter, scoring="average_precision"):
    """
    Randomised search with 3-fold cross-validation whose folds are split by
    customer (foldCol). Scoring = area under the precision-recall curve: it
    suits imbalanced data better than accuracy.
    """
    model = pipeline.getStages()[-1]
    builder = ParamGridBuilder()
    for name, values in search_space.items():
        builder = builder.addGrid(model.getParam(name.replace("model__", "")), values)
    grid = builder.build()
    grid = random.Random(RANDOM_STATE).sample(grid, min(n_iter, len(grid)))

    cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=_pr_auc_evaluator(),
                        foldCol="fold", seed=RANDOM_STATE, parallelism=1)
    cv_model = cv.fit(to_spark(X, y, groups))
    best = int(np.argmax(cv_model.avgMetrics))
    return _SearchResult({f"model__{p.name}": v for p, v in grid[best].items()},
                         float(cv_model.avgMetrics[best]))


class _SearchResult:
    """Same attribute names as scikit-learn's search object, so the notebook reads it unchanged."""
    def __init__(self, best_params_, best_score_):
        self.best_params_, self.best_score_ = best_params_, best_score_


def cv_score(pipeline, X, y, groups):
    """Mean PR-AUC of 3-fold customer-based cross-validation (default settings)."""
    cv = CrossValidator(estimator=pipeline, estimatorParamMaps=ParamGridBuilder().build(),
                        evaluator=_pr_auc_evaluator(), foldCol="fold", parallelism=1)
    return np.float64(cv.fit(to_spark(X, y, groups)).avgMetrics[0])


# ===========================================================================
# Evaluation
# ===========================================================================
def positive_scores(pipeline, X):
    """Model score for the positive class (0-1). Not necessarily a calibrated probability."""
    out = (pipeline.transform(to_spark(X))
           .select("_row", vector_to_array("probability")[1].alias("score")).toPandas())
    return out.sort_values("_row")["score"].to_numpy()


def _curve_points(y_true, scores):
    """True/false positives at every distinct score threshold (highest score first)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], y_true[order]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[last]
    fps = (last + 1) - tps
    return tps, fps, s[last]


def precision_recall_points(y_true, scores):
    tps, fps, thresholds = _curve_points(y_true, scores)
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return precision, recall, thresholds


def roc_points(y_true, scores):
    tps, fps, thresholds = _curve_points(y_true, scores)
    return np.r_[0, fps / fps[-1]], np.r_[0, tps / tps[-1]], thresholds


def best_f1_threshold(y_true, scores):
    """Pick the score cut-off that gives the highest F1 (chosen on VALIDATION data only)."""
    precision, recall, thresholds = precision_recall_points(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1))
    return float(thresholds[best])


def classification_metrics(y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)
    sdf = _spark().createDataFrame(pd.DataFrame({
        "label": np.asarray(y_true, dtype=float), "score": np.asarray(scores, dtype=float),
        "prediction": y_pred.astype(float)}))
    binary = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="score", numBins=0)
    multi = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricLabel=1.0)
    return {
        "accuracy": multi.evaluate(sdf, {multi.metricName: "accuracy"}),
        "precision": multi.evaluate(sdf, {multi.metricName: "precisionByLabel"}),
        "recall": multi.evaluate(sdf, {multi.metricName: "recallByLabel"}),
        "f1": multi.evaluate(sdf, {multi.metricName: "fMeasureByLabel"}),
        "roc_auc": binary.evaluate(sdf, {binary.metricName: "areaUnderROC"}),
        "pr_auc": binary.evaluate(sdf, {binary.metricName: "areaUnderPR"}),
        "threshold": threshold,
    }


def confusion(y_true, scores, threshold):
    sdf = _spark().createDataFrame(pd.DataFrame({
        "actual": np.asarray(y_true, dtype=int), "pred": (scores >= threshold).astype(int)}))
    counts = {(r["actual"], r["pred"]): r["count"] for r in sdf.groupBy("actual", "pred").count().collect()}
    return np.array([[counts.get((a, p), 0) for p in (0, 1)] for a in (0, 1)])


def calibration(y_true, scores, n_bins=10):
    """Observed reorder rate vs average score in equal-sized score bins, and the Brier score."""
    sdf = _spark().createDataFrame(pd.DataFrame({
        "label": np.asarray(y_true, dtype=float), "score": np.asarray(scores, dtype=float)}))
    binned = QuantileDiscretizer(numBuckets=n_bins, inputCol="score", outputCol="bin").fit(sdf).transform(sdf)
    bins = binned.groupBy("bin").agg(F.avg("label").alias("frac_pos"),
                                     F.avg("score").alias("mean_score")).orderBy("bin").toPandas()
    brier = sdf.select(F.avg((F.col("score") - F.col("label")) ** 2)).first()[0]
    return bins["frac_pos"].to_numpy(), bins["mean_score"].to_numpy(), float(brier)


def fit_timed(pipeline, X, y):
    start = time.time()
    fitted = pipeline.fit(to_spark(X, y))
    return fitted, time.time() - start


def model_size_mb(pipeline):
    """Size of the fitted pipeline when saved - a simple, comparable complexity measure."""
    with tempfile.TemporaryDirectory() as tmp:
        pipeline.write().overwrite().save(tmp + "/model")
        return sum(f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file()) / 1024 ** 2


def describe_complexity(pipeline):
    model = pipeline.stages[-1]
    if isinstance(model, LogisticRegressionModel):
        return f"{model.coefficients.size} coefficients"
    if isinstance(model, RandomForestClassificationModel):
        return f"{model.getNumTrees} trees, {model.totalNumNodes:,} nodes"
    if isinstance(model, GBTClassificationModel):
        return f"{model.getNumTrees} boosting rounds, max depth {model.getMaxDepth()}"
    return type(model).__name__


def load_pipeline(path):
    return PipelineModel.load(str(path))


def evaluate_on(pipeline, X, y, threshold=None):
    """Metrics on one dataset. If no threshold is given, the best-F1 one is used."""
    scores = positive_scores(pipeline, X)
    if threshold is None:
        threshold = best_f1_threshold(y, scores)
    return classification_metrics(y, scores, threshold), scores


def error_breakdown(df, y_true, y_pred, column, bins=None):
    """Error rates by a feature (e.g. times bought) to see WHERE the model fails."""
    data = df[[column]].copy()
    if bins is not None:
        data[column] = pd.cut(data[column], bins=bins)
    data["actual"], data["predicted"] = y_true, y_pred
    data["false_negative"] = (data["actual"] == 1) & (data["predicted"] == 0)
    data["false_positive"] = (data["actual"] == 0) & (data["predicted"] == 1)
    out = data.groupby(column, observed=True).agg(
        rows=("actual", "size"),
        actual_positive_rate=("actual", "mean"),
        predicted_positive_rate=("predicted", "mean"),
        false_negatives=("false_negative", "sum"),
        false_positives=("false_positive", "sum"),
    ).reset_index()
    out[column] = out[column].astype(str)
    return out.round(3)
