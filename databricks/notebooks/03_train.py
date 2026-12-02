# Databricks notebook source
# MAGIC %md
# MAGIC # 3 · Train, track with MLflow and register to Unity Catalog
# MAGIC
# MAGIC - The same scikit-learn pipeline as the local project (`fraud_detection.train`)
# MAGIC - Each candidate model is logged as an **MLflow run**: parameters, validation metrics and the threshold
# MAGIC - The best model is registered as **`<catalog>.fraud_detection.fraud_model`** and given the alias **`@champion`**
# MAGIC - The `fraud_detection` package ships with the model (`code_paths`), so it loads anywhere

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

import json
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

from fraud_detection.config import TARGET, TIMESTAMP
from fraud_detection.data import time_based_split
from fraud_detection.train import FEATURE_INPUTS, best_f1_threshold, candidate_models, evaluate, make_pipeline

mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/credit-card-fraud-detection")

# timestamps / dates as strings: a simple, portable model signature
pdf = (spark.table(f"{DB}.transactions_features")
       .withColumn(TIMESTAMP, F.date_format(TIMESTAMP, "yyyy-MM-dd HH:mm:ss"))
       .withColumn("dob", F.date_format("dob", "yyyy-MM-dd"))
       .withColumn("city_pop", F.col("city_pop").cast("double"))
       .select(*FEATURE_INPUTS, TARGET).toPandas()
       .sort_values(TIMESTAMP).reset_index(drop=True))
train, valid, test = time_based_split(pdf)
print(f"train={len(train):,}  valid={len(valid):,}  test={len(test):,}  fraud rate={pdf[TARGET].mean():.3%}")

# COMMAND ----------

# MAGIC %md ### Compare candidate models: one MLflow run each

# COMMAND ----------

results, fitted = [], {}
with mlflow.start_run(run_name="model_selection") as parent:
    for name, model in candidate_models().items():
        with mlflow.start_run(run_name=name, nested=True):
            pipe = make_pipeline(model).fit(train[FEATURE_INPUTS], train[TARGET])
            scores = pipe.predict_proba(valid[FEATURE_INPUTS])[:, 1]
            thr, _ = best_f1_threshold(valid[TARGET], scores)
            m = evaluate(valid[TARGET], scores, thr, valid["amt"])
            mlflow.log_params({"model": name, "threshold": round(thr, 4)})
            mlflow.log_metrics({f"valid_{k}": v for k, v in m.items()})
            results.append({"model": name, "threshold": thr, **m})
            fitted[name] = (pipe, thr)

comparison = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
display(comparison)

# COMMAND ----------

# MAGIC %md ### Evaluate the winner on the hold-out test period, then log and register it

# COMMAND ----------

best_name = comparison.iloc[0]["model"]
pipe, threshold = fitted[best_name]
test_scores = pipe.predict_proba(test[FEATURE_INPUTS])[:, 1]
test_metrics = evaluate(test[TARGET], test_scores, threshold, test["amt"])
print(best_name, json.dumps(test_metrics, indent=2))

X_example = test[FEATURE_INPUTS].head(5)
signature = infer_signature(X_example, pipe.predict_proba(X_example))

with mlflow.start_run(run_name=f"champion_{best_name}") as run:
    mlflow.log_params({"model": best_name, "threshold": round(threshold, 4), "n_train": len(train)})
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    mlflow.log_dict({"threshold": threshold, "risk_bands": {"medium": threshold / 2, "high": threshold},
                     "test_metrics": test_metrics}, "fraud_config.json")
    info = mlflow.sklearn.log_model(
        pipe, name="model",
        signature=signature, input_example=X_example,
        pyfunc_predict_fn="predict_proba",                     # pyfunc / Spark UDF returns probabilities
        code_paths=[str(REPO_ROOT / "fraud_detection")],       # ship our feature code with the model
        # MLflow saves sklearn models with skops, which only loads types you trust.
        # These are our own feature class and sklearn's boosting trees.
        skops_trusted_types=["fraud_detection.features.FraudFeatureBuilder",
                             "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
        registered_model_name=MODEL_NAME,
    )

client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "champion", info.registered_model_version)
client.set_model_version_tag(MODEL_NAME, info.registered_model_version, "threshold", str(round(threshold, 4)))
print(f"Registered {MODEL_NAME} v{info.registered_model_version} as @champion (threshold={threshold:.4f})")
