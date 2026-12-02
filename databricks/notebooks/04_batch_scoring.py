# Databricks notebook source
# MAGIC %md
# MAGIC # 4 · Batch scoring with the `@champion` model
# MAGIC
# MAGIC Loads the registered model as a **Spark UDF**, scores every transaction in parallel, and writes `fraud_predictions`.
# MAGIC This is the table behind the Databricks SQL dashboard (`databricks/dashboard_queries.sql`).
# MAGIC Schedule it daily with the job in `databricks.yml`.

# COMMAND ----------

# MAGIC %pip install -q mlflow==3.18.0
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

from fraud_detection.config import TIMESTAMP
from fraud_detection.train import FEATURE_INPUTS

mlflow.set_registry_uri("databricks-uc")
champion = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
threshold = float(champion.tags["threshold"])
model_uri = f"models:/{MODEL_NAME}@champion"
print(f"Scoring with {MODEL_NAME} v{champion.version}, threshold={threshold}")

fraud_proba = mlflow.pyfunc.spark_udf(spark, model_uri, result_type="array<double>", env_manager="local")

# COMMAND ----------

to_score = (spark.table(f"{DB}.transactions_features")
            .withColumn("_ts_str", F.date_format(TIMESTAMP, "yyyy-MM-dd HH:mm:ss"))
            .withColumn("_dob_str", F.date_format("dob", "yyyy-MM-dd")))
model_inputs = [F.col("_ts_str").alias(TIMESTAMP), F.col("_dob_str").alias("dob"),
                F.col("city_pop").cast("double").alias("city_pop")] + \
               [F.col(c) for c in FEATURE_INPUTS if c not in (TIMESTAMP, "dob", "city_pop")]

scored = (to_score
          .withColumn("fraud_score", fraud_proba(F.struct(*model_inputs))[1])
          .withColumn("is_fraud_pred", (F.col("fraud_score") >= threshold).cast("int"))
          .withColumn("risk_level", F.when(F.col("fraud_score") >= threshold, "HIGH")
                                     .when(F.col("fraud_score") >= threshold / 2, "MEDIUM")
                                     .otherwise("LOW"))
          .withColumn("model_version", F.lit(int(champion.version)))
          .withColumn("scored_at", F.current_timestamp())
          .drop("_ts_str", "_dob_str"))

scored.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{DB}.fraud_predictions")

# COMMAND ----------

display(spark.sql(f"""
  SELECT risk_level, COUNT(*) AS txns, SUM(is_fraud) AS actual_fraud,
         ROUND(SUM(amt), 2) AS amount, ROUND(AVG(fraud_score), 4) AS avg_score
  FROM {DB}.fraud_predictions GROUP BY risk_level ORDER BY avg_score DESC"""))
