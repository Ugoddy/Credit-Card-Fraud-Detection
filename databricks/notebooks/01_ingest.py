# Databricks notebook source
# MAGIC %md
# MAGIC # 1 · Ingest: raw CSV → Bronze → Silver (Delta)
# MAGIC
# MAGIC **Data:** upload the Kaggle files `fraudTrain.csv` and `fraudTest.csv` ([kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)) to the volume `/Volumes/<catalog>/fraud_detection/raw/`.
# MAGIC If the volume is empty, a synthetic dataset with the same columns is generated so the pipeline still runs.
# MAGIC
# MAGIC | Layer | Table | Contents |
# MAGIC |---|---|---|
# MAGIC | Bronze | `transactions_bronze` | raw rows exactly as received, plus file name and load time |
# MAGIC | Silver | `transactions_silver` | typed, de-duplicated and validated |

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

from pyspark.sql import functions as F
from fraud_detection.config import RAW_COLUMNS, TIMESTAMP, CARD_ID, TARGET

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {DB}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {DB}.raw")

csv_files = [f.path for f in dbutils.fs.ls(RAW_VOLUME) if f.name.lower().endswith(".csv")]
if not csv_files:
    from fraud_detection.data import generate_transactions
    print("Volume is empty -> generating synthetic transactions")
    generate_transactions().to_csv(f"{RAW_VOLUME}/transactions_synthetic.csv", index=False)
    csv_files = [f"{RAW_VOLUME}/transactions_synthetic.csv"]
print(csv_files)

# COMMAND ----------

# MAGIC %md ### Bronze: raw data, kept as received

# COMMAND ----------

bronze = (spark.read.option("header", True).option("inferSchema", False).csv(csv_files)
          .select(*RAW_COLUMNS)
          .withColumn("_source_file", F.col("_metadata.file_name"))
          .withColumn("_ingested_at", F.current_timestamp()))
bronze.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{DB}.transactions_bronze")
print(f"bronze rows: {spark.table(f'{DB}.transactions_bronze').count():,}")

# COMMAND ----------

# MAGIC %md ### Silver: types, de-duplication and data-quality rules

# COMMAND ----------

b = spark.table(f"{DB}.transactions_bronze")
silver = (b.select(
            F.to_timestamp(TIMESTAMP).alias(TIMESTAMP),
            F.col(CARD_ID).cast("long").alias(CARD_ID),
            "merchant", "category",
            F.col("amt").cast("double").alias("amt"),
            "gender", "city", "state",
            F.col("lat").cast("double").alias("lat"), F.col("long").cast("double").alias("long"),
            F.col("city_pop").cast("long").alias("city_pop"),
            "job", F.to_date("dob").alias("dob"), "trans_num",
            F.col("merch_lat").cast("double").alias("merch_lat"),
            F.col("merch_long").cast("double").alias("merch_long"),
            F.col(TARGET).cast("int").alias(TARGET))
          .dropDuplicates(["trans_num"]))

rules = {
    "amount_positive": F.col("amt") > 0,
    "timestamp_present": F.col(TIMESTAMP).isNotNull(),
    "valid_coordinates": F.col("lat").between(-90, 90) & F.col("merch_lat").between(-90, 90),
    "label_binary": F.col(TARGET).isin(0, 1),
}
passed = F.lit(True)
for name, rule in rules.items():
    failed = silver.filter(~rule).count()
    print(f"{name:<20} failed rows: {failed:,}")
    passed = passed & rule

silver.filter(passed).write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{DB}.transactions_silver")
display(spark.sql(f"""
  SELECT COUNT(*) AS transactions, COUNT(DISTINCT {CARD_ID}) AS cards,
         ROUND(AVG({TARGET}) * 100, 3) AS fraud_rate_pct,
         MIN({TIMESTAMP}) AS first_txn, MAX({TIMESTAMP}) AS last_txn
  FROM {DB}.transactions_silver"""))
