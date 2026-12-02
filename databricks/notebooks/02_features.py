# Databricks notebook source
# MAGIC %md
# MAGIC # 2 · Feature engineering at scale: Silver → Gold
# MAGIC
# MAGIC Card-velocity features are computed with **Spark window functions** across all cards in parallel. They match the pandas version used locally; `tests/test_spark_features.py` checks this.
# MAGIC
# MAGIC | Feature | Window |
# MAGIC |---|---|
# MAGIC | `secs_since_last_txn` | `lag(ts)` over each card's history |
# MAGIC | `txn_count_24h`, `amt_sum_24h` | `rangeBetween(-86400, -1)`: previous 24h, excluding the current row |
# MAGIC | `amt_ratio_to_card_mean` | average of the card's earlier amounts |

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

from fraud_detection.spark_features import add_card_history_features_spark

silver = spark.table(f"{DB}.transactions_silver")
gold = add_card_history_features_spark(silver)
gold.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{DB}.transactions_features")
spark.sql(f"OPTIMIZE {DB}.transactions_features ZORDER BY (cc_num)")

# COMMAND ----------

# MAGIC %md ### Do the velocity features separate fraud from legit?

# COMMAND ----------

display(spark.sql(f"""
  SELECT CASE WHEN is_fraud = 1 THEN 'fraud' ELSE 'legit' END AS class,
         COUNT(*)                                          AS txns,
         ROUND(PERCENTILE(amt, 0.5), 2)                    AS median_amt,
         ROUND(PERCENTILE(amt_sum_24h, 0.5), 2)            AS median_spend_24h,
         ROUND(AVG(txn_count_24h), 2)                      AS avg_txns_24h,
         ROUND(PERCENTILE(amt_ratio_to_card_mean, 0.5), 2) AS median_amt_vs_usual
  FROM {DB}.transactions_features GROUP BY 1"""))
