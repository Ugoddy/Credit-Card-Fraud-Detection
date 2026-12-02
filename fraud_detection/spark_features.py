"""PySpark version of the card-history (velocity) features, for Databricks.

Produces the same columns as ``features.add_card_history_features`` (pandas),
using window functions, so it scales to millions of transactions.
Only imported on Spark, so pyspark is not a dependency of the API/app.
"""
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .config import CARD_ID, TIMESTAMP
from .features import MAX_GAP_SECS


def add_card_history_features_spark(df: DataFrame) -> DataFrame:
    ts = F.unix_timestamp(F.col(TIMESTAMP).cast("timestamp"))
    df = df.withColumn("_ts", ts)

    by_card = Window.partitionBy(CARD_ID).orderBy("_ts")
    # all EARLIER transactions of the card within the previous 24 hours
    last_24h = Window.partitionBy(CARD_ID).orderBy("_ts").rangeBetween(-86_400, -1)
    # all earlier transactions of the card (for its usual spend)
    history = (Window.partitionBy(CARD_ID).orderBy("_ts", "trans_num")
               .rowsBetween(Window.unboundedPreceding, -1))

    gap = F.col("_ts") - F.lag("_ts").over(by_card)
    card_mean = F.avg("amt").over(history)

    return (
        df.withColumn("secs_since_last_txn",
                      F.least(F.coalesce(gap.cast("double"), F.lit(float(MAX_GAP_SECS))),
                              F.lit(float(MAX_GAP_SECS))))
          .withColumn("txn_count_24h", F.count("amt").over(last_24h).cast("double"))
          .withColumn("amt_sum_24h", F.coalesce(F.sum("amt").over(last_24h), F.lit(0.0)))
          .withColumn("amt_ratio_to_card_mean",
                      F.least(F.coalesce(F.col("amt") / card_mean, F.lit(1.0)), F.lit(100.0)))
          .drop("_ts")
    )
