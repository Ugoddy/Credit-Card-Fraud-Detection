"""Checks that the PySpark (Databricks) features match the pandas version.

Skipped automatically if pyspark / Java are not installed (e.g. in CI).
"""
import numpy as np
import pytest

pyspark = pytest.importorskip("pyspark")


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession
    try:
        s = (SparkSession.builder.master("local[2]").appName("tests")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false").getOrCreate())
    except Exception as exc:  # no Java available
        pytest.skip(f"Spark unavailable: {exc}")
    yield s
    s.stop()


def test_spark_matches_pandas(spark):
    from fraud_detection.config import HISTORY_FEATURES
    from fraud_detection.data import generate_transactions
    from fraud_detection.features import add_card_history_features
    from fraud_detection.spark_features import add_card_history_features_spark

    raw = generate_transactions(n_customers=40, days=45, seed=7)
    expected = add_card_history_features(raw).sort_values("trans_num").reset_index(drop=True)
    got = (add_card_history_features_spark(spark.createDataFrame(raw))
           .toPandas().sort_values("trans_num").reset_index(drop=True))
    for col in HISTORY_FEATURES:
        np.testing.assert_allclose(got[col].astype(float), expected[col].astype(float),
                                   rtol=1e-6, atol=1e-6, err_msg=col)
