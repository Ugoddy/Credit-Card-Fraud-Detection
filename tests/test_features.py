import numpy as np
import pandas as pd

from fraud_detection.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from fraud_detection.data import generate_transactions, time_based_split
from fraud_detection.features import FraudFeatureBuilder, add_card_history_features, haversine_km


def test_haversine_known_distance():
    # New York -> Los Angeles is ~3,936 km
    assert abs(haversine_km(40.7128, -74.0060, 34.0522, -118.2437) - 3936) < 15


def test_generator_schema_and_fraud_rate():
    df = generate_transactions(n_customers=60, days=60, seed=1)
    assert {"trans_date_trans_time", "cc_num", "category", "amt", TARGET}.issubset(df.columns)
    assert 0 < df[TARGET].mean() < 0.05
    assert (df["amt"] > 0).all()


def test_history_features_use_only_past_transactions():
    df = pd.DataFrame({
        "cc_num": [1, 1, 1, 2],
        "trans_date_trans_time": ["2020-01-01 10:00", "2020-01-01 12:00", "2020-01-03 12:00", "2020-01-01 11:00"],
        "amt": [10.0, 30.0, 100.0, 5.0],
    })
    out = add_card_history_features(df)
    # first purchase of each card has no history
    assert out.loc[0, "txn_count_24h"] == 0 and out.loc[3, "txn_count_24h"] == 0
    # second purchase: one txn ($10) two hours earlier
    assert out.loc[1, "txn_count_24h"] == 1
    assert out.loc[1, "amt_sum_24h"] == 10
    assert out.loc[1, "secs_since_last_txn"] == 7200
    assert out.loc[1, "amt_ratio_to_card_mean"] == 3.0
    # third purchase is >24h later -> empty window; mean of past = 20 -> ratio 5
    assert out.loc[2, "txn_count_24h"] == 0
    assert out.loc[2, "amt_ratio_to_card_mean"] == 5.0
    # original row order preserved
    assert list(out["amt"]) == [10.0, 30.0, 100.0, 5.0]


def test_feature_builder_output(normal_txn):
    X = pd.DataFrame([normal_txn])
    out = FraudFeatureBuilder().transform(X)
    assert list(out.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert out.loc[0, "hour"] == 14
    assert out.loc[0, "is_night"] == 0
    assert 34 < out.loc[0, "age"] < 35
    assert not out[NUMERIC_FEATURES].isna().any().any()
    assert np.isclose(out.loc[0, "log_amt"], np.log1p(45.5))


def test_time_split_has_no_overlap():
    df = generate_transactions(n_customers=40, days=60, seed=2)
    tr, va, te = time_based_split(df)
    assert tr["trans_date_trans_time"].max() <= va["trans_date_trans_time"].min()
    assert va["trans_date_trans_time"].max() <= te["trans_date_trans_time"].min()
    assert len(tr) + len(va) + len(te) == len(df)
