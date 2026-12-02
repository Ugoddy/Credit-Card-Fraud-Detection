"""Feature engineering.

Two layers:

* ``add_card_history_features`` - "velocity" features that need the card's
  previous transactions (time since last purchase, spend in last 24h ...).
  Run in batch on the full history (pandas here, PySpark on Databricks).
* ``FraudFeatureBuilder`` - a scikit-learn transformer that turns ONE raw
  transaction into model features (hour, age, distance to merchant ...).
  It lives inside the saved Pipeline, so training and serving can never
  drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CARD_ID, CATEGORICAL_FEATURES, CATEGORIES, HISTORY_DEFAULTS,
    HISTORY_FEATURES, NUMERIC_FEATURES, TIMESTAMP,
)

MAX_GAP_SECS = 30 * 86_400  # cap "time since last txn" at 30 days


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two (lat, long) points."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def add_card_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-card velocity features using ONLY earlier transactions.

    * secs_since_last_txn     - seconds since the card's previous purchase
    * txn_count_24h           - number of purchases in the previous 24 hours
    * amt_sum_24h             - total spent in the previous 24 hours
    * amt_ratio_to_card_mean  - this amount / card's average past amount
    """
    out = df.copy()
    out[TIMESTAMP] = pd.to_datetime(out[TIMESTAMP])
    out["_row"] = np.arange(len(out))
    out = out.sort_values([CARD_ID, TIMESTAMP, "_row"], kind="mergesort")
    g = out.groupby(CARD_ID, sort=False)

    gap = (out[TIMESTAMP] - g[TIMESTAMP].shift(1)).dt.total_seconds()
    out["secs_since_last_txn"] = gap.fillna(MAX_GAP_SECS).clip(upper=MAX_GAP_SECS)

    rolled = (out.set_index(TIMESTAMP)
                 .groupby(CARD_ID, sort=False)["amt"]
                 .rolling("24h", closed="left"))
    out["txn_count_24h"] = rolled.count().fillna(0).to_numpy()
    out["amt_sum_24h"] = rolled.sum().fillna(0).to_numpy()

    past_sum = g["amt"].cumsum() - out["amt"]
    past_n = g.cumcount()
    card_mean = (past_sum / past_n.replace(0, np.nan))
    out["amt_ratio_to_card_mean"] = (out["amt"] / card_mean).fillna(1.0).clip(upper=100)

    return out.sort_values("_row").drop(columns="_row").reset_index(drop=True)


class FraudFeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw transaction columns -> engineered model features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        ts = pd.to_datetime(X[TIMESTAMP])
        dob = pd.to_datetime(X["dob"])
        out = pd.DataFrame(index=X.index)
        amt = X["amt"].astype(float)

        out["log_amt"] = np.log1p(amt)
        out["hour"] = ts.dt.hour
        out["day_of_week"] = ts.dt.dayofweek
        out["is_night"] = ((ts.dt.hour >= 22) | (ts.dt.hour < 4)).astype(int)
        out["age"] = (ts - dob).dt.days / 365.25
        out["distance_km"] = haversine_km(X["lat"].astype(float), X["long"].astype(float),
                                          X["merch_lat"].astype(float), X["merch_long"].astype(float))
        out["log_city_pop"] = np.log1p(X["city_pop"].astype(float))

        for col in HISTORY_FEATURES:
            if col in X.columns:
                out[col] = pd.to_numeric(X[col], errors="coerce").fillna(HISTORY_DEFAULTS[col])
            else:
                out[col] = HISTORY_DEFAULTS[col]
        out["secs_since_last_txn"] = np.log1p(out["secs_since_last_txn"].clip(0, MAX_GAP_SECS))

        out["category"] = X["category"].astype(str)
        out["gender"] = X["gender"].astype(str)
        return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric features and one-hot encode categoricals."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(categories=[CATEGORIES, ["F", "M"]], handle_unknown="ignore",
                              sparse_output=False), CATEGORICAL_FEATURES),
    ])
