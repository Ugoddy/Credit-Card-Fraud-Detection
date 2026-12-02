"""Loading, generating and splitting transaction data.

Two data sources are supported:

1. **Kaggle (recommended for your portfolio)** - "Credit Card Transactions
   Fraud Detection Dataset" by kartik2112 (fraudTrain.csv + fraudTest.csv,
   ~1.85M transactions). Put the CSVs in ``data/`` and run
   ``python scripts/prepare_kaggle_data.py``.
2. **Synthetic (works offline, used by CI)** - ``generate_transactions()``
   below simulates cardholders with the same columns and realistic fraud
   behaviour: bursts of high-value, late-night, mostly online purchases on
   a compromised card.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CARD_ID, RAW_COLUMNS, RANDOM_STATE, TARGET, TIMESTAMP

# (city, state, lat, long, population)
_CITIES = [
    ("New York", "NY", 40.71, -74.01, 8_336_000), ("Los Angeles", "CA", 34.05, -118.24, 3_980_000),
    ("Chicago", "IL", 41.88, -87.63, 2_694_000), ("Houston", "TX", 29.76, -95.37, 2_320_000),
    ("Phoenix", "AZ", 33.45, -112.07, 1_680_000), ("Philadelphia", "PA", 39.95, -75.17, 1_584_000),
    ("San Antonio", "TX", 29.42, -98.49, 1_547_000), ("Dallas", "TX", 32.78, -96.80, 1_343_000),
    ("Austin", "TX", 30.27, -97.74, 964_000), ("Columbus", "OH", 39.96, -83.00, 898_000),
    ("Denver", "CO", 39.74, -104.99, 727_000), ("Seattle", "WA", 47.61, -122.33, 753_000),
    ("Nashville", "TN", 36.16, -86.78, 670_000), ("Portland", "OR", 45.52, -122.68, 653_000),
    ("Las Vegas", "NV", 36.17, -115.14, 651_000), ("Detroit", "MI", 42.33, -83.05, 670_000),
    ("Memphis", "TN", 35.15, -90.05, 651_000), ("Atlanta", "GA", 33.75, -84.39, 498_000),
    ("Miami", "FL", 25.76, -80.19, 467_000), ("Omaha", "NE", 41.26, -95.93, 478_000),
    ("Tulsa", "OK", 36.15, -95.99, 401_000), ("Boise", "ID", 43.62, -116.20, 228_000),
    ("Des Moines", "IA", 41.59, -93.62, 214_000), ("Spokane", "WA", 47.66, -117.43, 222_000),
    ("Billings", "MT", 45.78, -108.50, 109_000), ("Burlington", "VT", 44.48, -73.21, 42_000),
    ("Casper", "WY", 42.87, -106.31, 58_000), ("Bangor", "ME", 44.80, -68.77, 32_000),
    ("Moab", "UT", 38.57, -109.55, 5_300), ("Elko", "NV", 40.83, -115.76, 20_000),
    ("Rapid City", "SD", 44.08, -103.23, 77_000), ("Fargo", "ND", 46.88, -96.79, 125_000),
    ("Ithaca", "NY", 42.44, -76.50, 31_000), ("Key West", "FL", 24.56, -81.78, 26_000),
    ("Flagstaff", "AZ", 35.20, -111.65, 76_000), ("Bend", "OR", 44.06, -121.31, 99_000),
]

_JOBS = [
    "Teacher", "Nurse", "Software engineer", "Accountant", "Electrician", "Chef",
    "Retail manager", "Civil engineer", "Pharmacist", "Lawyer", "Designer",
    "Sales executive", "Police officer", "Data analyst", "Mechanic", "Retired",
]

# category: (share of normal spend, lognormal mu, lognormal sigma)
_LEGIT_PROFILE = {
    "gas_transport": (0.11, 4.0, 0.45), "grocery_pos": (0.10, 4.5, 0.55),
    "home": (0.10, 3.8, 0.9), "shopping_pos": (0.09, 3.6, 1.0),
    "kids_pets": (0.09, 3.7, 0.9), "shopping_net": (0.08, 3.5, 1.05),
    "entertainment": (0.07, 3.6, 0.9), "food_dining": (0.07, 3.5, 0.8),
    "personal_care": (0.07, 3.2, 0.9), "health_fitness": (0.07, 3.6, 0.8),
    "misc_pos": (0.06, 3.3, 1.0), "misc_net": (0.05, 3.2, 1.0),
    "grocery_net": (0.04, 3.9, 0.5), "travel": (0.03, 4.3, 1.6),
}

# Fraud mix, modelled on what is seen in the Kaggle data: online shopping
# and grocery-POS fraud dominate, plus small "card testing" gas charges.
_FRAUD_PROFILE = {
    "shopping_net": (0.24, "uniform", 200, 1300), "grocery_pos": (0.21, "normal", 310, 45),
    "misc_net": (0.13, "uniform", 120, 1000), "shopping_pos": (0.11, "uniform", 120, 1100),
    "gas_transport": (0.08, "uniform", 5, 22), "misc_pos": (0.05, "uniform", 15, 400),
    "home": (0.04, "uniform", 50, 350), "kids_pets": (0.03, "uniform", 20, 300),
    "personal_care": (0.03, "uniform", 20, 300), "entertainment": (0.03, "uniform", 50, 600),
    "food_dining": (0.02, "uniform", 20, 150), "grocery_net": (0.01, "uniform", 20, 150),
    "travel": (0.01, "uniform", 50, 1100), "health_fitness": (0.01, "uniform", 20, 100),
}

# Probability of a legit purchase in each hour (people shop in the day)
_LEGIT_HOURS = np.array(
    [0.4, 0.25, 0.2, 0.2, 0.2, 0.3, 0.6, 1.0, 1.3, 1.5, 1.7, 1.9,
     2.1, 2.1, 2.0, 2.0, 2.1, 2.3, 2.4, 2.3, 2.0, 1.6, 1.1, 0.7]
)
# Fraud peaks late at night
_FRAUD_HOURS = np.array(
    [2.6, 2.4, 2.2, 2.0, 0.6, 0.4, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.2, 1.6, 2.8, 3.0]
)


def _pick(rng, options: dict, n: int):
    keys = list(options)
    w = np.array([options[k][0] for k in keys], dtype=float)
    return rng.choice(keys, size=n, p=w / w.sum())


def generate_transactions(
    n_customers: int = 800,
    start: str = "2019-07-01",
    days: int = 365,
    compromised_share: float = 0.35,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Simulate a year of card transactions with realistic fraud bursts.

    Defaults give roughly 350k transactions with a ~0.6% fraud rate,
    similar to the Kaggle dataset (0.58%).
    """
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)
    hour_p_legit = _LEGIT_HOURS / _LEGIT_HOURS.sum()
    hour_p_fraud = _FRAUD_HOURS / _FRAUD_HOURS.sum()

    # ---- customers
    city_idx = rng.integers(0, len(_CITIES), n_customers)
    ages = np.clip(rng.normal(46, 17, n_customers), 18, 92)
    customers = pd.DataFrame({
        CARD_ID: rng.integers(10**15, 10**16 - 1, n_customers, dtype=np.int64),
        "gender": rng.choice(["F", "M"], n_customers, p=[0.55, 0.45]),
        "city": [_CITIES[i][0] for i in city_idx],
        "state": [_CITIES[i][1] for i in city_idx],
        "lat": [_CITIES[i][2] + rng.normal(0, 0.15) for i in city_idx],
        "long": [_CITIES[i][3] + rng.normal(0, 0.15) for i in city_idx],
        "city_pop": [_CITIES[i][4] for i in city_idx],
        "job": rng.choice(_JOBS, n_customers),
        "dob": [(start_ts - pd.Timedelta(days=int(a * 365.25))).date().isoformat() for a in ages],
        "daily_rate": rng.gamma(2.2, 0.55, n_customers) + 0.1,
        "spend_scale": rng.lognormal(0, 0.35, n_customers),
        "age": ages,
    })

    rows = []
    # ---- legitimate transactions
    for c in customers.itertuples(index=False):
        n = rng.poisson(c.daily_rate * days)
        if n == 0:
            continue
        day = rng.integers(0, days, n)
        hour = rng.choice(24, n, p=hour_p_legit)
        ts = start_ts + pd.to_timedelta(day, "D") + pd.to_timedelta(hour, "h") \
            + pd.to_timedelta(rng.integers(0, 3600, n), "s")
        cats = _pick(rng, _LEGIT_PROFILE, n)
        mu = np.array([_LEGIT_PROFILE[k][1] for k in cats])
        sd = np.array([_LEGIT_PROFILE[k][2] for k in cats])
        amt = np.round(rng.lognormal(mu, sd) * c.spend_scale, 2)
        far = rng.random(n) < 0.04  # occasional purchases while travelling
        dlat = np.where(far, rng.normal(0, 6, n), rng.uniform(-1, 1, n))
        dlon = np.where(far, rng.normal(0, 8, n), rng.uniform(-1, 1, n))
        rows.append(pd.DataFrame({
            TIMESTAMP: ts, CARD_ID: c.cc_num, "category": cats, "amt": np.maximum(amt, 1.0),
            "merch_lat": c.lat + dlat, "merch_long": c.long + dlon, TARGET: 0,
        }))

    # ---- fraud: a share of cards gets compromised once, producing a burst
    n_comp = int(n_customers * compromised_share)
    age_w = np.where(customers["age"] > 60, 1.6, 1.0)  # older cardholders targeted more
    comp_idx = rng.choice(n_customers, n_comp, replace=False, p=age_w / age_w.sum())
    for i in comp_idx:
        c = customers.iloc[i]
        n = int(rng.integers(3, 16))
        t0 = start_ts + pd.Timedelta(days=float(rng.uniform(0, days - 4)))
        span_h = rng.uniform(4, 96)  # burst lasts a few hours to a few days
        offsets = np.sort(rng.uniform(0, span_h, n))
        ts = t0 + pd.to_timedelta(offsets, "h")
        # re-draw hour-of-day to follow the fraud hour profile
        hours = rng.choice(24, n, p=hour_p_fraud)
        ts = pd.to_datetime([t.normalize() + pd.Timedelta(hours=int(h), seconds=int(rng.integers(0, 3600)))
                             for t, h in zip(ts, hours)])
        cats = _pick(rng, _FRAUD_PROFILE, n)
        amt = []
        for k in cats:
            _, kind, a, b = _FRAUD_PROFILE[k]
            amt.append(rng.uniform(a, b) if kind == "uniform" else rng.normal(a, b))
        far = rng.random(n) < 0.3  # some fraud happens far from home
        dlat = np.where(far, rng.normal(0, 7, n), rng.uniform(-1, 1, n))
        dlon = np.where(far, rng.normal(0, 9, n), rng.uniform(-1, 1, n))
        rows.append(pd.DataFrame({
            TIMESTAMP: ts, CARD_ID: c.cc_num, "category": cats,
            "amt": np.round(np.maximum(amt, 1.0), 2),
            "merch_lat": c.lat + dlat, "merch_long": c.long + dlon, TARGET: 1,
        }))

    tx = pd.concat(rows, ignore_index=True)
    tx = tx.merge(customers.drop(columns=["daily_rate", "spend_scale", "age"]), on=CARD_ID, how="left")
    tx["merchant"] = "fraud_" + pd.Series(rng.choice(_MERCHANT_WORDS, len(tx))).values \
        + " " + pd.Series(rng.choice(_MERCHANT_SUFFIX, len(tx))).values
    tx["trans_num"] = [rng.bytes(16).hex() for _ in range(len(tx))]
    tx["merch_lat"] = tx["merch_lat"].round(6)
    tx["merch_long"] = tx["merch_long"].round(6)
    tx["lat"] = tx["lat"].round(4)
    tx["long"] = tx["long"].round(4)
    tx = tx.sort_values(TIMESTAMP).reset_index(drop=True)
    tx[TIMESTAMP] = tx[TIMESTAMP].dt.strftime("%Y-%m-%d %H:%M:%S")
    return tx[RAW_COLUMNS]


# Kaggle merchant names all start with "fraud_" (a quirk of the simulator
# that generated it) - we mimic that.
_MERCHANT_WORDS = ["Kirlin", "Sporer", "Lind", "Haley", "Keeling", "Stokes", "Rippin",
                   "Kuhn", "Heller", "Bins", "Gerlach", "Schumm", "Romaguera", "Kozey"]
_MERCHANT_SUFFIX = ["and Sons", "Group", "LLC", "Inc", "Ltd", "PLC", "-Wuckert", "-Becker"]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Read a transactions CSV (synthetic or Kaggle) and keep the model columns."""
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df = df[RAW_COLUMNS].copy()
    df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP])
    return df.sort_values(TIMESTAMP).reset_index(drop=True)


def make_sample(df: pd.DataFrame, n_rows: int = 5000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Small demo file holding the COMPLETE history of a few cards.

    Velocity features need each card's previous purchases, so we sample
    whole cards (half of them with at least one fraud) rather than rows.
    """
    rng = np.random.default_rng(seed)
    fraud_cards = df.loc[df[TARGET] == 1, CARD_ID].unique()
    other_cards = np.setdiff1d(df[CARD_ID].unique(), fraud_cards)
    order = np.concatenate([np.column_stack([rng.permutation(fraud_cards)[:len(other_cards)],
                                             rng.permutation(other_cards)[:len(fraud_cards)]]).ravel()])
    sizes = df[CARD_ID].value_counts()
    picked, total = [], 0
    for card in order:
        if total + sizes[card] > n_rows and picked:
            continue
        picked.append(card)
        total += sizes[card]
        if total >= n_rows * 0.9:
            break
    return df[df[CARD_ID].isin(picked)].sort_values(TIMESTAMP).reset_index(drop=True)


def time_based_split(df: pd.DataFrame, valid_frac: float = 0.15, test_frac: float = 0.2):
    """Split by time (train -> validation -> test).

    Fraud models are always used on *future* transactions, so a random split
    would leak information and overstate performance.
    """
    ts = pd.to_datetime(df[TIMESTAMP])
    t_valid = ts.quantile(1 - valid_frac - test_frac)
    t_test = ts.quantile(1 - test_frac)
    train = df[ts < t_valid]
    valid = df[(ts >= t_valid) & (ts < t_test)]
    test = df[ts >= t_test]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
