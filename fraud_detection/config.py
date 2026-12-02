"""Central configuration: paths, column names and constants used everywhere.

Keeping these in one place means the notebook, training script, API,
Streamlit app and tests all agree on the same schema.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

RAW_DATA_PATH = DATA_DIR / "transactions.csv"          # full dataset (not committed)
SAMPLE_DATA_PATH = DATA_DIR / "sample_transactions.csv"  # small sample (committed)
MODEL_PATH = MODELS_DIR / "fraud_pipeline.joblib"
CONFIG_PATH = MODELS_DIR / "fraud_config.json"
TEST_SCORES_PATH = REPORTS_DIR / "test_scores.csv.gz"

RANDOM_STATE = 42

# ---------------------------------------------------------------- schema
# Raw columns follow the Kaggle "Credit Card Transactions Fraud Detection"
# dataset (kartik2112, fraudTrain.csv / fraudTest.csv), so the real data can
# be dropped in without code changes.
TARGET = "is_fraud"
TIMESTAMP = "trans_date_trans_time"
CARD_ID = "cc_num"

RAW_COLUMNS = [
    TIMESTAMP, CARD_ID, "merchant", "category", "amt", "gender", "city",
    "state", "lat", "long", "city_pop", "job", "dob", "trans_num",
    "merch_lat", "merch_long", TARGET,
]

# Columns the model needs for ONE transaction (what the API accepts)
MODEL_INPUT_COLUMNS = [
    TIMESTAMP, "category", "amt", "gender", "dob", "lat", "long",
    "city_pop", "merch_lat", "merch_long",
]

# Card-history ("velocity") features. Computed from the card's past
# transactions in batch; in real-time serving they would come from a
# feature store, so the API accepts them as optional inputs.
HISTORY_FEATURES = [
    "secs_since_last_txn",
    "txn_count_24h",
    "amt_sum_24h",
    "amt_ratio_to_card_mean",
]
HISTORY_DEFAULTS = {
    "secs_since_last_txn": 86_400.0,   # 1 day since last purchase
    "txn_count_24h": 1.0,
    "amt_sum_24h": 60.0,
    "amt_ratio_to_card_mean": 1.0,
}

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net",
    "grocery_pos", "health_fitness", "home", "kids_pets", "misc_net",
    "misc_pos", "personal_care", "shopping_net", "shopping_pos", "travel",
]

# Engineered features produced by FraudFeatureBuilder
NUMERIC_FEATURES = [
    "log_amt", "hour", "day_of_week", "is_night", "age", "distance_km",
    "log_city_pop", *HISTORY_FEATURES,
]
CATEGORICAL_FEATURES = ["category", "gender"]
