"""Combine the Kaggle fraudTrain.csv + fraudTest.csv into data/transactions.csv.

Dataset: https://www.kaggle.com/datasets/kartik2112/fraud-detection
1. Download and unzip it so that data/fraudTrain.csv and data/fraudTest.csv exist
2. python scripts/prepare_kaggle_data.py
3. python -m fraud_detection.train          (now trains on the real data)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraud_detection.config import (  # noqa: E402
    DATA_DIR, RAW_COLUMNS, RAW_DATA_PATH, SAMPLE_DATA_PATH, TIMESTAMP,
)
from fraud_detection.data import make_sample  # noqa: E402

parts = [pd.read_csv(DATA_DIR / f, usecols=RAW_COLUMNS) for f in ("fraudTrain.csv", "fraudTest.csv")]
df = pd.concat(parts, ignore_index=True)
df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP])
df = df.sort_values(TIMESTAMP)
df.to_csv(RAW_DATA_PATH, index=False)
make_sample(df).to_csv(SAMPLE_DATA_PATH, index=False)
print(f"saved {len(df):,} rows to {RAW_DATA_PATH} (fraud rate {df['is_fraud'].mean():.3%})")
