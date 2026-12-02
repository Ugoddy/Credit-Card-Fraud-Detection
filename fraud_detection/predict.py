"""Scoring service shared by the FastAPI app, the Streamlit app and batch jobs."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import CONFIG_PATH, HISTORY_FEATURES, MODEL_INPUT_COLUMNS, MODEL_PATH


class FraudModel:
    def __init__(self, model_path: Path = MODEL_PATH, config_path: Path = CONFIG_PATH):
        self.pipeline = joblib.load(model_path)
        self.config = json.loads(Path(config_path).read_text())
        self.threshold = float(self.config["threshold"])
        self.medium = float(self.config["risk_bands"]["medium"])

    def risk_level(self, score: float) -> str:
        if score >= self.threshold:
            return "HIGH"
        if score >= self.medium:
            return "MEDIUM"
        return "LOW"

    def score(self, df: pd.DataFrame) -> np.ndarray:
        missing = set(MODEL_INPUT_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"missing required columns: {sorted(missing)}")
        cols = MODEL_INPUT_COLUMNS + [c for c in HISTORY_FEATURES if c in df.columns]
        return self.pipeline.predict_proba(df[cols])[:, 1]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return fraud_score, is_fraud_pred and risk_level for each row."""
        scores = self.score(df)
        return pd.DataFrame({
            "fraud_score": np.round(scores, 4),
            "is_fraud_pred": (scores >= self.threshold).astype(int),
            "risk_level": [self.risk_level(s) for s in scores],
        }, index=df.index)


@lru_cache(maxsize=1)
def get_model() -> FraudModel:
    """Load the model once per process."""
    return FraudModel()
