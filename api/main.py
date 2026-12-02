"""FastAPI service that scores card transactions for fraud.

Run locally:   uvicorn api.main:app --reload --port 8000
Docs:          http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraud_detection import __version__  # noqa: E402
from fraud_detection.config import CATEGORIES, HISTORY_DEFAULTS  # noqa: E402
from fraud_detection.predict import get_model  # noqa: E402

Category = Literal[tuple(CATEGORIES)]  # type: ignore[valid-type]


class Transaction(BaseModel):
    trans_date_trans_time: datetime = Field(..., examples=["2020-06-21 01:14:00"])
    category: Category = Field(..., examples=["shopping_net"])
    amt: float = Field(..., gt=0, examples=[950.0])
    gender: Literal["F", "M"] = Field(..., examples=["F"])
    dob: str = Field(..., description="date of birth YYYY-MM-DD", examples=["1952-03-14"])
    lat: float = Field(..., ge=-90, le=90, examples=[40.71])
    long: float = Field(..., ge=-180, le=180, examples=[-74.01])
    city_pop: int = Field(..., ge=0, examples=[8_336_000])
    merch_lat: float = Field(..., ge=-90, le=90, examples=[40.2])
    merch_long: float = Field(..., ge=-180, le=180, examples=[-74.8])
    # Card-history (velocity) features - optional; in production these come
    # from a feature store. Defaults describe a "normal" card.
    secs_since_last_txn: float = Field(HISTORY_DEFAULTS["secs_since_last_txn"], ge=0, examples=[600])
    txn_count_24h: float = Field(HISTORY_DEFAULTS["txn_count_24h"], ge=0, examples=[4])
    amt_sum_24h: float = Field(HISTORY_DEFAULTS["amt_sum_24h"], ge=0, examples=[2100])
    amt_ratio_to_card_mean: float = Field(HISTORY_DEFAULTS["amt_ratio_to_card_mean"], ge=0, examples=[9.5])


class Prediction(BaseModel):
    fraud_score: float
    is_fraud_pred: int
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    threshold: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n_flagged: int


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Scores card transactions with a gradient-boosting model. "
                "Returns a fraud probability, a yes/no decision and a risk level.",
    version=__version__,
)


def _to_frame(txns: list[Transaction]) -> pd.DataFrame:
    return pd.DataFrame([t.model_dump() for t in txns])


@app.get("/")
def root():
    return {"message": "Credit Card Fraud Detection API - see /docs"}


@app.get("/health")
def health():
    m = get_model()
    return {"status": "ok", "model": m.config["model_name"], "threshold": m.threshold,
            "trained_at": m.config["trained_at"]}


@app.get("/model-info")
def model_info():
    c = get_model().config
    return {k: c[k] for k in ("model_name", "threshold", "risk_bands", "test_metrics",
                              "input_columns", "history_features", "data_source", "trained_at")}


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction):
    m = get_model()
    try:
        row = m.predict(_to_frame([txn])).iloc[0]
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Prediction(fraud_score=float(row.fraud_score), is_fraud_pred=int(row.is_fraud_pred),
                      risk_level=row.risk_level, threshold=m.threshold)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    m = get_model()
    res = m.predict(_to_frame(req.transactions))
    preds = [Prediction(fraud_score=float(r.fraud_score), is_fraud_pred=int(r.is_fraud_pred),
                        risk_level=r.risk_level, threshold=m.threshold) for r in res.itertuples()]
    return BatchResponse(predictions=preds, n_flagged=int(res.is_fraud_pred.sum()))
