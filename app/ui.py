"""Shared helpers for the Streamlit dashboard: data loading, scoring, styling."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

from fraud_detection.config import (
    CONFIG_PATH, HISTORY_DEFAULTS, HISTORY_FEATURES, MODEL_INPUT_COLUMNS, REPORTS_DIR,
    TARGET, TEST_SCORES_PATH, TIMESTAMP,
)

API_URL = os.getenv("API_URL", "").rstrip("/")  # e.g. http://api:8000 in docker-compose

FRAUD = "#D64550"
LEGIT = "#3A6EA5"
ACCENT = "#F2A541"
OK = "#2E9E6A"
GREY = "#8A94A6"
PLOTLY_TEMPLATE = "plotly_white"
COLOR_MAP = {"Fraud": FRAUD, "Legit": LEGIT}


CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1350px;}
h1 {font-weight: 800; letter-spacing: -0.5px;}
div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E6E9EF; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 1px 3px rgba(16,24,40,.06);
}
div[data-testid="stMetricLabel"] p {font-size: .82rem; color: #5B6577; font-weight: 600;
    text-transform: uppercase; letter-spacing: .4px;}
div[data-testid="stMetricValue"] {font-size: 1.65rem; font-weight: 750;}
.risk-badge {display:inline-block; padding: 6px 16px; border-radius: 999px; font-weight: 800;
    font-size: 1.05rem; letter-spacing: .5px; color: white;}
.subtle {color: #5B6577; font-size: .92rem;}
.hero {background: linear-gradient(120deg, #1F2A44 0%, #3A6EA5 100%); color: white;
    padding: 22px 26px; border-radius: 16px; margin-bottom: 18px;}
.hero h2 {color: white; margin: 0 0 4px 0; font-weight: 800;}
.hero p {color: #DCE6F5; margin: 0; font-size: .98rem;}
</style>
"""


def page_setup(title: str, subtitle: str = ""):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"<div class='hero'><h2>{title}</h2><p>{subtitle}</p></div>", unsafe_allow_html=True)


def style_fig(fig, height: int = 380, legend: bool = True):
    fig.update_layout(template=PLOTLY_TEMPLATE, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Inter, Segoe UI, sans-serif", size=13),
                      title_font=dict(size=16), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def money(x: float) -> str:
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.2f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:,.1f}k"
    return f"${x:,.0f}"


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading scored transactions…")
def load_scored() -> pd.DataFrame:
    df = pd.read_csv(TEST_SCORES_PATH, parse_dates=[TIMESTAMP])
    df["label"] = np.where(df[TARGET] == 1, "Fraud", "Legit")
    df["date"] = df[TIMESTAMP].dt.date
    df["hour"] = df[TIMESTAMP].dt.hour
    df["weekday"] = df[TIMESTAMP].dt.day_name().str[:3]
    age = (df[TIMESTAMP] - pd.to_datetime(df["dob"])).dt.days / 365.25
    df["age_band"] = pd.cut(age, [17, 25, 35, 45, 55, 65, 75, 120],
                            labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66-75", "75+"]).astype(str)
    return df


@st.cache_data
def load_config() -> dict:
    return json.loads(Path(CONFIG_PATH).read_text())


@st.cache_data
def load_report(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / name)


def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.markdown("### Filters")
        dmin, dmax = df["date"].min(), df["date"].max()
        rng = st.slider("Date range", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="DD MMM YY")
        cats = st.multiselect("Merchant category", sorted(df["category"].unique()), placeholder="All categories")
        states = st.multiselect("State", sorted(df["state"].unique()), placeholder="All states")
    out = df[(df["date"] >= rng[0]) & (df["date"] <= rng[1])]
    if cats:
        out = out[out["category"].isin(cats)]
    if states:
        out = out[out["state"].isin(states)]
    if out.empty:
        st.warning("No transactions match these filters.")
        st.stop()
    return out


# ------------------------------------------------------------------ scoring
@st.cache_resource
def _local_model():
    from fraud_detection.predict import FraudModel
    return FraudModel()


def scoring_backend() -> str:
    return f"FastAPI ({API_URL})" if API_URL else "Local model"


def score_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Score transactions through the FastAPI service if API_URL is set, else locally."""
    cols = MODEL_INPUT_COLUMNS + HISTORY_FEATURES
    payload_df = df.copy()
    for c in HISTORY_FEATURES:
        if c not in payload_df:
            payload_df[c] = HISTORY_DEFAULTS[c]
    payload_df = payload_df[cols]
    if not API_URL:
        return _local_model().predict(payload_df).reset_index(drop=True)

    payload_df = payload_df.copy()
    payload_df[TIMESTAMP] = pd.to_datetime(payload_df[TIMESTAMP]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    payload_df["dob"] = pd.to_datetime(payload_df["dob"]).dt.strftime("%Y-%m-%d")
    out = []
    for start in range(0, len(payload_df), 2000):
        chunk = payload_df.iloc[start:start + 2000].to_dict(orient="records")
        r = requests.post(f"{API_URL}/predict/batch", json={"transactions": chunk}, timeout=60)
        r.raise_for_status()
        out.extend(r.json()["predictions"])
    return pd.DataFrame(out)[["fraud_score", "is_fraud_pred", "risk_level"]]


def risk_color(level: str) -> str:
    return {"HIGH": FRAUD, "MEDIUM": ACCENT, "LOW": OK}[level]
