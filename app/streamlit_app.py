"""Fraud Detection dashboard - entry point.

Run:  streamlit run app/streamlit_app.py
Set API_URL=http://localhost:8000 to score through the FastAPI service
(otherwise the saved model is loaded directly).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ui import load_config, scoring_backend  # noqa: E402

st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="🛡️", layout="wide")

VIEWS = Path(__file__).parent / "views"
pages = {
    "Monitor": [
        st.Page(VIEWS / "overview.py", title="Overview", icon="📊", default=True),
        st.Page(VIEWS / "patterns.py", title="Fraud patterns", icon="🧭"),
        st.Page(VIEWS / "performance.py", title="Model performance", icon="🎯"),
    ],
    "Score": [
        st.Page(VIEWS / "score.py", title="Score a transaction", icon="🔍"),
        st.Page(VIEWS / "batch.py", title="Batch scoring", icon="📁"),
    ],
}
nav = st.navigation(pages)

cfg = load_config()
with st.sidebar:
    st.markdown("## 🛡️ Fraud Detection")
    st.caption(f"Model: **{cfg['model_name'].replace('_', ' ')}** · threshold **{cfg['threshold']:.2f}**")
    st.caption(f"Scoring via: **{scoring_backend()}**")
    st.divider()

nav.run()

with st.sidebar:
    st.divider()
    st.caption("Built with scikit-learn · FastAPI · Streamlit · Docker · AWS · Databricks")
