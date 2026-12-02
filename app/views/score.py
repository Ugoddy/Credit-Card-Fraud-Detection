from datetime import date, datetime, time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui import FRAUD, GREY, LEGIT, OK, ACCENT, load_config, page_setup, risk_color, score_frame, style_fig
from fraud_detection.config import CATEGORIES, HISTORY_DEFAULTS

page_setup("Score a Transaction", "Enter a card transaction and get a real-time fraud decision with the reasons behind it.")
cfg = load_config()

CITIES = {
    "New York, NY": (40.71, -74.01, 8_336_000), "Chicago, IL": (41.88, -87.63, 2_694_000),
    "Houston, TX": (29.76, -95.37, 2_320_000), "Denver, CO": (39.74, -104.99, 727_000),
    "Seattle, WA": (47.61, -122.33, 753_000), "Miami, FL": (25.76, -80.19, 467_000),
    "Boise, ID": (43.62, -116.20, 228_000), "Burlington, VT": (44.48, -73.21, 42_000),
}
PRESETS = {
    "🛒 Everyday grocery shop": dict(category="grocery_pos", amt=54.20, hour=17, minute=35, gender="F", dob=date(1984, 5, 2),
                                     city="Chicago, IL", away_km=5, secs=2 * 86_400, cnt=0, sum24=0.0, ratio=0.9),
    "🌙 Late-night online spree": dict(category="shopping_net", amt=1_049.99, hour=1, minute=12, gender="M", dob=date(1949, 8, 19),
                                       city="Boise, ID", away_km=1400, secs=420, cnt=5, sum24=2_650.0, ratio=11.0),
    "⛽ Card-testing charge": dict(category="gas_transport", amt=7.50, hour=2, minute=40, gender="F", dob=date(1961, 1, 30),
                                   city="Miami, FL", away_km=40, secs=900, cnt=3, sum24=1_200.0, ratio=0.2),
}

preset_name = st.radio("Start from an example", list(PRESETS), horizontal=True)
p = PRESETS[preset_name]

with st.form("txn"):
    st.markdown("##### Transaction")
    c1, c2, c3, c4 = st.columns(4)
    category = c1.selectbox("Merchant category", CATEGORIES, index=CATEGORIES.index(p["category"]))
    amt = c2.number_input("Amount ($)", 0.01, 50_000.0, float(p["amt"]), step=10.0)
    tx_date = c3.date_input("Date", date(2020, 6, 20))
    tx_time = c4.time_input("Time", time(p["hour"], p["minute"]))

    st.markdown("##### Cardholder & merchant")
    d1, d2, d3, d4 = st.columns(4)
    gender = d1.selectbox("Gender", ["F", "M"], index=["F", "M"].index(p["gender"]))
    dob = d2.date_input("Date of birth", p["dob"], min_value=date(1920, 1, 1), max_value=date(2005, 12, 31))
    city = d3.selectbox("Home city", list(CITIES), index=list(CITIES).index(p["city"]))
    away_km = d4.slider("Merchant distance from home (km)", 0, 3000, int(p["away_km"]))

    with st.expander("Card history (velocity features)", expanded=True):
        st.caption("In production these come from a feature store that tracks each card's recent activity.")
        e1, e2, e3, e4 = st.columns(4)
        secs = e1.number_input("Seconds since previous purchase", 0, 30 * 86_400, int(p["secs"]), step=60)
        cnt = e2.number_input("Purchases in previous 24h", 0, 50, int(p["cnt"]))
        sum24 = e3.number_input("Spend in previous 24h ($)", 0.0, 50_000.0, float(p["sum24"]), step=50.0)
        ratio = e4.number_input("Amount ÷ card's usual amount", 0.0, 100.0, float(p["ratio"]), step=0.5)
    submitted = st.form_submit_button("Score transaction", type="primary", use_container_width=True)

lat, lon, pop = CITIES[city]
# place the merchant `away_km` east of home (1° longitude ≈ 111 km × cos(lat))
import math  # noqa: E402
merch_long = lon + away_km / (111.0 * math.cos(math.radians(lat)))
txn = {
    "trans_date_trans_time": datetime.combine(tx_date, tx_time), "category": category, "amt": amt,
    "gender": gender, "dob": dob.isoformat(), "lat": lat, "long": lon, "city_pop": pop,
    "merch_lat": lat, "merch_long": merch_long, "secs_since_last_txn": secs, "txn_count_24h": cnt,
    "amt_sum_24h": sum24, "amt_ratio_to_card_mean": ratio,
}

if submitted or "last_score" not in st.session_state or st.session_state.get("preset") != preset_name:
    st.session_state["preset"] = preset_name

    # What-if explanation: reset one factor at a time to a "typical" value and
    # measure how much the fraud score drops.
    typical = {
        "Amount": {"amt": 45.0, "amt_ratio_to_card_mean": 1.0},
        "Time of day": {"trans_date_trans_time": datetime.combine(tx_date, time(14, 0))},
        "Merchant category": {"category": "gas_transport"},
        "Recent spend (24h)": {"amt_sum_24h": 60.0, "txn_count_24h": 1},
        "Purchase gap": {"secs_since_last_txn": HISTORY_DEFAULTS["secs_since_last_txn"]},
        "Distance from home": {"merch_long": lon + 0.1},
    }
    rows = [txn] + [{**txn, **change} for change in typical.values()]
    try:
        res = score_frame(pd.DataFrame(rows))
        st.session_state["last_score"] = (res, list(typical))
    except Exception as exc:  # API down etc.
        st.error(f"Scoring failed: {exc}")
        st.stop()

res, factors = st.session_state["last_score"]
score = float(res.loc[0, "fraud_score"]); level = res.loc[0, "risk_level"]

left, right = st.columns([1, 1.3])
with left:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score * 100, number={"suffix": "%", "valueformat": ".1f", "font": {"size": 46}},
        title={"text": "Fraud probability"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": risk_color(level), "thickness": .3},
               "steps": [{"range": [0, cfg["risk_bands"]["medium"] * 100], "color": "#E8F5EE"},
                         {"range": [cfg["risk_bands"]["medium"] * 100, cfg["threshold"] * 100], "color": "#FDF1DE"},
                         {"range": [cfg["threshold"] * 100, 100], "color": "#FBE3E5"}],
               "threshold": {"line": {"color": "#1F2A44", "width": 3}, "value": cfg["threshold"] * 100}}))
    st.plotly_chart(style_fig(fig, 300, legend=False), use_container_width=True)
    action = {"HIGH": "Block & contact cardholder", "MEDIUM": "Step-up verification (OTP)", "LOW": "Approve"}[level]
    st.markdown(f"<div style='text-align:center'><span class='risk-badge' style='background:{risk_color(level)}'>"
                f"{level} RISK</span><p class='subtle' style='margin-top:10px'>Recommended action: "
                f"<b>{action}</b></p></div>", unsafe_allow_html=True)
with right:
    drops = pd.DataFrame({"factor": factors, "impact": score - res["fraud_score"].iloc[1:].to_numpy()})
    drops = drops.sort_values("impact")
    colors = [FRAUD if v > 0.01 else (OK if v < -0.01 else GREY) for v in drops["impact"]]
    fig = go.Figure(go.Bar(x=drops["impact"] * 100, y=drops["factor"], orientation="h", marker_color=colors,
                           text=[f"{v * 100:+.1f} pts" for v in drops["impact"]], textposition="outside",
                           cliponaxis=False))
    lim = max(5.0, float(drops["impact"].abs().max()) * 100 * 1.35)
    fig.update_xaxes(title="score points this factor adds (vs a typical value)", zeroline=True, range=[-lim, lim])
    st.plotly_chart(style_fig(fig, 340, legend=False).update_layout(title="Why this score?"), use_container_width=True)
    st.caption("Each bar shows how much the fraud probability would fall if that factor were typical "
               "(e.g. a $45 purchase at 2pm). Red factors push the score up.")
