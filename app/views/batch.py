import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui import FRAUD, LEGIT, ACCENT, OK, money, page_setup, score_frame, style_fig
from fraud_detection.config import CARD_ID, MODEL_INPUT_COLUMNS, SAMPLE_DATA_PATH, TARGET, TIMESTAMP
from fraud_detection.features import add_card_history_features

page_setup("Batch Scoring", "Upload a CSV of transactions (Kaggle schema) and get a scored, downloadable file.")

with st.expander("Required columns"):
    st.code(", ".join(MODEL_INPUT_COLUMNS))
    st.markdown(f"If the file also has `{CARD_ID}`, card-history (velocity) features are computed automatically. "
                f"If it has `{TARGET}`, the page also shows how accurate the model was on your file. "
                "(The bundled sample spans the training period, so see *Model performance* for honest hold-out results.)")

src = st.radio("Data", ["Use the sample file (full card histories)", "Upload my own CSV"], horizontal=True)
if src.startswith("Upload"):
    up = st.file_uploader("CSV file", type="csv")
    if up is None:
        st.stop()
    raw = pd.read_csv(up)
else:
    raw = pd.read_csv(SAMPLE_DATA_PATH)

raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]
missing = set(MODEL_INPUT_COLUMNS) - set(raw.columns)
if missing:
    st.error(f"Missing columns: {', '.join(sorted(missing))}")
    st.stop()


@st.cache_data(show_spinner="Scoring transactions…")
def run(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    if CARD_ID in df.columns:
        df = add_card_history_features(df)
    return pd.concat([df.reset_index(drop=True), score_frame(df)], axis=1)


scored = run(raw)
n_flag = int(scored["is_fraud_pred"].sum())

k = st.columns(4)
k[0].metric("Transactions scored", f"{len(scored):,}")
k[1].metric("Flagged as fraud", f"{n_flag:,}", f"{n_flag / len(scored):.2%}", delta_color="off", delta_arrow="off")
k[2].metric("Flagged amount", money(scored.loc[scored['is_fraud_pred'] == 1, 'amt'].sum()))
if TARGET in scored.columns:
    tp = int(((scored["is_fraud_pred"] == 1) & (scored[TARGET] == 1)).sum())
    k[3].metric("Fraud caught (labelled file)", f"{tp} / {int(scored[TARGET].sum())}",
                f"precision {tp / max(n_flag, 1):.0%}", delta_color="off", delta_arrow="off")
else:
    k[3].metric("Medium-risk (review)", f"{int((scored['risk_level'] == 'MEDIUM').sum()):,}")

a, b = st.columns([1, 1.4])
with a:
    counts = scored["risk_level"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"]).fillna(0)
    fig = px.pie(values=counts.values, names=counts.index, hole=.55,
                 color=counts.index, color_discrete_map={"LOW": OK, "MEDIUM": ACCENT, "HIGH": FRAUD})
    st.plotly_chart(style_fig(fig, 330).update_layout(title="Risk levels"), use_container_width=True)
with b:
    flagged = scored[scored["risk_level"] != "LOW"]
    if len(flagged):
        fig = px.scatter(flagged, x=pd.to_datetime(flagged[TIMESTAMP]), y="amt", color="risk_level", size="fraud_score",
                         hover_data=["category", "fraud_score"], log_y=True,
                         color_discrete_map={"MEDIUM": ACCENT, "HIGH": FRAUD}, labels={"x": "", "amt": "amount ($)"})
        fig.update_yaxes(dtick=1)
        st.plotly_chart(style_fig(fig, 330).update_layout(title="Flagged & review transactions"), use_container_width=True)
    else:
        st.info("No medium or high risk transactions in this file.")

st.markdown("#### Flagged transactions")
show = [c for c in [TIMESTAMP, "merchant", "category", "amt", "city", "state", "fraud_score", "risk_level", TARGET]
        if c in scored.columns]
st.dataframe(scored.loc[scored["risk_level"] != "LOW", show].sort_values("fraud_score", ascending=False),
             hide_index=True, use_container_width=True,
             column_config={"amt": st.column_config.NumberColumn("amount", format="$%.2f"),
                            "fraud_score": st.column_config.ProgressColumn("fraud score", min_value=0, max_value=1, format="%.3f")})

st.download_button("⬇️ Download all scored transactions (CSV)", scored.to_csv(index=False).encode(),
                   "scored_transactions.csv", "text/csv", type="primary")
