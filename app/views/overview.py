import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.ui import (
    FRAUD, LEGIT, OK, load_config, load_scored, money, page_setup, sidebar_filters, style_fig,
)

page_setup("Fraud Monitoring Overview",
           "Hold-out transactions scored by the production model — what happened and what the model caught.")

cfg = load_config()
thr = cfg["threshold"]
df = sidebar_filters(load_scored())
df = df.assign(flagged=(df["fraud_score"] >= thr).astype(int))

fraud = df[df["is_fraud"] == 1]
caught = fraud[fraud["flagged"] == 1]
fp = df[(df["flagged"] == 1) & (df["is_fraud"] == 0)]

df = df.assign(fraud_amt=df["amt"] * df["is_fraud"], caught_amt=df["amt"] * df["is_fraud"] * df["flagged"],
               tp=df["is_fraud"] * df["flagged"])
daily = df.groupby("date").agg(txns=("amt", "size"), fraud=("is_fraud", "sum"), losses=("fraud_amt", "sum"),
                               caught_amt=("caught_amt", "sum"), alerts=("flagged", "sum"), tp=("tp", "sum"))
prec7 = (daily["tp"].rolling(7, min_periods=1).sum() / daily["alerts"].rolling(7, min_periods=1).sum().clip(lower=1))
c = st.columns(6)
c[0].metric("Transactions", f"{len(df):,}", chart_data=daily["txns"].tolist(), chart_type="area")
c[1].metric("Fraud cases", f"{len(fraud):,}", f"{len(fraud) / len(df):.2%} rate", delta_color="off",
            delta_arrow="off", chart_data=daily["fraud"].tolist(), chart_type="bar")
c[2].metric("Fraud losses", money(fraud["amt"].sum()), chart_data=daily["losses"].tolist(), chart_type="bar")
c[3].metric("Fraud $ caught", money(caught["amt"].sum()),
            f"{caught['amt'].sum() / max(fraud['amt'].sum(), 1):.0%} of losses", delta_arrow="off",
            chart_data=daily["caught_amt"].tolist(), chart_type="bar")
c[4].metric("Alerts raised", f"{int(df['flagged'].sum()):,}", f"{df['flagged'].mean():.2%} of txns",
            delta_color="off", delta_arrow="off", chart_data=daily["alerts"].tolist(), chart_type="bar")
c[5].metric("Alert precision", f"{len(caught) / max(df['flagged'].sum(), 1):.0%}",
            f"{len(fp):,} false alarms", delta_color="off", delta_arrow="off",
            chart_data=prec7.round(3).tolist(), chart_type="line")

# ---- daily trend
daily["caught"] = daily["tp"]
hit = daily[daily["fraud"] > 0]
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(go.Scatter(x=daily.index, y=daily["txns"], name="Transactions", line=dict(color=LEGIT, width=2),
                         fill="tozeroy", fillcolor="rgba(58,110,165,0.10)"), secondary_y=False)
fig.add_trace(go.Bar(x=daily.index, y=daily["fraud"], name="Fraud cases", marker_color=FRAUD, opacity=.85),
              secondary_y=True)
fig.add_trace(go.Scatter(x=hit.index, y=hit["caught"], name="Caught by model", mode="markers",
                         marker=dict(color=OK, size=7, symbol="diamond")), secondary_y=True)
fig.update_yaxes(title_text="transactions / day", secondary_y=False, showgrid=False)
fig.update_yaxes(title_text="fraud cases / day", secondary_y=True, rangemode="tozero", tickformat=",d",
                 range=[0, daily["fraud"].max() * 1.15 + 1])
fig.update_yaxes(rangemode="tozero", secondary_y=False)
st.plotly_chart(style_fig(fig, 360).update_layout(title="Daily volume and fraud"), use_container_width=True)

left, right = st.columns(2)
with left:
    cat = (df.groupby("category").agg(fraud_amt=("amt", lambda s: s[df.loc[s.index, "is_fraud"] == 1].sum()),
                                      fraud_rate=("is_fraud", "mean"), cases=("is_fraud", "sum"))
             .sort_values("fraud_amt"))
    fig = px.bar(cat, x="fraud_amt", y=cat.index, orientation="h", color="fraud_rate",
                 color_continuous_scale=["#F6D5D8", FRAUD], text=cat["cases"].astype(int).astype(str) + " cases",
                 labels={"fraud_amt": "fraud losses ($)", "y": "", "fraud_rate": "fraud rate"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(range=[0, cat["fraud_amt"].max() * 1.25])
    st.plotly_chart(style_fig(fig, 430, legend=False).update_layout(title="Fraud losses by merchant category",
                                                                    yaxis_title=None), use_container_width=True)
with right:
    st_rate = df.groupby("state").agg(rate=("is_fraud", "mean"), cases=("is_fraud", "sum"), txns=("amt", "size"))
    st_rate = st_rate.reset_index()
    fig = px.choropleth(st_rate, locations="state", locationmode="USA-states", color="rate", scope="usa",
                        color_continuous_scale=["#EEF3F9", "#F6B4BA", FRAUD], hover_data={"cases": True, "txns": ":,"},
                        labels={"rate": "fraud rate"})
    fig.update_coloraxes(colorbar_tickformat=".1%")
    st.plotly_chart(style_fig(fig, 430, legend=False).update_layout(title="Fraud rate by cardholder state",
                                                                    geo=dict(bgcolor="rgba(0,0,0,0)")),
                    use_container_width=True)

st.markdown("#### Highest-risk transactions in this period")
top = (df.sort_values("fraud_score", ascending=False)
         .head(15)[["trans_date_trans_time", "category", "amt", "state", "city", "fraud_score", "label"]]
         .rename(columns={"trans_date_trans_time": "time", "label": "actual"}))
st.dataframe(
    top, hide_index=True, use_container_width=True,
    column_config={
        "amt": st.column_config.NumberColumn("amount", format="$%.2f"),
        "fraud_score": st.column_config.ProgressColumn("fraud score", min_value=0, max_value=1, format="%.3f"),
        "time": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"),
    },
)
