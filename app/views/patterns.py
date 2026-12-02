import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui import COLOR_MAP, FRAUD, LEGIT, load_scored, page_setup, sidebar_filters, style_fig

page_setup("Fraud Patterns", "When, where and how fraud happens — the signals the model learned.")
df = sidebar_filters(load_scored())

days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
heat = (df.pivot_table(index="weekday", columns="hour", values="is_fraud", aggfunc="mean")
          .reindex(days).reindex(columns=range(24)))
fig = px.imshow(heat * 100, aspect="auto", color_continuous_scale=["#F7F9FC", "#F6B4BA", FRAUD],
                labels=dict(x="hour of day", y="", color="fraud rate %"))
fig.update_xaxes(dtick=1)
st.plotly_chart(style_fig(fig, 330, legend=False).update_layout(title="Fraud rate by weekday × hour — fraud spikes after 10pm"),
                width="stretch")

a, b = st.columns(2)
with a:
    d = df[df["amt"] > 0].assign(log_amt=np.log10(df["amt"]))
    fig = px.histogram(d, x="log_amt", color="label", histnorm="probability density", nbins=70, barmode="overlay",
                       opacity=.6, color_discrete_map=COLOR_MAP, labels={"log_amt": "amount", "label": ""})
    ticks = [1, 10, 100, 1000, 10000]
    fig.update_xaxes(tickvals=np.log10(ticks), ticktext=[f"${t:,}" for t in ticks])
    st.plotly_chart(style_fig(fig, 360).update_layout(title="Amount by class (fraud: big-ticket or tiny tests)",
                                                      yaxis_title="density"), width="stretch")
with b:
    ab = df.groupby("age_band", observed=True)["is_fraud"].mean().reset_index()
    fig = px.bar(ab, x="age_band", y="is_fraud", color_discrete_sequence=["#E07A5F"],
                 labels={"age_band": "cardholder age", "is_fraud": "fraud rate"})
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(style_fig(fig, 360, legend=False).update_layout(title="Fraud rate by cardholder age"),
                    width="stretch")

st.markdown("#### Card velocity — compromised cards get hit in bursts")
v = df.copy()
v["24h spend bucket"] = pd.cut(v["amt_sum_24h"], [-1, 50, 200, 500, 1000, 2500, 1e9],
                               labels=["<$50", "$50–200", "$200–500", "$500–1k", "$1k–2.5k", ">$2.5k"])
v["prior txns (24h)"] = pd.cut(v["txn_count_24h"], [-1, 0, 1, 2, 4, 7, 1e9],
                               labels=["0", "1", "2", "3–4", "5–7", "8+"])
c1, c2 = st.columns(2)
for col, container in [("24h spend bucket", c1), ("prior txns (24h)", c2)]:
    g = v.groupby(col, observed=True).agg(rate=("is_fraud", "mean"), txns=("amt", "size")).reset_index()
    fig = px.bar(g, x=col, y="rate", text=g["txns"].map(lambda n: f"{n:,} txns"),
                 color="rate", color_continuous_scale=["#9DB7D5", "#F2A541", FRAUD])
    fig.update_yaxes(tickformat=".1%", title="fraud rate")
    fig.update_traces(textposition="outside", cliponaxis=False)
    container.plotly_chart(style_fig(fig, 360, legend=False).update_layout(
        title=f"Fraud rate by {col}", coloraxis_showscale=False), width="stretch")

st.markdown("#### Where fraudulent purchases happened")
fr = df[df["is_fraud"] == 1]
fig = px.scatter_geo(fr, lat="merch_lat", lon="merch_long", scope="usa", size="amt", size_max=16,
                     color="category", hover_data={"amt": ":$.2f", "city": True, "state": True},
                     opacity=.7)
fig.update_geos(bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#EEF2F8", subunitcolor="#FFFFFF")
st.plotly_chart(style_fig(fig, 620).update_layout(
    margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.02, yanchor="top", title=None, font=dict(size=12))),
    width="stretch")
