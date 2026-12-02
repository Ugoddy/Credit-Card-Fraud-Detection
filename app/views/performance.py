import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve

from app.ui import (
    ACCENT, FRAUD, GREY, LEGIT, OK, load_config, load_report, load_scored, money, page_setup, style_fig,
)

page_setup("Model Performance & Business Impact",
           "Move the threshold to trade missed fraud against analyst workload — every chart updates live.")

cfg = load_config()
df = load_scored()
y = df["is_fraud"].to_numpy()
s = df["fraud_score"].to_numpy()
amt = df["amt"].to_numpy()

with st.sidebar:
    st.markdown("### Decision settings")
    if "thr" not in st.session_state:
        st.session_state["thr"] = round(float(cfg["threshold"]), 2)
    thr = st.slider("Alert threshold", 0.01, 0.99, step=0.01, key="thr",
                    help="Transactions scoring above this are flagged for review / blocked.")
    review_cost = st.number_input("Cost per alert review ($)", 0, 500, 15, 5)
    st.button("Reset to model default", on_click=lambda: st.session_state.update(thr=round(float(cfg["threshold"]), 2)))

flag = s >= thr
tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
caught_amt = amt[flag & (y == 1)].sum(); missed_amt = amt[~flag & (y == 1)].sum()
total_cost = missed_amt + flag.sum() * review_cost

k = st.columns(6)
k[0].metric("PR-AUC", f"{average_precision_score(y, s):.3f}", help="Threshold-independent ranking quality")
k[1].metric("Recall", f"{recall:.1%}", help="Share of fraud cases caught")
k[2].metric("Precision", f"{precision:.1%}", help="Share of alerts that are real fraud")
k[3].metric("Fraud $ caught", money(caught_amt), f"{caught_amt / max(caught_amt + missed_amt, 1):.0%}", delta_arrow="off")
k[4].metric("Alerts", f"{int(flag.sum()):,}", f"{fp:,} false alarms", delta_color="off", delta_arrow="off")
k[5].metric("Total cost", money(total_cost), help="missed fraud $ + alerts × review cost")

# ---- threshold sweep (cached)
@st.cache_data
def sweep(review_cost: float) -> pd.DataFrame:
    rows = []
    for t in np.linspace(0.01, 0.99, 99):
        f = s >= t
        missed = amt[~f & (y == 1)].sum()
        rows.append({"threshold": t, "missed fraud $": missed, "review cost $": f.sum() * review_cost,
                     "total cost $": missed + f.sum() * review_cost,
                     "recall": (f & (y == 1)).sum() / max((y == 1).sum(), 1),
                     "precision": (f & (y == 1)).sum() / max(f.sum(), 1)})
    return pd.DataFrame(rows)

sw = sweep(review_cost)
best = sw.loc[sw["total cost $"].idxmin()]

a, b = st.columns([1.25, 1])
with a:
    fig = go.Figure()
    for col, color, w in [("missed fraud $", FRAUD, 2), ("review cost $", ACCENT, 2), ("total cost $", "#1F2A44", 4)]:
        fig.add_trace(go.Scatter(x=sw["threshold"], y=sw[col], name=col, line=dict(color=color, width=w)))
    fig.add_vline(x=thr, line_dash="dash", line_color=GREY, annotation_text="your threshold")
    fig.add_vline(x=best["threshold"], line_dash="dot", line_color=OK,
                  annotation_text=f"lowest cost @ {best['threshold']:.2f}", annotation_position="bottom right")
    fig.update_yaxes(tickprefix="$", title="cost")
    fig.update_xaxes(title="threshold")
    st.plotly_chart(style_fig(fig, 390).update_layout(title="Business cost curve"), use_container_width=True)
    st.caption(f"With reviews at **${review_cost}/alert**, the cheapest threshold is **{best['threshold']:.2f}** "
               f"(total {money(best['total cost $'])}). Your current setting costs {money(total_cost)}.")
with b:
    z = [[tn, fp], [fn, tp]]
    text = [[f"{tn:,}<br>true legit", f"{fp:,}<br>false alarm"], [f"{fn:,}<br>missed fraud", f"{tp:,}<br>caught fraud"]]
    fig = go.Figure(go.Heatmap(z=np.log1p(z), x=["Predicted legit", "Predicted fraud"], y=["Actual legit", "Actual fraud"],
                               text=text, texttemplate="%{text}", textfont=dict(size=15), showscale=False,
                               colorscale=[[0, "#F7F9FC"], [1, LEGIT]]))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(fig, 390, legend=False).update_layout(title="Confusion matrix"),
                    use_container_width=True)

c, d = st.columns(2)
with c:
    p, r, _ = precision_recall_curve(y, s)
    fig = go.Figure(go.Scatter(x=r, y=p, mode="lines", line=dict(color=LEGIT, width=3), name="PR curve",
                               fill="tozeroy", fillcolor="rgba(58,110,165,.08)"))
    fig.add_trace(go.Scatter(x=[recall], y=[precision], mode="markers", name="current threshold",
                             marker=dict(color=FRAUD, size=14, line=dict(color="white", width=2))))
    fig.update_xaxes(title="recall", range=[0, 1.02]); fig.update_yaxes(title="precision", range=[0, 1.05])
    st.plotly_chart(style_fig(fig, 370).update_layout(title="Precision–recall curve"), use_container_width=True)
with d:
    fig = px.histogram(df.assign(score=np.clip(s, 1e-4, 1)), x="score", color="label", nbins=50, log_y=True,
                       barmode="overlay", opacity=.65, color_discrete_map={"Fraud": FRAUD, "Legit": LEGIT},
                       labels={"label": ""})
    fig.add_vline(x=thr, line_dash="dash", line_color="#1F2A44")
    st.plotly_chart(style_fig(fig, 370).update_layout(title="Score distribution (log scale)", yaxis_title="transactions"),
                    use_container_width=True)

e, f = st.columns(2)
with e:
    comp = load_report("model_comparison.csv")
    st.markdown("#### Model comparison (validation period)")
    st.dataframe(comp[["model", "pr_auc", "roc_auc", "precision", "recall", "f1", "fraud_amount_caught_pct", "fit_seconds"]]
                 .rename(columns={"fraud_amount_caught_pct": "fraud $ caught"}),
                 hide_index=True, use_container_width=True,
                 column_config={"pr_auc": st.column_config.ProgressColumn("PR-AUC", min_value=0, max_value=1, format="%.3f"),
                                "fraud $ caught": st.column_config.NumberColumn(format="percent")})
    st.caption("PR-AUC is the headline metric: with 0.6% fraud, ROC-AUC looks great for every model and hides the real differences.")
with f:
    imp = load_report("feature_importance.csv").sort_values("importance")
    fig = px.bar(imp, x="importance", y="feature", orientation="h", error_x="std",
                 color_discrete_sequence=[LEGIT])
    st.plotly_chart(style_fig(fig, 420, legend=False).update_layout(
        title="Permutation importance (drop in PR-AUC)", yaxis_title=None), use_container_width=True)
