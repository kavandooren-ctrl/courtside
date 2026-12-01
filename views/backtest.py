import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from courtside import ui

ui.page_setup("Backtest")
m = ui.meta(); g, _ = ui.test_games(); mt = ui.csv("metrics.csv")
st.title(f"Backtest: the full {m['test_season']} season")
st.caption(f"Every model was trained on {m['train_seasons'][0]} to {m['val_season']} and never saw a single {m['test_season']} game. "
           "The bookmaker probability comes from the closing point spread.")

d, lo, hi = m["lgb_minus_market_logloss"]
best = mt.iloc[:-1].sort_values("log_loss").iloc[0]
mkt = mt[mt.model.str.startswith("Bookmakers")].iloc[0]
c = st.columns(4)
c[0].metric("Games tested", f"{int(mkt.n):,}")
c[1].metric("Best model picks the winner", f"{best.accuracy:.1%}", f"{best.model.split(' (')[0]}", delta_color="off")
c[2].metric("Bookmakers pick the winner", f"{mkt.accuracy:.1%}")
c[3].metric("Home team always", f"{mt.iloc[0].accuracy:.1%}")

st.subheader("The model ladder")
st.markdown("Lower **log loss** is better: it punishes confident wrong predictions. It is the fairest score for probabilities.")
fig = go.Figure()
colors = [ui.MARKET_C if s.startswith("Bookmakers") else ui.HOME_C for s in mt.model]
fig.add_bar(y=mt.model, x=mt.log_loss, orientation="h", marker_color=colors, text=[f"{v:.3f}" for v in mt.log_loss],
            textposition="outside", hovertemplate="%{y}: log loss %{x:.4f}<extra></extra>")
fig.update_layout(height=300, margin=dict(l=10, r=40, t=10, b=30), yaxis=dict(autorange="reversed"),
                  xaxis=dict(range=[0.55, 0.70], title="Log loss (lower is better)", gridcolor=ui.GRID_C),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(mt.rename(columns={"model": "Model", "log_loss": "Log loss", "brier": "Brier", "accuracy": "Accuracy", "auc": "AUC", "n": "Games"})
             .style.format({"Log loss": "{:.4f}", "Brier": "{:.4f}", "Accuracy": "{:.1%}", "AUC": "{:.3f}"}), hide_index=True, use_container_width=True)
st.markdown(f"LightGBM's log loss is **{d:+.4f}** versus the market (95% bootstrap interval {lo:+.4f} to {hi:+.4f}). "
            + ("The interval excludes zero: the market is genuinely better." if lo > 0 else "The interval includes zero: no significant difference."))

st.subheader("Calibration: when we say 70%, does it happen 70% of the time?")
fig = go.Figure()
fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=ui.GRID_C, dash="dot"), name="Perfect", hoverinfo="skip")
for name, col in [("LightGBM", ui.HOME_C), ("Logistic", "#00b894"), ("Bookmakers", ui.MARKET_C)]:
    c_ = m["calibration"][name]
    fig.add_scatter(x=c_["pred"], y=c_["obs"], mode="lines+markers", name=name, line=dict(color=col, width=2),
                    marker=dict(size=9), customdata=c_["n"], hovertemplate=f"{name}: predicted %{{x:.0%}}, happened %{{y:.0%}} (%{{customdata}} games)<extra></extra>")
fig.update_layout(height=420, xaxis=dict(title="Predicted home win probability", tickformat=".0%", gridcolor=ui.GRID_C),
                  yaxis=dict(title="Actual home win rate", tickformat=".0%", gridcolor=ui.GRID_C), margin=dict(l=10, r=10, t=10, b=30),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)

st.subheader("When the model and the market disagree, who is right?")
g = g.copy(); g["GAP"] = g.P_MODEL - g.MARKET_PROB
thr = st.slider("Minimum disagreement (percentage points)", 5, 25, 10)
dis = g[g.GAP.abs() >= thr / 100].copy()
dis["Model pick right"] = ((dis.P_MODEL > .5) == (dis.HOME_WIN == 1))
dis["Market pick right"] = ((dis.MARKET_PROB > .5) == (dis.HOME_WIN == 1))
y = dis.HOME_WIN.values
ll = lambda p: float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()) if len(y) else np.nan
c = st.columns(3)
c[0].metric("Games with that gap", len(dis))
c[1].metric("Model log loss on them", f"{ll(dis.P_MODEL.clip(1e-4, 1 - 1e-4)):.3f}")
c[2].metric("Market log loss on them", f"{ll(dis.MARKET_PROB.clip(1e-4, 1 - 1e-4)):.3f}")
st.caption("The market usually wins these games: its line includes late injury news, rest decisions and lineups the model can't see.")
show = dis.sort_values("GAP", key=abs, ascending=False).head(25)
st.dataframe(pd.DataFrame({"Date": show.DATE.dt.date, "Game": show.AWAY_TEAM + " @ " + show.HOME_TEAM,
                           "Score": show.AWAY_PTS.astype(int).astype(str) + "-" + show.HOME_PTS.astype(int).astype(str),
                           "Model (home)": show.P_MODEL, "Market (home)": show.MARKET_PROB, "Home won": show.HOME_WIN.astype(bool)})
             .style.format({"Model (home)": "{:.0%}", "Market (home)": "{:.0%}"}), hide_index=True, use_container_width=True)

st.subheader("Accuracy by month")
g["MONTH"] = g.DATE.dt.to_period("M").dt.to_timestamp()
mm = g.groupby("MONTH").apply(lambda x: pd.Series({"Model": ((x.P_MODEL > .5) == (x.HOME_WIN == 1)).mean(),
                                                    "Bookmakers": ((x.MARKET_PROB > .5) == (x.HOME_WIN == 1)).mean(), "n": len(x)}))
fig = go.Figure()
for n, col in [("Model", ui.HOME_C), ("Bookmakers", ui.MARKET_C)]:
    fig.add_scatter(x=mm.index, y=mm[n], mode="lines+markers", name=n, line=dict(color=col, width=2), marker=dict(size=8),
                    hovertemplate=f"{n} %{{x|%b %Y}}: %{{y:.1%}}<extra></extra>")
fig.update_layout(height=320, yaxis=dict(tickformat=".0%", gridcolor=ui.GRID_C, title="Winners picked"), margin=dict(l=10, r=10, t=10, b=30),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.1))
st.plotly_chart(fig, use_container_width=True)
