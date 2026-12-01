import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from courtside import ui

ui.page_setup("Backtest")
m = ui.meta(); g, _ = ui.test_games(); mt = ui.csv("metrics.csv")
st.title("Backtest vs bookmakers")
st.markdown(f"""<div class='cs-card'><b style='color:#ffb000'>What is this page?</b> A fair exam for the model. We trained it on games up to
{m['val_season']}, then let it predict every {m['test_season']} game before tip-off, as if it were live, and compared with what happened.<br>
<b style='color:#ffb000'>Who are the bookmakers?</b> Betting companies (sportsbooks such as DraftKings). Their odds are the toughest
benchmark there is: they employ analysts, see late injury news, and thousands of bettors put money on any mistake, which pushes
the odds toward the truth. A model that gets close to the bookmakers is a good model.</div>""", unsafe_allow_html=True)

d, lo, hi = m["lgb_minus_market_logloss"]
best = mt.iloc[:-1].sort_values("log_loss").iloc[0]
mkt = mt[mt.model.str.startswith("Bookmakers")].iloc[0]
ui.leds([(f"{int(mkt.n):,}", "games tested", None, "Every game of the season, none seen during training."),
         (f"{best.accuracy:.1%}", "model picks winner", ui.HOME_C, "How often the team our model favoured actually won."),
         (f"{mkt.accuracy:.1%}", "bookmakers pick", ui.MARKET_C, "How often the bookmakers' favourite won."),
         (f"{mt.iloc[0].accuracy:.1%}", "home team always", None, "Simplest possible rule: always pick the home team.")])
verdict = "Market better" if lo > 0 else ("Model better" if hi < 0 else "Close call")
ui.leds([(f"{d:+.4f}", "model minus market log loss", None, "Log loss scores the percentages, not only the picks (lower is better). Positive = bookmakers were a bit better."),
         (f"{lo:+.3f} to {hi:+.3f}", "95% interval", None, "Range the difference would fall in if we replayed the season many times. If it includes 0, the gap could be luck."),
         (verdict, "verdict", None, "Whether the gap with the bookmakers is statistically real.")])

tr_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "track_record.csv")
tr = pd.read_csv(tr_path) if os.path.exists(tr_path) else pd.DataFrame()
done = tr[tr.HOME_WIN.notna()] if len(tr) else tr
st.subheader("Live record", help="Every evening at 17:00 Brussels a scheduled job saves the pre-game predictions, "
             "and fills in the results the next day. These games were predicted before they were played.")
if len(done):
    yv = done.HOME_WIN.values
    llf = lambda p: float(-(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean())
    mk = done.dropna(subset=["MARKET_PROB"])
    ui.leds([(f"{len(done)}", f"games since {pd.to_datetime(done.DATE).min():%d %b}"),
             (f"{((done.P_MODEL > .5) == (done.HOME_WIN == 1)).mean():.0%}", "model picks winner", ui.HOME_C),
             (f"{((mk.MARKET_PROB > .5) == (mk.HOME_WIN == 1)).mean():.0%}" if len(mk) else "-", "bookmakers pick", ui.MARKET_C),
             (f"{llf(done.P_MODEL.clip(1e-4, 1 - 1e-4)):.3f}", "model log loss")])
    lt = done.dropna(subset=["P_MODEL_LATE"]) if "P_MODEL_LATE" in done else done.iloc[:0]
    if len(lt):
        yl = lt.HOME_WIN.values
        L = lambda p: float(-(yl * np.log(p) + (1 - yl) * np.log(1 - p)).mean())
        cl = lambda p: p.clip(1e-4, 1 - 1e-4)
        st.markdown("**Early (17:00 Brussels) vs late (~5 min before tip-off)**",
                    help="Same games, predicted twice. Late uses the final injury report and, when ESPN has published it, the starting five. Lower log loss is better.")
        ui.leds([(f"{L(cl(lt.P_MODEL)):.3f}", "model early", ui.HOME_C), (f"{L(cl(lt.P_MODEL_LATE)):.3f}", "model late", ui.HOME_C),
                 (f"{L(cl(lt.MARKET_PROB.fillna(.5))):.3f}", "market early", ui.MARKET_C), (f"{L(cl(lt.MARKET_LATE.fillna(.5))):.3f}", "market late", ui.MARKET_C),
                 (f"{lt.STARTERS.notna().mean():.0%}", "starting five found", None, "Share of games where ESPN had published the starters at snapshot time.")])
else:
    st.caption("Starts filling from tonight's games.")

st.subheader("The model ladder", help="Lower log loss is better: it punishes confident wrong predictions.")
fig = go.Figure()
colors = [ui.MARKET_C if s.startswith("Bookmakers") else ui.HOME_C for s in mt.model]
fig.add_bar(y=mt.model, x=mt.log_loss, orientation="h", marker_color=colors, text=[f"{v:.3f}" for v in mt.log_loss],
            textposition="outside", hovertemplate="%{y}: log loss %{x:.4f}<extra></extra>")
fig.update_layout(height=300, margin=dict(l=10, r=40, t=10, b=30), yaxis=dict(autorange="reversed"),
                  xaxis=dict(range=[0.55, 0.70], title="Log loss (lower is better)", gridcolor=ui.GRID_C),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig, width="stretch")
with st.expander("All scores"):
    st.dataframe(mt.rename(columns={"model": "Model", "log_loss": "Log loss", "brier": "Brier", "accuracy": "Accuracy", "auc": "AUC", "n": "Games"})
                 .style.format({"Log loss": "{:.4f}", "Brier": "{:.4f}", "Accuracy": "{:.1%}", "AUC": "{:.3f}"}), hide_index=True, width="stretch")

st.subheader("Calibration", help="When we say 70%, does it happen 70% of the time? Dots on the diagonal = honest probabilities.")
fig = go.Figure()
fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=ui.GRID_C, dash="dot"), name="Perfect", hoverinfo="skip")
for name, col in [("LightGBM", ui.HOME_C), ("Logistic", "#00b894"), ("Bookmakers", ui.MARKET_C)]:
    c_ = m["calibration"][name]
    fig.add_scatter(x=c_["pred"], y=c_["obs"], mode="lines+markers", name=name, line=dict(color=col, width=2),
                    marker=dict(size=9), customdata=c_["n"], hovertemplate=f"{name}: predicted %{{x:.0%}}, happened %{{y:.0%}} (%{{customdata}} games)<extra></extra>")
fig.update_layout(height=420, xaxis=dict(title="Predicted home win probability", tickformat=".0%", gridcolor=ui.GRID_C),
                  yaxis=dict(title="Actual home win rate", tickformat=".0%", gridcolor=ui.GRID_C), margin=dict(l=10, r=10, t=10, b=30),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")

st.subheader("Model vs market: who wins the disagreements?")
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
with st.expander("Biggest disagreements"):
  show = dis.sort_values("GAP", key=abs, ascending=False).head(25)
  st.dataframe(pd.DataFrame({"Date": show.DATE.dt.date, "Game": show.AWAY_TEAM + " @ " + show.HOME_TEAM,
                           "Score": show.AWAY_PTS.astype(int).astype(str) + "-" + show.HOME_PTS.astype(int).astype(str),
                           "Model (home)": show.P_MODEL, "Market (home)": show.MARKET_PROB, "Home won": show.HOME_WIN.astype(bool)})
             .style.format({"Model (home)": "{:.0%}", "Market (home)": "{:.0%}"}), hide_index=True, width="stretch")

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
st.plotly_chart(fig, width="stretch")
