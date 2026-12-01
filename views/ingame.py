import json, os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from courtside import ui
from courtside.ingame import LABELS
from courtside.train import ART

ui.page_setup("In-game")
st.title("In-game win probability")
st.caption("Win chance after every play of a 2025-26 game. Filter, pick a game, then a moment.")


@st.cache_resource
def ingame():
    b = joblib.load(os.path.join(ART, "ingame_model.joblib"))
    return b["model"], b["feats"], shap.TreeExplainer(b["model"])


@st.cache_data
def states():
    return pd.read_parquet(os.path.join(ART, "ingame_test_states.parquet"))


m, feats, expl = ingame()
S = states(); g, _ = ui.test_games()
g = g[g.GAME_ID.isin(set(S.GAME_ID))].sort_values("DATE")
pre = st.session_state.pop("replay", None) or st.query_params.get("game")
teams_ = sorted(set(g.HOME_TEAM))
dflt = g.set_index("GAME_ID").loc[pre, "HOME_TEAM"] if pre in set(g.GAME_ID) else st.session_state.get("team", "OKC")
if pre in set(g.GAME_ID) and st.session_state.get("team") in teams_:
    r0 = g.set_index("GAME_ID").loc[pre]
    dflt = st.session_state["team"] if st.session_state["team"] in (r0.HOME_TEAM, r0.AWAY_TEAM) else dflt
c1, c2, c3, c4 = st.columns(4)
team = c1.selectbox("Team", teams_, index=teams_.index(dflt) if dflt in teams_ else 0)
sub = g[(g.HOME_TEAM == team) | (g.AWAY_TEAM == team)]
ss_ = sorted(set(sub.SEASON)); seas = c2.multiselect("Season", ss_, default=ss_, help="Play-by-play is available for 2025-26.")
TY = {"Regular Season": "Regular season", "PlayIn": "Play-in", "Playoffs": "Playoffs"}
ty_ = [k for k in TY if k in set(sub.SEASON_TYPE)]
typ = c3.multiselect("Games", ty_, default=ty_, format_func=TY.get)
opp_all = sorted(set(sub.HOME_TEAM) | set(sub.AWAY_TEAM) - {team})
opp = c4.multiselect("Opponent(s)", opp_all, placeholder="All opponents")
sub = sub[sub.SEASON.isin(seas) & sub.SEASON_TYPE.isin(typ)]
if opp:
    sub = sub[sub.HOME_TEAM.isin(opp) | sub.AWAY_TEAM.isin(opp)]
if not len(sub):
    st.info("No games for this selection."); st.stop()
labels = {r.GAME_ID: f"{r.DATE:%d %b %Y} · {r.AWAY_TEAM} {r.AWAY_PTS:.0f} @ {r.HOME_TEAM} {r.HOME_PTS:.0f}" for _, r in sub.iterrows()}
ids = list(labels)
gid = st.selectbox(f"Game ({len(ids)} match)", ids, format_func=labels.get, index=ids.index(pre) if pre in ids else len(ids) - 1)
row = g.set_index("GAME_ID").loc[gid]; h, a = row.HOME_TEAM, row.AWAY_TEAM
s = S[S.GAME_ID == gid].reset_index(drop=True)
s["ELAPSED"] = np.where(s.PERIOD <= 4, 2880 - s.SECS_LEFT, 2880 + (s.PERIOD - 5) * 300 + (300 - s.SECS_LEFT)) / 60
s["SWING"] = s.WP.diff().fillna(0)

fig = go.Figure()
fig.add_scatter(x=s.ELAPSED, y=s.WP * 100, mode="lines", line=dict(color=ui.HOME_C, width=2), fill="tozeroy",
                fillcolor="rgba(37,125,224,0.12)", name=f"{h} win %",
                customdata=np.stack([s.scoreAway, s.scoreHome, s.description.fillna("")], axis=1),
                hovertemplate=f"%{{x:.1f}} min · {a} %{{customdata[0]}} - {h} %{{customdata[1]}}<br>{h} %{{y:.0f}}%<br>%{{customdata[2]}}<extra></extra>")
fig.add_hline(y=50, line_dash="dot", line_color=ui.MARKET_C)
top = s.reindex(s.SWING.abs().sort_values(ascending=False).index).head(4)
for _, r in top.iterrows():
    fig.add_annotation(x=r.ELAPSED, y=r.WP * 100, text=f"{r.SWING * 100:+.0f}", showarrow=True, arrowhead=0, ay=-25,
                       font=dict(size=11))
for q in (12, 24, 36):
    fig.add_vline(x=q, line_color=ui.GRID_C)
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=30), showlegend=False,
                  xaxis=dict(title="Minutes played", gridcolor=ui.GRID_C), yaxis=dict(title=f"{h} win probability (%)", range=[0, 100], gridcolor=ui.GRID_C),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.subheader(f"{ui.name(a)} @ {ui.name(h)}")
ui.leds([(f"{s.PRE_P.iloc[0]:.0%}", f"{h} pre-game win chance", ui.HOME_C, "The pre-game model's estimate: the starting point of the curve."), (f"{row.AWAY_PTS:.0f}-{row.HOME_PTS:.0f}", f"final · {a} - {h}"),
         (f"{top.SWING.abs().max() * 100:.0f} pts", "biggest single-play swing", None, "Largest change in win chance caused by one play.")])
periods = sorted(s.PERIOD.unique())
pc, cc, mc = st.columns([3, 1, 1])
per = pc.radio("Quarter", periods, index=min(1, len(periods) - 1), horizontal=True,
               format_func=lambda q: f"Q{q}" if q <= 4 else f"OT{q - 4}")
plen = 12 if per <= 4 else 5
mm = cc.number_input("Min left", 0, plen, min(6, plen))
ss = mc.number_input("Sec left", 0, 59, 0)
target = min(plen * 60, mm * 60 + ss)
sp = s[s.PERIOD == per]
sp_sec = np.where(per <= 4, sp.SECS_LEFT - (4 - per) * 720, sp.SECS_LEFT)
i = sp.index[int(np.abs(sp_sec - target).argmin())]; st_row = s.loc[i]
fig.add_vline(x=st_row.ELAPSED, line_color="#ffb000", line_width=2)
st.plotly_chart(fig, width="stretch")

with st.expander("Biggest swings"):
  for _, r in top.sort_values("ELAPSED").iterrows():
    st.markdown(f"- Q{int(r.PERIOD)} {int(r.SECS_LEFT % 720 // 60) if r.PERIOD <= 4 else int(r.SECS_LEFT // 60)}:{int(r.SECS_LEFT % 60):02d} · "
                f"{r.description}: **{r.SWING * 100:+.0f} pts** for {h} (score {a} {int(r.scoreAway)}-{int(r.scoreHome)} {h})")

st.subheader("Why this probability at this moment?", help="SHAP values of the in-game model, grouped into four drivers that always appear "
             "in the same order. The orange number is the situation behind each bar. The start is the model's average over all game moments.")
X = pd.DataFrame([st_row]).reindex(columns=feats).astype(float)
sv = expl.shap_values(X); sv = sv[1] if isinstance(sv, list) else sv
base = float(np.atleast_1d(expl.expected_value)[-1])
sv = pd.Series(sv[0], index=feats)
groups = {"Score margin": ["MARGIN", "MARGIN_PER_SQRT"], "Time left": ["SECS_LEFT", "LOG_SECS", "PERIOD"],
          "Pre-game team strength": ["PRE_LOGIT", "PRE_X_TIME"], "Possession": ["HOME_POSS"]}
mg = int(st_row.scoreHome - st_row.scoreAway); left_s = int(st_row.SECS_LEFT)
vals = [f"{h} {mg:+d}" if mg else "tied", f"{left_s // 60}:{left_s % 60:02d} left" + (" in OT" if st_row.PERIOD > 4 else ""),
        f"{h} {s.PRE_P.iloc[0]:.0%} pre-game", {1: f"{h} ball", -1: f"{a} ball"}.get(int(st_row.HOME_POSS), "unknown")]
steps, cur = [], base
for k_, v in groups.items():
    d_ = sv[v].sum(); steps.append((k_, (1 / (1 + np.exp(-(cur + d_))) - 1 / (1 + np.exp(-cur))) * 100)); cur += d_
s0, s1 = 1 / (1 + np.exp(-base)) * 100, 1 / (1 + np.exp(-cur)) * 100
c1, c2 = st.columns([3, 1])
c1.plotly_chart(ui.waterfall_fig(steps, s0, s1, h, a, height=330, values=vals, start_label="Average moment"), width="stretch")
with c2:
    st.markdown(ui.led(f"{s1:.0f}%", f"{h} win chance now", ui.HOME_C), unsafe_allow_html=True)
    st.markdown(ui.led(f"{int(st_row.scoreAway)}-{int(st_row.scoreHome)}", f"{a} - {h} · Q{int(st_row.PERIOD)}" if st_row.PERIOD <= 4 else f"{a} - {h} · OT"),
                unsafe_allow_html=True)
    st.caption(f"Last play: {st_row.description}")

im = json.load(open(os.path.join(ART, "ingame_metrics.json")))
st.subheader("How good is the live model?", help="Tested on every 2025-26 game, which the model never saw. At each moment we ask: "
             "did the team the model favoured win? We compare with the simplest rule: 'the team that is ahead wins'.")
ck = pd.DataFrame(im["checkpoints"]).T
fig2 = go.Figure()
fig2.add_bar(x=ck.index, y=ck.lgb_acc, name="Model's favourite wins", marker_color=ui.HOME_C, text=[f"{v:.0%}" for v in ck.lgb_acc], textposition="outside")
fig2.add_bar(x=ck.index, y=ck.leader_wins, name="Team ahead wins", marker_color=ui.MARKET_C, text=[f"{v:.0%}" for v in ck.leader_wins], textposition="outside")
fig2.update_layout(height=300, barmode="group", yaxis=dict(range=[0.5, 1.02], tickformat=".0%", gridcolor=ui.GRID_C), margin=dict(l=10, r=10, t=10, b=30),
                   legend=dict(orientation="h", y=1.12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig2, width="stretch")
st.caption("Early in the game the model clearly beats 'whoever leads', because it also knows which team is stronger. "
           "In the last minutes the score says almost everything, so both are about equal. The model's real advantage there is "
           "honest percentages (a 3-point lead with a minute left is likely, not certain).")
