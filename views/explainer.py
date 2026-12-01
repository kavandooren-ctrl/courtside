import numpy as np
import pandas as pd
import streamlit as st
from courtside import ui
from courtside.predict import waterfall

ui.page_setup("Game explainer")
P = ui.predictor()
tg, tsv = ui.test_games()
st.title("Game explainer")
st.caption("Why does the model give this probability? Each bar is one reason, measured in percentage points (SHAP values).")

sources = ["2025-26 season (backtest)"]
slate = st.session_state.get("slate")
if slate is not None and len(slate[1]):
    sources.insert(0, f"Live: {slate[0]}")
pick = st.session_state.pop("explain", None)
src = st.radio("Games from", sources, horizontal=True, index=0)

if src.startswith("Live"):
    _, g, detail, inj = slate
    labels = {r.GAME_ID: f"{r.AWAY_TEAM} @ {r.HOME_TEAM}" for _, r in g.iterrows()}
    ids = list(labels)
    gid = st.selectbox("Game", ids, format_func=labels.get, index=ids.index(pick[1]) if pick and pick[1] in ids else 0)
    row = g.set_index("GAME_ID").loc[gid].copy()
    live_mode = True
else:
    team = st.selectbox("Team", sorted(set(tg.HOME_TEAM)), index=sorted(set(tg.HOME_TEAM)).index("BOS"))
    sub = tg[(tg.HOME_TEAM == team) | (tg.AWAY_TEAM == team)].sort_values("DATE")
    labels = {r.GAME_ID: f"{r.DATE:%d %b %Y} · {r.AWAY_TEAM} {r.AWAY_PTS:.0f} @ {r.HOME_TEAM} {r.HOME_PTS:.0f}" for _, r in sub.iterrows()}
    gid = st.selectbox("Game", list(labels), format_func=labels.get, index=len(labels) - 1)
    row = tg.set_index("GAME_ID").loc[gid].copy()
    live_mode = False

h, a = row.HOME_TEAM, row.AWAY_TEAM

# ---------------- What-if controls
with st.expander("🔧 What if...? Change the situation and watch the probability move", expanded=False):
    c1, c2 = st.columns(2)
    rest_h = c1.slider(f"{h} rest days", 0, 4, int(min(4, row.get("H_REST", 1) if pd.notna(row.get("H_REST", np.nan)) else 1)))
    rest_a = c2.slider(f"{a} rest days", 0, 4, int(min(4, row.get("A_REST", 1) if pd.notna(row.get("A_REST", np.nan)) else 1)))
    outs = {}
    if live_mode and len(detail):
        for c, t in ((c1, h), (c2, a)):
            d = detail[(detail.GAME_ID == gid) & (detail.TEAM == t)]
            if len(d):
                default = d.loc[~d.AVAIL, "PLAYER_NAME"].tolist()
                outs[t] = c.multiselect(f"{t} players out", d.PLAYER_NAME.tolist(), default=default)
    elif not live_mode:
        st.caption("Player toggles are available for live games; for past games you can change rest days.")

wi = row.copy()
if "H_REST" in row:
    wi["H_REST"], wi["A_REST"] = rest_h, rest_a
    wi["D_REST"] = rest_h - rest_a
    wi["D_B2B"] = int(rest_h == 0) - int(rest_a == 0)
if outs:
    for t, pre in ((h, "H_"), (a, "A_")):
        d = detail[(detail.GAME_ID == gid) & (detail.TEAM == t)].copy()
        if not len(d):
            continue
        d["AVAIL"] = ~d.PLAYER_NAME.isin(outs.get(t, []))
        wi[pre + "MISSMIN"] = d.loc[~d.AVAIL, "AVG_MIN"].sum() / 240
        wi[pre + "ROSTER"] = (d.loc[d.AVAIL, "IMPACT"] * d.loc[d.AVAIL, "AVG_MIN"] / 48).sum()
        wi[pre + "MISSIMPACT"] = (d.loc[~d.AVAIL, "IMPACT"].clip(lower=0) * d.loc[~d.AVAIL, "AVG_MIN"] / 48).sum()
    for f in ("MISSMIN", "ROSTER", "MISSIMPACT"):
        if "H_" + f in wi:
            wi["D_" + f] = wi["H_" + f] - wi["A_" + f]

changed = any(not (pd.isna(wi.get(f)) and pd.isna(row.get(f))) and wi.get(f) != row.get(f) for f in P.feats)
scored = P.score(pd.DataFrame([wi]), test=not live_mode)
p_model, p_logit = float(scored.P_MODEL.iloc[0]), float(scored.P_LOGIT.iloc[0])
if not live_mode and not changed and gid in tsv.index:
    sv = tsv.loc[gid]                       # stored SHAP from the backtest model (trained without this season)
    p_model, p_logit = float(row.P_MODEL), float(row.P_LOGIT)
    base = ui.meta()["shap_base_logodds"]
else:
    sv = P.shap_row(wi, test=not live_mode); base = P.base_test if not live_mode else P.base
steps, s0, s1 = waterfall(sv, base, top=8)

st.subheader(f"{ui.name(a)} @ {ui.name(h)}")
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Model: {h} wins", f"{p_model:.0%}", None if not changed else f"{(p_model - float(row.get('P_MODEL', p_model))) * 100:+.1f} pts vs actual situation")
m2.metric("Logistic regression", f"{p_logit:.0%}")
mk = row.get("MARKET_PROB", np.nan)
m3.metric("Bookmakers", "n/a" if pd.isna(mk) else f"{mk:.0%}", None if pd.isna(mk) else f"model {(p_model - mk) * 100:+.0f} pts")
if not live_mode:
    won = h if row.HOME_WIN == 1 else a
    m4.metric("Result", f"{won} won", f"{row.AWAY_PTS:.0f}-{row.HOME_PTS:.0f}", delta_color="off")

left, right = st.columns([3, 2])
left.plotly_chart(ui.waterfall_fig(steps, s0, s1, h, a), use_container_width=True)
with right:
    st.markdown("**In plain English**")
    for f, v in steps:
        st.markdown(f"- {ui.reason(f, v, wi, h, a)}")
    st.plotly_chart(ui.prob_bar(p_model, p_logit, mk, h, a), use_container_width=True)

with st.expander("All features for this game (home minus away)"):
    t = pd.DataFrame({"Feature": [ui.label(f) for f in P.feats], "Value": [wi.get(f) for f in P.feats],
                      "SHAP (log-odds)": [sv.get(f) for f in P.feats]}).sort_values("SHAP (log-odds)", key=abs, ascending=False)
    st.dataframe(t, hide_index=True, use_container_width=True)
