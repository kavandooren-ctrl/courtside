"""Courtside - Tonight's games."""
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
from zoneinfo import ZoneInfo
from courtside import live, ui

ui.page_setup("Tonight")
P = ui.predictor()


@st.cache_data(ttl=1800, show_spinner="Fetching tonight's games, odds and injuries from ESPN...")
def get_slate(date):
    sched = live.scoreboard(date)
    try:
        inj = live.injuries()
    except Exception:
        inj = {}
    g, detail, info = P.slate(date, sched=sched, inj=inj)
    return g, detail, info, inj


st.title("🏀 Courtside")
st.caption("Explainable NBA win probabilities, side by side with the betting market.")
today_et = dt.datetime.now(ZoneInfo("America/New_York")).date()
date = st.date_input("Game day (US date)", today_et)
try:
    g, detail, info, inj = get_slate(pd.Timestamp(date))
except Exception as e:
    st.warning(f"Live data from ESPN is not reachable right now ({type(e).__name__}). "
               "You can still explore every 2025-26 game on the **Game explainer** and **Backtest** pages.")
    st.stop()

st.session_state["slate"] = (str(date), g, detail, inj)
if not len(g):
    st.info("No NBA games on this date. Try another day, or explore the 2025-26 backtest.")
    st.stop()

st.caption(f"History up to {info['history_to']}" + (f", plus {info['topped_up']} recent results from ESPN" if info["topped_up"] else "")
           + ". Injury report: ESPN. Bookmaker line: DraftKings via ESPN.")
cols = st.columns(2)
for i, (_, r) in enumerate(g.sort_values("TIP").iterrows()):
    h, a = r.HOME_TEAM, r.AWAY_TEAM
    p = r.P_MODEL
    fav, pf = (h, p) if p >= .5 else (a, 1 - p)
    sv = P.shap_row(r)
    steps, s0, s1 = ui.waterfall(sv, P.base, top=3)
    tip = pd.Timestamp(r.TIP).tz_convert("Europe/Brussels").strftime("%a %H:%M") if pd.notna(r.TIP) else ""
    mk = r.get("MARKET_PROB", np.nan)
    gap = "" if pd.isna(mk) else f" · market {mk:.0%} {h} ({(p - mk) * 100:+.0f} pts)"
    outs = {t: [n for n, s, _ in inj.get(t, []) if s in ("Out", "Doubtful")] for t in (h, a)}
    with cols[i % 2]:
        st.markdown(f"""<div class="cs-card">
          <div class="cs-muted">{tip} Brussels · {r.DETAIL or ''}</div>
          <div style="display:flex;justify-content:space-between;align-items:baseline">
            <div><span class="cs-away">{ui.name(a)}</span> @ <span class="cs-home">{ui.name(h)}</span></div>
            <div class="cs-big">{fav} {pf:.0%}</div></div>
          <div class="cs-muted">Model {p:.0%} {h}{gap}</div>
          <ul style="margin:.4rem 0 0 1rem;padding:0">{''.join(f"<li>{ui.reason(f, v, r, h, a)}</li>" for f, v in steps if f != 'Other factors')}</ul>
          <div class="cs-muted" style="margin-top:.4rem">Out: {h}: {', '.join(outs[h]) or 'none'} · {a}: {', '.join(outs[a]) or 'none'}</div>
        </div>""", unsafe_allow_html=True)
        if st.button("Explain this game →", key=f"x{r.GAME_ID}"):
            st.session_state["explain"] = ("live", r.GAME_ID)
            st.switch_page("pages/1_Game_explainer.py")
