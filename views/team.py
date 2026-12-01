import numpy as np
import pandas as pd
import streamlit as st
from courtside import ui, teams as T
from courtside.train import ART

ui.page_setup("Team season")
P = ui.predictor()


@st.cache_data
def season_games():
    g = pd.read_parquet(f"{ART}/all_games_features.parquet")
    g = g[g.SEASON >= "2025-26"].copy()
    g = P.score(g, test=True)                     # model trained only up to 2024-25: honest for every game listed
    return g


@st.cache_data
def replay_ids():
    return set(pd.read_parquet(f"{ART}/ingame_test_states.parquet", columns=["GAME_ID"]).GAME_ID)


g = season_games(); rids = replay_ids()
st.title("Team season")
team = st.selectbox("Team", sorted(T.TEAMS), format_func=lambda t: f"{t} · {T.FULL_NAMES[t]}",
                    index=sorted(T.TEAMS).index(st.session_state.get("team", "DEN")))
st.session_state["team"] = team
s = g[(g.HOME_TEAM == team) | (g.AWAY_TEAM == team)].sort_values("DATE", ascending=False).copy()
home = s.HOME_TEAM == team
s["Opp"] = np.where(home, "vs " + s.AWAY_TEAM, "@ " + s.HOME_TEAM)
s["Team pts"] = np.where(home, s.HOME_PTS, s.AWAY_PTS).astype(int)
s["Opp pts"] = np.where(home, s.AWAY_PTS, s.HOME_PTS).astype(int)
s["W/L"] = np.where(s["Team pts"] > s["Opp pts"], "W", "L")
s["Model win %"] = np.where(home, s.P_MODEL, 1 - s.P_MODEL)
s["Market win %"] = np.where(home, s.MARKET_PROB, 1 - s.MARKET_PROB)
s["Model right"] = np.where((s["Model win %"] > .5) == (s["W/L"] == "W"), "✓", "✗")
s["Replay"] = np.where(s.GAME_ID.isin(rids), "⏱️", "")

c = st.columns(4)
for col, (lab, sub) in zip(c, [("2025-26", s[s.SEASON == "2025-26"]), ("2026-27", s[s.SEASON == "2026-27"])]):
    if len(sub):
        col.metric(f"{lab} record", f"{(sub['W/L'] == 'W').sum()}-{(sub['W/L'] == 'L').sum()}",
                   help="Wins-losses, regular season and playoffs")
        c[2 if lab == "2025-26" else 3].metric(f"Model right {lab}", f"{(sub['Model right'] == '✓').mean():.0%}",
                                               help="Share of this team's games where the pre-game favourite won")
view = pd.DataFrame({"Date": s.DATE.dt.date, "Season": s.SEASON, "Game": s.Opp, "Result": s["W/L"] + " " + s["Team pts"].astype(str) + "-" + s["Opp pts"].astype(str),
                     "Model win %": s["Model win %"], "Market win %": s["Market win %"], "Right?": s["Model right"], "Replay": s.Replay})
ev = st.dataframe(view, hide_index=True, width="stretch", height=520, on_select="rerun", selection_mode="single-row",
                  column_config={"Model win %": st.column_config.ProgressColumn("Model win %", format="percent", min_value=0, max_value=1),
                                 "Market win %": st.column_config.NumberColumn("Market win %", format="percent")})
st.caption("Click a row with ⏱️ to open its play-by-play replay. Win % = chance for the selected team before tip-off.")
if ev.selection.rows:
    gid = s.iloc[ev.selection.rows[0]].GAME_ID
    if gid in rids:
        st.session_state["replay"] = gid
        st.switch_page("views/ingame.py")
    else:
        st.info("No play-by-play for this game yet (available up to 19 April 2026).")
