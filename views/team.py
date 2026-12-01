import numpy as np
import pandas as pd
import streamlit as st
from courtside import ui, teams as T
from courtside.train import ART

ui.page_setup("Team records")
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
st.title("Team records")
c0, c1, c2 = st.columns([2, 2, 2])
team = c0.selectbox("Team", sorted(T.TEAMS), format_func=lambda t: f"{t} · {T.FULL_NAMES[t]}",
                    index=sorted(T.TEAMS).index(st.session_state.get("team", "DEN")))
st.session_state["team"] = team
seasons = c1.multiselect("Season", ["2025-26", "2026-27"], default=["2025-26", "2026-27"])
TYPES = {"Regular Season": "Regular season", "PlayIn": "Play-in", "Playoffs": "Playoffs"}
types = c2.multiselect("Games", list(TYPES), default=list(TYPES), format_func=TYPES.get)
s = g[((g.HOME_TEAM == team) | (g.AWAY_TEAM == team)) & g.SEASON.isin(seasons) & g.SEASON_TYPE.isin(types)]
s = s.sort_values("DATE", ascending=False).copy()
if not len(s):
    st.info("No games for this selection."); st.stop()
home = s.HOME_TEAM == team
s["Opp"] = np.where(home, "vs " + s.AWAY_TEAM, "@ " + s.HOME_TEAM)
s["TP"] = np.where(home, s.HOME_PTS, s.AWAY_PTS).astype(int)
s["OP"] = np.where(home, s.AWAY_PTS, s.HOME_PTS).astype(int)
s["WIN"] = s.TP > s.OP
s["PM"] = np.where(home, s.P_MODEL, 1 - s.P_MODEL)
s["PK"] = np.where(home, s.MARKET_PROB, 1 - s.MARKET_PROB)
s["RIGHT"] = (s.PM > .5) == s.WIN
mk = s.dropna(subset=["PK"])
ui.leds([(f"{s.WIN.sum()}-{(~s.WIN).sum()}", "record", None, "Wins-losses in the selected games."), (f"{s.RIGHT.mean():.0%}", "model right (pre-game)", ui.HOME_C, "Share of the selected games where the model's pre-game favourite won."),
         (f"{((mk.PK > .5) == mk.WIN).mean():.0%}" if len(mk) else "-", "bookmakers right", ui.MARKET_C, "Same for the bookmakers' favourite (only games with odds in our data)."), (f"{len(s)}", "games")])
TH = {"Date": "", "Game": "vs = home game, @ = away game", "Result": "W/L and final score, this team first",
      "Model win % (pre-game)": "Our model's chance for this team BEFORE tip-off. The model never saw these games while training.",
      "Bookmakers": "The betting market's chance for this team before tip-off.", "Replay": "Open the play-by-play win-probability replay (available up to 19 Apr 2026)."}
rows = []
for _, r in s.iterrows():
    bg = "rgba(46,160,67,.16)" if r.RIGHT else "rgba(218,54,51,.16)"
    rp = f"<a href='ingame?game={r.GAME_ID}' target='_self'>▶ replay</a>" if r.GAME_ID in rids else ""
    pk = "" if pd.isna(r.PK) else f"{r.PK:.0%}"
    rows.append(f"<tr style='background:{bg}'><td>{r.DATE:%d %b %Y}</td><td>{r.Opp}</td><td>{'W' if r.WIN else 'L'} {r.TP}-{r.OP}</td>"
                f"<td><div class='pb'><span style='width:{r.PM * 100:.0f}%'></span></div>{r.PM:.0%}</td><td>{pk}</td><td>{rp}</td></tr>")
head = "".join(f"<th>{k}{' <span class=q title=\"' + v + '\">?</span>' if v else ''}</th>" for k, v in TH.items())
st.markdown(f"""<style>.tt{{width:100%;border-collapse:collapse;font-size:.95rem}} .tt th{{color:#ffcc33;text-align:left;padding:8px;
 font-family:Oswald;text-transform:uppercase;letter-spacing:1px;border-bottom:2px solid #ffb000;position:sticky;top:0;background:#0b0d14}}
 .tt td{{padding:6px 8px;border-bottom:1px solid rgba(255,255,255,.06)}} .tt a{{color:#ffb000;text-decoration:none}}
 .pb{{display:inline-block;width:80px;height:8px;background:#222;border-radius:4px;margin-right:8px;vertical-align:middle}}
 .pb span{{display:block;height:8px;background:{ui.HOME_C};border-radius:4px}}
 .q{{display:inline-block;width:15px;height:15px;line-height:14px;border:1px solid #888;border-radius:50%;font-size:10px;text-align:center;color:#aaa;cursor:help}}
 .wrap{{max-height:560px;overflow:auto}}</style>
<div class='wrap'><table class='tt'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>""", unsafe_allow_html=True)
st.caption("Green row: the model's pre-game favourite won. Red: it lost.")
