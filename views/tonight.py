"""Tonight: the arena jumbotron."""
import datetime as dt
import os
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from courtside import live, ui, jumbotron as J, teams as T
from courtside.ingame import add_feats
from courtside.train import ART

ui.page_setup("Tonight", wide=True)
P = ui.predictor()
BRU = ZoneInfo("Europe/Brussels")


@st.cache_resource
def ingame_model():
    b = joblib.load(os.path.join(ART, "ingame_model.joblib")); return b["model"], b["feats"]


@st.cache_data(ttl=1800, show_spinner="Warming up the scoreboard...")
def pregame(date):
    sched = live.scoreboard(date)
    if not len(sched):
        return sched, pd.DataFrame(), pd.DataFrame(), {}, {}
    try:
        inj = live.injuries()
    except Exception:
        inj = {}
    g, detail, _ = P.slate(date, sched=sched, inj=inj)
    return sched, g, detail, inj, team_boards(P.tl, g)


def wl(s):
    return f"{int(s.sum())}-{int(len(s) - s.sum())}"


def team_boards(tl, g):
    """Raw numbers for the side boards: records, streak, head-to-head this season."""
    past = tl[tl.FUTURE == 0].sort_values("DATE")
    fut = tl[tl.FUTURE == 1].set_index(["GAME_ID", "TEAM"])
    out = {}
    for _, r in g.iterrows():
        season = r.SEASON
        for team, opp, home in [(r.HOME_TEAM, r.AWAY_TEAM, 1), (r.AWAY_TEAM, r.HOME_TEAM, 0)]:
            s = past[(past.TEAM == team) & (past.SEASON == season)]
            w = s.WIN.astype(int)
            streak = ""
            if len(w):
                last = w.iloc[-1]; nrun = int((w[::-1] != last).cumsum().eq(0).sum())
                streak = f"{'W' if last else 'L'}{nrun}"
            f = fut.loc[(r.GAME_ID, team)] if (r.GAME_ID, team) in fut.index else {}
            stats = [("Record", wl(w) if len(w) else "0-0"), ("Last 10", wl(w.tail(10)) if len(w) else "-"),
                     ("Home" if home else "Road", wl(s[s.HOME == home].WIN.astype(int))), ("Streak", streak or "-"),
                     ("Elo", f"{f.get('ELO', float('nan')):.0f}"), ("Net rtg L10", f"{f.get('NET10', float('nan')):+.1f}"),
                     ("Rest", f"{f.get('REST', float('nan')):.0f} d")]
            h2h = s[s.O_TEAM == opp].WIN.astype(int)
            out[(r.GAME_ID, team)] = dict(stats=stats, h2h=(int(h2h.sum()), int(len(h2h) - h2h.sum())))
    return out


@st.cache_data(ttl=25, show_spinner=False)
def scores(date):
    return live.scoreboard(date)


def secs_left(period, clock):
    try:
        m, s = str(clock).split(":"); c = int(m) * 60 + float(s)
    except ValueError:
        c = 0.0
    return (4 - period) * 720 + c if period <= 4 else c


def faces(g, sb, inj, boards, detail):
    m, feats = ingame_model()
    sb = sb.set_index("ESPN_ID")
    out = []
    for _, r in g.sort_values("TIP").iterrows():
        h, a = r.HOME_TEAM, r.AWAY_TEAM
        s = sb.loc[r.ESPN_ID] if r.ESPN_ID in sb.index else r
        state = s.get("STATE", "pre")
        p = float(r.P_MODEL)
        status, status_text, clock = "PRE", "", ""
        if state == "in":
            X = pd.DataFrame([{"MARGIN": s.HOME_PTS - s.AWAY_PTS, "SECS_LEFT": secs_left(int(s.PERIOD), s.CLOCK),
                               "HOME_POSS": 0, "PERIOD": int(s.PERIOD), "PRE_LOGIT": np.log(r.P_LOGIT / (1 - r.P_LOGIT))}])
            p = float(m.predict_proba(add_feats(X)[feats])[:, 1][0])
            status, clock = "LIVE", f"Q{int(s.PERIOD)} {s.CLOCK}" if s.PERIOD <= 4 else f"OT {s.CLOCK}"
        elif state == "post":
            right = (r.P_MODEL > .5) == (s.HOME_PTS > s.AWAY_PTS)
            status, status_text = "FINAL", f"FINAL · MODEL {'✓' if right else '✗'}"
        def outs(team):
            d = detail[(detail.GAME_ID == r.GAME_ID) & (detail.TEAM == team) & ~detail.AVAIL] if len(detail) else detail
            names = list(d.assign(W=d.IMPACT.clip(lower=0) * d.AVG_MIN).sort_values("W", ascending=False).PLAYER_NAME) if len(d) else []
            listed = [n for n, st_, _ in inj.get(team, []) if st_ in ("Out", "Doubtful")]
            names += [n for n in listed if n not in names]          # injured players outside the rotation
            return [n.split(" ")[-1] for n in names[:3]], max(0, len(names) - 3)
        ao, am = outs(a); ho, hm = outs(h)
        bh, ba = boards.get((r.GAME_ID, h), {}), boards.get((r.GAME_ID, a), {})
        hw, hl = bh.get("h2h", (0, 0))
        series = f"{h} {hw}-{hl}" if hw + hl else ""
        tip = pd.Timestamp(r.TIP)
        mk = r.get("MARKET_PROB", np.nan)
        out.append(dict(home=h, away=a, home_name=T.FULL_NAMES[h].split(" ")[-1], away_name=T.FULL_NAMES[a].split(" ")[-1],
                        home_c=J.lift(T.COLORS[h][0]), away_c=J.lift(T.COLORS[a][0]),
                        home_c2=J.lift(T.COLORS[h][1]), away_c2=J.lift(T.COLORS[a][1]),
                        home_out=ho, home_more=hm, away_out=ao, away_more=am, series=series,
                        home_stats=bh.get("stats", []), away_stats=ba.get("stats", []),
                        p=p, market=None if pd.isna(mk) else float(mk), edge=None if pd.isna(mk) else round((r.P_MODEL - mk) * 100),
                        status=status, status_text=status_text, clock=clock, label="WIN PROBABILITY",
                        home_pts=int(s.HOME_PTS) if pd.notna(s.get("HOME_PTS")) else 0, away_pts=int(s.AWAY_PTS) if pd.notna(s.get("AWAY_PTS")) else 0,
                        t_bru=tip.tz_convert(BRU).strftime("%a %d %b · %H:%M"),
                        t_loc=tip.tz_convert(T.tz_name(h)).strftime("%a %d %b · %H:%M"), city=T.CITY[h]))
    return out


today = dt.datetime.now(ZoneInfo("America/New_York")).date()
c1, c2 = st.columns([3, 1])
c1.title("Courtside")
date = c2.date_input("US game day", today, label_visibility="collapsed")
try:
    sched, g, detail, inj, boards = pregame(pd.Timestamp(date))
except Exception as e:
    st.error(f"Scoreboard offline: ESPN not reachable ({type(e).__name__}). Replays and backtest still work.")
    st.stop()

if not len(g):
    nxt = None
    for k in range(1, 8):
        try:
            if len(live.scoreboard(pd.Timestamp(date) + pd.Timedelta(days=k))):
                nxt = pd.Timestamp(date) + pd.Timedelta(days=k); break
        except Exception:
            break
    st.markdown(f"### No games on this date{f' · next game day: {nxt:%a %d %b}' if nxt is not None else ''}")
    try:
        ysched, yg, ydet, yinj, yb = pregame(pd.Timestamp(date) - pd.Timedelta(days=1))
        if len(yg):
            st.caption("Last night's results and how the model did:")
            components.html(J.render(faces(yg, ysched, yinj, yb, ydet)), height=680)
    except Exception:
        pass
    st.stop()

st.session_state["slate"] = (str(date), g, detail, inj)


@st.fragment(run_every=30)
def board():
    try:
        sb = scores(pd.Timestamp(date))
    except Exception:
        sb = sched
        st.caption("Live data delayed: showing the last known scores.")
    components.html(J.render(faces(g, sb, inj, boards, detail)), height=680)


board()
cols = st.columns(min(len(g), 6))
for i, (_, r) in enumerate(g.sort_values("TIP").iterrows()):
    if cols[i % len(cols)].button(f"🔍 {r.AWAY_TEAM} @ {r.HOME_TEAM}", key=f"x{r.GAME_ID}", width="stretch"):
        st.session_state["explain"] = ("live", r.GAME_ID)
        st.switch_page("views/explainer.py")
st.caption("Hover the ? icons for what each number means. Side boards appear on wide screens.")
