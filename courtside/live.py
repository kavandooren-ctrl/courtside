"""Live data from ESPN's public JSON API: tonight's schedule + odds, final scores, injury report."""
import re
import requests
import pandas as pd
from . import teams as T

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
UA = {"User-Agent": "Mozilla/5.0 (courtside student project)"}
NAME_TO_ABBR = {v.lower(): k for k, v in T.FULL_NAMES.items()}
NAME_TO_ABBR["los angeles clippers"] = "LAC"


def _get(path, **params):
    r = requests.get(f"{BASE}/{path}", params=params, headers=UA, timeout=20)
    r.raise_for_status()
    return r.json()


def american_to_prob(x):
    try:
        x = float(str(x).replace("+", ""))
    except ValueError:
        return None
    return -x / (-x + 100) if x < 0 else 100 / (x + 100)


def scoreboard(date: pd.Timestamp) -> pd.DataFrame:
    """All games on a US date: teams, status, scores, DraftKings line and moneyline when listed."""
    js = _get("scoreboard", dates=pd.Timestamp(date).strftime("%Y%m%d"))
    rows = []
    for e in js.get("events", []):
        c = e["competitions"][0]
        side = {x["homeAway"]: x for x in c["competitors"]}
        h, a = side["home"], side["away"]
        row = dict(ESPN_ID=e["id"], DATE=pd.Timestamp(date).normalize(), TIP=e.get("date"),
                   HOME_TEAM=T.norm(h["team"]["abbreviation"]), AWAY_TEAM=T.norm(a["team"]["abbreviation"]),
                   HOME_PTS=pd.to_numeric(h.get("score"), errors="coerce"), AWAY_PTS=pd.to_numeric(a.get("score"), errors="coerce"),
                   STATE=e["status"]["type"].get("state"), DETAIL=e["status"]["type"].get("shortDetail"),
                   COMPLETED=bool(e["status"]["type"].get("completed")))
        o = (c.get("odds") or [None])[0]
        if o:
            row["LINE_TEXT"] = o.get("details")
            ml = o.get("moneyline") or {}
            ph = american_to_prob(((ml.get("home") or {}).get("close") or {}).get("odds"))
            pa = american_to_prob(((ml.get("away") or {}).get("close") or {}).get("odds"))
            if ph and pa:
                row["MARKET_PROB"] = ph / (ph + pa)
            m = re.match(r"([A-Z]+)\s+(-?[\d.]+)", str(o.get("details") or ""))
            if m:
                fav, pts = T.norm(m.group(1)), float(m.group(2))
                row["HOME_LINE"] = pts if fav == row["HOME_TEAM"] else -pts
        rows.append(row)
    return pd.DataFrame(rows)


def injuries() -> dict:
    """{team abbr: [(player name, status, short comment), ...]} for Out / Doubtful / Questionable / Day-To-Day."""
    js = _get("injuries")
    out = {}
    for t in js.get("injuries", []):
        abbr = NAME_TO_ABBR.get(str(t.get("displayName", "")).lower())
        if not abbr:
            continue
        for i in t.get("injuries", []):
            out.setdefault(abbr, []).append(((i.get("athlete") or {}).get("displayName", "?"), i.get("status", ""),
                                             i.get("shortComment", "")))
    return out


def outs_from_injuries(inj: dict, include=("Out", "Doubtful")) -> dict:
    return {t: {n for n, s, _ in v if s in include} for t, v in inj.items()}


def final_scores(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for d in pd.date_range(start, end):
        try:
            sb = scoreboard(d)
        except Exception:
            continue
        if len(sb):
            frames.append(sb[sb.COMPLETED])
    return pd.concat(frames) if frames else pd.DataFrame()
