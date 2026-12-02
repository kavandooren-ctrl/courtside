"""Daily live track record: log tonight's pre-game predictions, then fill in yesterday's results.

Runs in a GitHub Action (ESPN is reachable there) and commits data/track_record.csv.
Usage: python -m scripts.track_record   (or python scripts/track_record.py)
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from courtside import live
from courtside.predict import Predictor

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "track_record.csv")
COLS = ["DATE", "ESPN_ID", "AWAY_TEAM", "HOME_TEAM", "TIP", "P_MODEL", "P_LOGIT", "MARKET_PROB", "OUT_EARLY", "LOGGED_AT",
        "P_MODEL_LATE", "P_LOGIT_LATE", "MARKET_LATE", "OUT_LATE", "STARTERS", "MIN_BEFORE_TIP", "LATE_AT",
        "AWAY_PTS", "HOME_PTS", "HOME_WIN"]
PROBE = os.path.join(os.path.dirname(PATH), "lineup_probe.jsonl")


def outs_text(outs, teams):
    return "; ".join(f"{t}: {', '.join(sorted(outs.get(t, [])))}" for t in teams if outs.get(t))


def load():
    if not os.path.exists(PATH):
        return pd.DataFrame(columns=COLS)
    txt = ["DATE", "ESPN_ID", "TIP", "OUT_EARLY", "OUT_LATE", "STARTERS", "LATE_AT", "LOGGED_AT"]
    rec = pd.read_csv(PATH, dtype={c: str for c in txt}).reindex(columns=COLS)
    rec[txt] = rec[txt].astype(object)
    return rec


def save(rec):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    rec.reindex(columns=COLS).to_csv(PATH, index=False, float_format="%.4f")


def late(window_min=350, lead_min=5, poll_s=90):
    """Stay alive for up to `window_min` minutes; ~`lead_min` minutes before each tip-off, re-predict that game
    with the freshest injury report and, if ESPN has published it, the starting five."""
    import json, subprocess, time
    P = Predictor()
    t_end = time.time() + window_min * 60
    while time.time() < t_end:
        now = pd.Timestamp.now(tz="UTC")
        day = now.tz_convert("America/New_York").tz_localize(None).normalize()
        sched = pd.concat([live.scoreboard(day - pd.Timedelta(days=1)), live.scoreboard(day)], ignore_index=True)
        if not len(sched):
            break
        sched["ESPN_ID"] = sched.ESPN_ID.astype(str); sched = sched.drop_duplicates("ESPN_ID", keep="last")
        sched["TIP_TS"] = pd.to_datetime(sched.TIP, utc=True)
        rec = load()
        done = set(rec.loc[rec.P_MODEL_LATE.notna(), "ESPN_ID"])
        todo = sched[(sched.STATE == "pre") & ~sched.ESPN_ID.isin(done)]
        if not len(todo):
            break                                            # every remaining game has tipped or is logged
        if todo.TIP_TS.min() - pd.Timedelta(minutes=lead_min) > now + pd.Timedelta(seconds=t_end - time.time()):
            print("next tip-off is beyond this run's window: a later run will take it"); break
        due = todo[todo.TIP_TS - now <= pd.Timedelta(minutes=lead_min)]
        if not len(due):
            nxt = (todo.TIP_TS.min() - now - pd.Timedelta(minutes=lead_min)).total_seconds()
            time.sleep(max(30, min(poll_s, nxt)) if nxt < poll_s * 2 else min(nxt, t_end - time.time()))
            continue
        try:
            inj = live.injuries()
        except Exception:
            inj = {}
        outs = live.outs_from_injuries(inj)
        for _, s in due.iterrows():
            try:
                five, probe = live.starters(s.ESPN_ID)
            except Exception as e:
                five, probe = {}, {"error": type(e).__name__}
            o = {k: set(v) for k, v in outs.items()}
            for team, names in five.items():                   # a listed starter is playing, whatever the report said
                o[team] = o.get(team, set()) - set(names)
            g, _, _ = P.slate(s.DATE, sched=sched[sched.ESPN_ID == s.ESPN_ID].drop(columns=["TIP_TS"]), outs_override=o)
            if not len(g):
                continue
            r = g.iloc[0]
            rec = load()
            if s.ESPN_ID not in set(rec.ESPN_ID):               # game missed by the early run: add it
                rec = pd.concat([rec, pd.DataFrame([{"DATE": pd.Timestamp(s.DATE).date().isoformat(), "ESPN_ID": s.ESPN_ID,
                                                     "AWAY_TEAM": s.AWAY_TEAM, "HOME_TEAM": s.HOME_TEAM}])], ignore_index=True)
            i = rec.index[rec.ESPN_ID == s.ESPN_ID][0]
            rec.loc[i, ["TIP", "P_MODEL_LATE", "P_LOGIT_LATE", "MARKET_LATE", "OUT_LATE", "STARTERS", "MIN_BEFORE_TIP", "LATE_AT"]] = [
                s.TIP, r.P_MODEL, r.P_LOGIT, r.get("MARKET_PROB"), outs_text(o, (s.AWAY_TEAM, s.HOME_TEAM)),
                "; ".join(f"{k}: {', '.join(v)}" for k, v in five.items()), round((s.TIP_TS - pd.Timestamp.now(tz="UTC")).total_seconds() / 60, 1),
                pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")]
            save(rec)
            with open(PROBE, "a") as f:
                f.write(json.dumps({"game": s.ESPN_ID, "at": str(pd.Timestamp.now(tz="UTC")), **probe}) + "\n")
            print(f"late {s.AWAY_TEAM}@{s.HOME_TEAM}: early {rec.loc[i, 'P_MODEL']} -> late {r.P_MODEL:.3f}, starters {probe.get('starters')}")
        if os.environ.get("GITHUB_ACTIONS"):                    # commit after every batch so nothing is lost
            subprocess.run("git add data && (git diff --cached --quiet || (git commit -qm 'Late snapshot' && "
                           "for i in 1 2 3; do git pull -q --rebase && git push -q && break; sleep 5; done))", shell=True)


def main():
    rec = load()
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()

    # 1) results for logged games still open (last 10 days)
    open_ = rec[rec.HOME_WIN.isna()]
    for d in sorted(set(pd.to_datetime(open_.DATE))):
        if d < today - pd.Timedelta(days=10) or d > today:
            continue
        sb = live.scoreboard(d)
        sb = sb[sb.COMPLETED].assign(ESPN_ID=lambda x: x.ESPN_ID.astype(str)).set_index("ESPN_ID") if len(sb) else sb
        for i in rec.index[rec.HOME_WIN.isna() & (pd.to_datetime(rec.DATE) == d)]:
            gid = rec.at[i, "ESPN_ID"]
            if gid in getattr(sb, "index", []):
                r = sb.loc[gid]
                rec.loc[i, ["AWAY_PTS", "HOME_PTS", "HOME_WIN"]] = [r.AWAY_PTS, r.HOME_PTS, int(r.HOME_PTS > r.AWAY_PTS)]

    # 2) tonight's games that have not tipped off yet
    sched = live.scoreboard(today)
    if len(sched):
        sched = sched[sched.STATE == "pre"]
    if len(sched):
        try:
            inj = live.injuries()
        except Exception:
            inj = {}
        g, _, _ = Predictor().slate(today, sched=sched, inj=inj)
        outs = live.outs_from_injuries(inj)
        g = g.assign(ESPN_ID=g.ESPN_ID.astype(str), DATE=today.date().isoformat(),
                     LOGGED_AT=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
                     OUT_EARLY=[outs_text(outs, (r.AWAY_TEAM, r.HOME_TEAM)) for _, r in g.iterrows()])
        # games not tipped off yet: refresh the early numbers, keep any late snapshot already taken
        early = ["P_MODEL", "P_LOGIT", "MARKET_PROB", "OUT_EARLY", "LOGGED_AT", "TIP"]
        g = g.reindex(columns=COLS).set_index("ESPN_ID")
        rec = rec.set_index("ESPN_ID")
        new = g.loc[~g.index.isin(rec.index)]
        both = g.index.intersection(rec.index)
        rec.loc[both, early] = g.loc[both, early]
        rec = pd.concat([rec, new]).reset_index()
    save(rec)
    print(f"{len(rec)} games logged, {rec.HOME_WIN.notna().sum()} with results")


if __name__ == "__main__":
    late() if "--late" in sys.argv else main()
