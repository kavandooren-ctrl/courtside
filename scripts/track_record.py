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
COLS = ["DATE", "ESPN_ID", "AWAY_TEAM", "HOME_TEAM", "P_MODEL", "P_LOGIT", "MARKET_PROB", "LOGGED_AT",
        "AWAY_PTS", "HOME_PTS", "HOME_WIN"]


def main():
    rec = pd.read_csv(PATH, dtype={"ESPN_ID": str}) if os.path.exists(PATH) else pd.DataFrame(columns=COLS)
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
        g = g.assign(ESPN_ID=g.ESPN_ID.astype(str), DATE=today.date().isoformat(),
                     LOGGED_AT=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"))
        # games not tipped off yet: replace any earlier log with the latest pre-game numbers
        rec = rec[~rec.ESPN_ID.isin(set(g.ESPN_ID))]
        new = g.reindex(columns=COLS)
        rec = pd.concat([rec, new], ignore_index=True) if len(rec) else new
    rec = rec.reindex(columns=COLS)
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    rec.to_csv(PATH, index=False, float_format="%.4f")
    print(f"{len(rec)} games logged, {rec.HOME_WIN.notna().sum()} with results")


if __name__ == "__main__":
    main()
