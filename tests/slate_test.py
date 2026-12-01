import sys, time; sys.path.insert(0, ".")
import pandas as pd
from courtside.predict import Predictor
t = time.time(); P = Predictor(); print("load", round(time.time() - t, 1))
sched = pd.DataFrame([dict(ESPN_ID="1", DATE=pd.Timestamp("2026-11-30"), TIP="2026-12-01T00:00Z", HOME_TEAM="CHA", AWAY_TEAM="WAS",
                           STATE="pre", DETAIL="7:00 PM", COMPLETED=False, LINE_TEXT="CHA -3.5", HOME_LINE=-3.5, MARKET_PROB=0.62),
                      dict(ESPN_ID="2", DATE=pd.Timestamp("2026-11-30"), TIP="2026-12-01T01:00Z", HOME_TEAM="HOU", AWAY_TEAM="LAL",
                           STATE="pre", DETAIL="8:00 PM", COMPLETED=False, LINE_TEXT="HOU -5.5", HOME_LINE=-5.5, MARKET_PROB=0.67)])
inj = {"LAL": [("LeBron James", "Out", "rest")]}
t = time.time()
P.topup = staticmethod(lambda tg, s, e: (tg, 0))
g, det, info = P.slate("2026-11-30", sched=sched, inj=inj)
print("slate", round(time.time() - t, 1), info)
print(g[["HOME_TEAM", "AWAY_TEAM", "P_MODEL", "P_LOGIT", "MARKET_PROB", "D_ELO", "D_MISSMIN", "D_REST", "H_GP" if "H_GP" in g else "GAMENUM"]])
print(det[det.TEAM == "LAL"])
