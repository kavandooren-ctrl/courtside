import sys, time; sys.path.insert(0, ".")
import pandas as pd
from tests.fake_data import make
from courtside.features import build_features, FEATURES
tg, pg, sz = make()
fut = pd.DataFrame([dict(DATE="2025-04-10", GAME_ID="X1", HOME_TEAM="BOS", AWAY_TEAM="LAL", SEASON="2024-25")])
t = time.time()
g, det, tl = build_features(tg, pg, sz, future=fut, outs={"LAL": {"Player LAL0"}})
print("secs", round(time.time() - t, 1), g.shape)
print(g[FEATURES].isna().mean().round(2).sort_values().tail(8))
print(g[FEATURES].describe().T[["mean", "std", "min", "max"]].round(2).to_string())
print(g[g.FUTURE == 1][["GAME_ID", "HOME_TEAM", "AWAY_TEAM", "D_ELO", "D_MISSMIN", "D_REST"]])
print(det.head(12))
