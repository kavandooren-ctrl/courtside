"""In-game win probability from play-by-play.

State at any moment: score margin (home - away), seconds left, possession, and the PRE-GAME probability from
the main model (so a strong favourite trailing by 5 early is still favoured). LightGBM with monotone constraints
(more lead -> higher probability; stronger pre-game -> higher probability).

python -m courtside.ingame   -> artifacts/ingame_model.joblib, ingame_metrics.json, ingame_test_states.parquet
"""
import glob, json, os
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss
from .train import ART, DATA, LGB_PARAMS, logit_model, TRAIN, VAL
from . import features as F

FEATS = ["MARGIN", "SECS_LEFT", "LOG_SECS", "MARGIN_PER_SQRT", "PRE_LOGIT", "PRE_X_TIME", "HOME_POSS", "PERIOD"]
LABELS = {"MARGIN": "Current score margin", "SECS_LEFT": "Time left", "LOG_SECS": "Time left (log)",
          "MARGIN_PER_SQRT": "Lead relative to time left", "PRE_LOGIT": "Pre-game team strength",
          "PRE_X_TIME": "Pre-game strength still to play out", "HOME_POSS": "Who has the ball", "PERIOD": "Quarter"}


def clock_s(c):
    try:
        m = str(c)[2:].split("M"); return int(m[0]) * 60 + float(m[1].rstrip("S"))
    except Exception:
        return np.nan


def states(pbp: pd.DataFrame, home_ids: dict) -> pd.DataFrame:
    d = pbp[["gameId", "period", "clock", "scoreHome", "scoreAway", "possession", "actionType", "description",
             "teamTricode", "orderNumber"]].copy()
    d["GAME_ID"] = d.gameId.astype(int).astype(str).str.zfill(10)
    d = d.sort_values(["GAME_ID", "orderNumber"])
    d["SEC_IN_P"] = d.clock.map(clock_s)
    d["SECS_LEFT"] = np.where(d.period <= 4, (4 - d.period) * 720 + d.SEC_IN_P, d.SEC_IN_P)
    d[["scoreHome", "scoreAway"]] = d.groupby("GAME_ID")[["scoreHome", "scoreAway"]].ffill().fillna(0)
    d["MARGIN"] = d.scoreHome - d.scoreAway
    hid = d.GAME_ID.map(home_ids)
    d["HOME_POSS"] = np.where(d.possession == hid, 1, np.where(d.possession.fillna(0) == 0, 0, -1))
    d["PERIOD"] = d.period
    return d.dropna(subset=["SECS_LEFT"])


def add_feats(d):
    d["LOG_SECS"] = np.log1p(d.SECS_LEFT)
    d["MARGIN_PER_SQRT"] = d.MARGIN / np.sqrt(d.SECS_LEFT + 30)
    d["PRE_X_TIME"] = d.PRE_LOGIT * d.SECS_LEFT / 2880
    return d


def pregame_oof(games: pd.DataFrame, feats: list) -> pd.Series:
    """Out-of-sample pre-game probability for each game: model trained only on earlier seasons."""
    out = pd.Series(index=games.GAME_ID, dtype=float)
    for s in ["2022-23", "2023-24", "2024-25", "2025-26"]:
        tr = games[games.SEASON < s]; te = games[games.SEASON == s]
        m = logit_model(0.1).fit(tr[feats], tr.HOME_WIN)
        out.loc[te.GAME_ID] = m.predict_proba(te[feats])[:, 1]
    return out


def main():
    meta = json.load(open(os.path.join(ART, "meta.json")))
    games = pd.read_parquet(os.path.join(ART, "all_games_features.parquet"))
    pre = pregame_oof(games, meta["features"])
    kt = pd.read_csv(os.path.join(DATA, "kaggle_team.csv.gz"), usecols=["gameId", "teamId", "home", "win"])
    kt["GAME_ID"] = kt.gameId.astype(int).astype(str).str.zfill(10)
    home_ids = kt[kt.home == 1].set_index("GAME_ID").teamId.to_dict()
    home_win = kt[kt.home == 1].set_index("GAME_ID").win.to_dict()
    frames = []
    for f in sorted(glob.glob(os.path.join(DATA, "kaggle_pbp_*.parquet"))):
        p = pd.read_parquet(f, columns=["gameId", "period", "clock", "scoreHome", "scoreAway", "possession", "actionType",
                                        "description", "teamTricode", "orderNumber"])
        s = states(p, home_ids); s["SEASON"] = os.path.basename(f)[11:18]
        frames.append(s)
    d = pd.concat(frames, ignore_index=True)
    d["HOME_WIN"] = d.GAME_ID.map(home_win)
    d["PRE_P"] = d.GAME_ID.map(pre)
    d = d.dropna(subset=["HOME_WIN", "PRE_P"])
    d["PRE_LOGIT"] = np.log(d.PRE_P / (1 - d.PRE_P))
    d = add_feats(d)
    print(f"{len(d):,} game states from {d.GAME_ID.nunique():,} games")
    tr = d[d.SEASON.isin(["2022-23", "2023-24"])]; va = d[d.SEASON == "2024-25"]; te = d[d.SEASON == "2025-26"]
    tr_s = tr.groupby("GAME_ID", group_keys=False).apply(lambda x: x.iloc[::3])     # thin correlated rows
    mono = [1 if f in ("MARGIN", "MARGIN_PER_SQRT", "PRE_LOGIT", "PRE_X_TIME") else 0 for f in FEATS]
    m = lgb.LGBMClassifier(**dict(LGB_PARAMS, num_leaves=15, min_child_samples=200, monotone_constraints=mono))
    m.fit(tr_s[FEATS], tr_s.HOME_WIN, eval_set=[(va[FEATS], va.HOME_WIN)], callbacks=[lgb.early_stopping(100, verbose=False)])
    base = LogisticRegression(max_iter=1000).fit(tr_s[["MARGIN_PER_SQRT", "PRE_X_TIME"]], tr_s.HOME_WIN)
    res = {}
    for q, lo, hi in [("Start of Q2", 2100, 2160), ("Halftime", 1440, 1450), ("Start of Q4", 700, 720), ("5 min left", 290, 300),
                      ("1 min left", 55, 60)]:
        snap = te[(te.SECS_LEFT >= lo) & (te.SECS_LEFT <= hi) & (te.PERIOD <= 4)].groupby("GAME_ID").first()
        y = snap.HOME_WIN.values
        pm = m.predict_proba(snap[FEATS])[:, 1]; pb = base.predict_proba(snap[["MARGIN_PER_SQRT", "PRE_X_TIME"]])[:, 1]
        res[q] = {"games": int(len(y)), "lgb_logloss": log_loss(y, pm), "logit_logloss": log_loss(y, pb),
                  "lgb_acc": float(((pm > .5) == y).mean()), "leader_wins": float(((snap.MARGIN > 0) == (y == 1))[snap.MARGIN != 0].mean())}
    print(pd.DataFrame(res).T.round(3).to_string())
    joblib.dump({"model": m, "feats": FEATS}, os.path.join(ART, "ingame_model.joblib"))
    keep = te[["GAME_ID", "PERIOD", "clock", "SECS_LEFT", "scoreHome", "scoreAway", "MARGIN", "HOME_POSS", "PRE_P",
               "PRE_LOGIT", "actionType", "description", "teamTricode"] + [f for f in FEATS if f not in ("MARGIN", "SECS_LEFT", "HOME_POSS", "PERIOD", "PRE_LOGIT")]].copy()
    keep["WP"] = m.predict_proba(te[FEATS])[:, 1]
    keep.to_parquet(os.path.join(ART, "ingame_test_states.parquet"), compression="zstd")
    json.dump({"checkpoints": res, "n_states": int(len(d)), "trees": int(m.best_iteration_ or 0)},
              open(os.path.join(ART, "ingame_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
