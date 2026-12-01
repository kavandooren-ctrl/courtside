"""Live predictions + explanations used by the app."""
import json, os
import joblib
import numpy as np
import pandas as pd
import shap
from . import features as F
from . import live
from .train import ART, DATA, load_sources

LIVE_SEASON = "2026-27"
WINDOW_START = "2025-10-01"          # live feature build uses one previous season + current (fast)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Predictor:
    def __init__(self):
        b = joblib.load(os.path.join(ART, "models.joblib"))
        self.gbm, self.logit, self.feats = b["gbm"], b["logit"], b["features"]
        self.gbm_test, self.logit_test = b.get("gbm_test", self.gbm), b.get("logit_test", self.logit)
        self.meta = json.load(open(os.path.join(ART, "meta.json")))
        self.expl = shap.TreeExplainer(self.gbm)
        self.expl_test = shap.TreeExplainer(self.gbm_test)
        self.base = float(np.atleast_1d(self.expl.expected_value)[-1])
        self.base_test = float(np.atleast_1d(self.expl_test.expected_value)[-1])

    # ------------------------------------------------------------ history + live top-up
    def history(self):
        odds, tg, pg, sz, src = load_sources()
        cache = os.path.join(ART, f"elo_state_{WINDOW_START}.json")
        self.elo_init = json.load(open(cache)) if os.path.exists(cache) else F.elo_state_before(tg, WINDOW_START)
        tg = tg[pd.to_datetime(tg.GAME_DATE) >= WINDOW_START].copy()
        if pg is not None:
            pg = pg[pd.to_datetime(pg.GAME_DATE) >= WINDOW_START].copy()
        return tg, pg, sz

    @staticmethod
    def topup(tg, start, end):
        """Append ESPN final scores (scores only) for days missing from the snapshot."""
        fs = live.final_scores(start, end)
        if not len(fs):
            return tg, 0
        rows = []
        for _, g in fs.iterrows():
            gid = f"E{g.ESPN_ID}"
            for team, opp, pts, home in [(g.HOME_TEAM, g.AWAY_TEAM, g.HOME_PTS, 1), (g.AWAY_TEAM, g.HOME_TEAM, g.AWAY_PTS, 0)]:
                rows.append(dict(GAME_ID=gid, TEAM_ABBREVIATION=team, GAME_DATE=g.DATE.strftime("%Y-%m-%d"),
                                 MATCHUP=f"{team} vs. {opp}" if home else f"{team} @ {opp}", PTS=pts,
                                 SEASON=LIVE_SEASON, SEASON_TYPE="Regular Season"))
        return pd.concat([tg, pd.DataFrame(rows)], ignore_index=True), len(fs)

    def slate(self, date, sched=None, inj=None, outs_override=None):
        """Features, probabilities and SHAP for every game on `date`."""
        date = pd.Timestamp(date).normalize()
        tg, pg, sz = self.history()
        last = pd.to_datetime(tg.GAME_DATE).max()
        n_top = 0
        if last < date - pd.Timedelta(days=1):
            tg, n_top = self.topup(tg, last + pd.Timedelta(days=1), date - pd.Timedelta(days=1))
        sched = sched if sched is not None else live.scoreboard(date)
        if not len(sched):
            return pd.DataFrame(), pd.DataFrame(), {"topped_up": n_top, "history_to": str(last.date())}
        fut = sched.assign(GAME_ID=lambda d: "F" + d.ESPN_ID.astype(str), SEASON=LIVE_SEASON)
        inj = inj if inj is not None else {}
        outs = outs_override if outs_override is not None else live.outs_from_injuries(inj)
        games, detail, _ = F.build_features(tg, pg, sz, future=fut, outs=outs, elo_init=self.elo_init, only_future=True)
        g = games[games.FUTURE == 1].merge(fut[["GAME_ID", "ESPN_ID", "TIP", "STATE", "DETAIL", "LINE_TEXT", "HOME_LINE",
                                                 "MARKET_PROB"]].drop_duplicates("GAME_ID"), on="GAME_ID", how="left") \
            if "LINE_TEXT" in fut else games[games.FUTURE == 1].merge(fut[["GAME_ID", "ESPN_ID", "TIP", "STATE", "DETAIL"]], on="GAME_ID")
        if "MARKET_PROB" not in g:
            g["MARKET_PROB"] = np.nan
        if "HOME_LINE" in g:
            b = self.meta.get("spread_fit") or [-0.15, 0]
            g["MARKET_PROB"] = g["MARKET_PROB"].fillna(sigmoid(b[0] * g["HOME_LINE"] + b[1]))
        g = self.score(g)
        return g, detail, {"topped_up": n_top, "history_to": str(last.date())}

    # ------------------------------------------------------------ scoring + explanations
    def score(self, g, test=False):
        X = g.reindex(columns=self.feats).astype(float)
        g = g.copy()
        g["P_MODEL"] = (self.gbm_test if test else self.gbm).predict_proba(X)[:, 1]
        g["P_LOGIT"] = (self.logit_test if test else self.logit).predict_proba(X)[:, 1]
        return g

    def shap_row(self, row, test=False):
        X = pd.DataFrame([row]).reindex(columns=self.feats).astype(float)
        sv = (self.expl_test if test else self.expl).shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        return pd.Series(sv[0], index=self.feats)


def waterfall(sv: pd.Series, base_logodds: float, top=8):
    """Turn log-odds SHAP values into percentage-point steps, biggest first, rest grouped."""
    s = sv.reindex(sv.abs().sort_values(ascending=False).index)
    main, rest = s.iloc[:top], s.iloc[top:].sum()
    steps, cur = [], base_logodds
    for f, v in list(main.items()) + ([("Other factors", rest)] if len(s) > top else []):
        p0, p1 = sigmoid(cur), sigmoid(cur + v)
        steps.append((f, (p1 - p0) * 100)); cur += v
    return steps, sigmoid(base_logodds) * 100, sigmoid(cur) * 100
