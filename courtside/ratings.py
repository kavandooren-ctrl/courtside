"""Learned box-score player rating ("Courtside rating").

Plus-minus is noisy because it depends on teammates. We learn, by ridge regression over player-seasons
2013-14..2023-24, how much each box-score event per 48 minutes is worth in on-court plus-minus per 48.
A player's rating before a game = those weights applied to his last 30 games, shrunk toward replacement level.
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

RATES = {"PTS": "Points", "assists": "Assists", "reboundsOffensive": "Offensive rebounds", "reboundsDefensive": "Defensive rebounds",
         "steals": "Steals", "blocks": "Blocks", "turnovers": "Turnovers", "foulsPersonal": "Fouls", "MISS_FG": "Missed shots",
         "MISS_FT": "Missed free throws", "threePointersMade": "3-pointers made"}
REPLACEMENT, SHRINK_MIN = -2.0, 400.0


def _prep(pl):
    p = pl.copy()
    p["MISS_FG"] = p["fieldGoalsAttempted"] - p["fieldGoalsMade"]
    p["MISS_FT"] = p["freeThrowsAttempted"] - p["freeThrowsMade"]
    return p


def learn_weights(pl, last_season="2023-24"):
    p = _prep(pl[pl.SEASON <= last_season])
    s = p.groupby(["PLAYER_ID", "SEASON"])[list(RATES) + ["MIN", "PLUS_MINUS"]].sum()
    s = s[s.MIN >= 300]
    X = s[list(RATES)].div(s.MIN, axis=0) * 48
    y = s.PLUS_MINUS / s.MIN * 48
    m = Ridge(alpha=1.0).fit(X, y, sample_weight=s.MIN)
    return {"weights": dict(zip(RATES, map(float, m.coef_))), "intercept": float(m.intercept_), "r2": float(m.score(X, y, sample_weight=s.MIN))}


def player_ratings(pl, w):
    """Rating of each player BEFORE each of his games (rolling 30 games, shift by one)."""
    p = _prep(pl).sort_values(["PLAYER_ID", "DATE"])
    g = p.groupby("PLAYER_ID", sort=False)
    roll = lambda c: g[c].transform(lambda s: s.rolling(30, min_periods=1).sum())
    mins = roll("MIN")
    val = sum(roll(c) * wt for c, wt in w["weights"].items()) / mins.clip(lower=1) * 48 + w["intercept"]
    p["IMPACT"] = (val * mins + REPLACEMENT * SHRINK_MIN) / (mins + SHRINK_MIN)
    return p[["PLAYER_ID", "PLAYER_NAME", "DATE", "IMPACT"]]
