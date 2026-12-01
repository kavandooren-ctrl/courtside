"""Bookmaker lines (Kaggle 'NBA Betting Data 2008-2026', CC0) -> market win probabilities.

Moneylines exist for 2008 - Jan 2023 only; spreads for every game. We convert the closing spread to a
win probability with a logistic curve fitted on the games that have both (vig-free moneyline prob).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from . import teams as T


def american_to_prob(ml):
    ml = pd.to_numeric(ml, errors="coerce")
    return np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100))


def load_odds(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["DATE"] = pd.to_datetime(d["date"])
    d["HOME_TEAM"] = d["home"].map(lambda x: T.norm(x))
    d["AWAY_TEAM"] = d["away"].map(lambda x: T.norm(x))
    d["SEASON"] = d["season"].map(lambda y: f"{y - 1}-{str(y)[2:]}")
    # home line: negative = home favoured (points the home team gives)
    d["HOME_LINE"] = np.where(d["whos_favored"] == "home", -d["spread"], d["spread"])
    ph, pa = american_to_prob(d["moneyline_home"]), american_to_prob(d["moneyline_away"])
    d["ML_PROB"] = ph / (ph + pa)                        # remove the bookmaker margin (vig)
    # spread -> win probability: logistic curve fitted on ACTUAL results of the training seasons (2008-2024),
    # so the converted market probability is calibrated and the 2025-26 test season is untouched
    fit = d[d["HOME_LINE"].notna() & (d["season"] <= 2024)]
    lr = LogisticRegression(C=1e6).fit(fit[["HOME_LINE"]], (fit["score_home"] > fit["score_away"]).astype(int))
    b = (float(lr.coef_[0][0]), float(lr.intercept_[0]))
    d["SPREAD_PROB"] = 1 / (1 + np.exp(-(b[0] * d["HOME_LINE"] + b[1])))
    d["MARKET_PROB"] = d["ML_PROB"].fillna(d["SPREAD_PROB"])
    d["MARKET_SRC"] = np.where(d["ML_PROB"].notna(), "moneyline", "spread")
    d.attrs["spread_fit"] = tuple(b)
    return d


def odds_as_teamlog(d: pd.DataFrame) -> pd.DataFrame:
    """Fallback: turn the odds file (scores only) into NBA.com-style team game logs."""
    rows = []
    for i, r in d.iterrows():
        gid = f"K{r.DATE:%Y%m%d}{r.HOME_TEAM}{r.AWAY_TEAM}"
        st = "Playoffs" if r.playoffs else "Regular Season"
        for team, opp, pts, opts, home in [(r.HOME_TEAM, r.AWAY_TEAM, r.score_home, r.score_away, 1),
                                           (r.AWAY_TEAM, r.HOME_TEAM, r.score_away, r.score_home, 0)]:
            rows.append(dict(GAME_ID=gid, TEAM_ABBREVIATION=team, GAME_DATE=r.DATE.strftime("%Y-%m-%d"),
                             MATCHUP=f"{team} vs. {opp}" if home else f"{team} @ {opp}", PTS=pts,
                             SEASON=r.SEASON, SEASON_TYPE=st))
    return pd.DataFrame(rows)


def attach_market(games: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    o = odds[["DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_LINE", "total", "MARKET_PROB", "MARKET_SRC", "ML_PROB", "SPREAD_PROB"]]
    o = o.rename(columns={"total": "TOTAL_LINE"}).drop_duplicates(["DATE", "HOME_TEAM", "AWAY_TEAM"])
    g = games.merge(o, on=["DATE", "HOME_TEAM", "AWAY_TEAM"], how="left")
    # some sources date late games a day apart: retry unmatched with +-1 day
    miss = g["MARKET_PROB"].isna() & (g["FUTURE"] == 0)
    if miss.any():
        for shift in (-1, 1):
            o2 = o.assign(DATE=o.DATE + pd.Timedelta(days=shift))
            fill = g.loc[miss, ["DATE", "HOME_TEAM", "AWAY_TEAM"]].merge(o2, on=["DATE", "HOME_TEAM", "AWAY_TEAM"], how="left")
            fill.index = g.index[miss]
            for c in ["HOME_LINE", "TOTAL_LINE", "MARKET_PROB", "MARKET_SRC", "ML_PROB", "SPREAD_PROB"]:
                g.loc[miss, c] = g.loc[miss, c].fillna(fill[c])
            miss = g["MARKET_PROB"].isna() & (g["FUTURE"] == 0)
    return g
