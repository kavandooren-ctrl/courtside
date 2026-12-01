"""Adapter: Kaggle 'NBA Dataset: Box Scores and Stats' (eoinamoore, CC0) -> NBA.com game-log schema used by features.py."""
import pandas as pd

TEAM_IDS = dict(zip(range(1610612737, 1610612767), [
    "ATL", "BOS", "CLE", "NOP", "CHI", "DAL", "DEN", "GSW", "HOU", "LAC", "LAL", "MIA", "MIL", "MIN", "BKN",
    "NYK", "ORL", "IND", "PHI", "PHX", "POR", "SAC", "SAS", "OKC", "TOR", "UTA", "MEM", "WAS", "DET", "CHA"]))
BOX = ["assists", "blocks", "steals", "fieldGoalsAttempted", "fieldGoalsMade", "threePointersMade",
       "freeThrowsAttempted", "freeThrowsMade", "reboundsDefensive", "reboundsOffensive", "turnovers", "foulsPersonal"]
TYPES = {"Regular Season": "Regular Season", "Emirates NBA Cup": "Regular Season", "Playoffs": "Playoffs",
         "Play-in Tournament": "PlayIn"}


def season_of(gid: pd.Series) -> pd.Series:
    """NBA game ids encode the season: 0022600311 -> 2026-27."""
    y = 2000 + gid.astype(int).astype(str).str.zfill(10).str[3:5].astype(int)
    return y.astype(str) + "-" + ((y + 1) % 100).astype(str).str.zfill(2)


def team_log(path) -> pd.DataFrame:
    t = pd.read_csv(path)
    t = t[t.gameType.isin(TYPES) & t.teamId.isin(TEAM_IDS) & t.opponentTeamId.isin(TEAM_IDS)].copy()
    dt = pd.to_datetime(t.gameDateTimeEst)
    team, opp = t.teamId.map(TEAM_IDS), t.opponentTeamId.map(TEAM_IDS)
    out = pd.DataFrame({
        "GAME_ID": t.gameId.astype(int).astype(str).str.zfill(10), "TEAM_ID": t.teamId, "TEAM_ABBREVIATION": team,
        "GAME_DATE": dt.dt.strftime("%Y-%m-%d"),
        "MATCHUP": [f"{a} vs. {b}" if h == 1 else f"{a} @ {b}" for a, b, h in zip(team, opp, t.home)],
        "PTS": t.teamScore, "FGM": t.fieldGoalsMade, "FGA": t.fieldGoalsAttempted, "FG3M": t.threePointersMade,
        "FG3A": t.threePointersAttempted, "FTM": t.freeThrowsMade, "FTA": t.freeThrowsAttempted,
        "OREB": t.reboundsOffensive, "DREB": t.reboundsDefensive, "TOV": t.turnovers, "MIN": t.numMinutes,
        "AST": t.assists, "PAINT": t.pointsInThePaint, "FASTBREAK": t.pointsFastBreak, "BENCH": t.benchPoints,
        "SECONDCH": t.pointsSecondChance, "Q4": t.q4Points,
        "SEASON": season_of(t.gameId), "SEASON_TYPE": t.gameType.map(TYPES)})
    return out.drop_duplicates(["GAME_ID", "TEAM_ABBREVIATION"])


def player_log(path) -> pd.DataFrame:
    p = pd.read_csv(path, usecols=["firstName", "lastName", "personId", "gameId", "gameDateTimeEst", "gameType",
                                   "numMinutes", "plusMinusPoints", "points", "playerteamId"] + BOX)
    p = p[p.gameType.isin(TYPES) & p.playerteamId.isin(TEAM_IDS) & (p.numMinutes.fillna(0) > 0)].copy()
    dt = pd.to_datetime(p.gameDateTimeEst)
    return pd.DataFrame({
        "PLAYER_ID": p.personId.astype(int), "PLAYER_NAME": p.firstName.fillna("") + " " + p.lastName.fillna(""),
        "TEAM_ABBREVIATION": p.playerteamId.map(TEAM_IDS), "GAME_ID": p.gameId.astype(int).astype(str).str.zfill(10),
        "GAME_DATE": dt.dt.strftime("%Y-%m-%d"), "MIN": p.numMinutes, "PLUS_MINUS": p.plusMinusPoints.fillna(0),
        "PTS": p.points, **{c: p[c].fillna(0) for c in BOX}, "SEASON": season_of(p.gameId), "SEASON_TYPE": p.gameType.map(TYPES)})


def fill_missing_games(tg: pd.DataFrame, odds_tl: pd.DataFrame) -> pd.DataFrame:
    """Add games that exist in the odds file but not in Kaggle (scores only)."""
    key = lambda d: d.GAME_DATE + d.MATCHUP.str.replace(" vs. ", "|").str.replace(" @ ", "|")
    have = set(key(tg))
    miss = odds_tl[~key(odds_tl).isin(have)]
    # also skip if the same pair played within a day (date conventions)
    return pd.concat([tg, miss], ignore_index=True), len(miss) // 2
