"""Synthetic data in the exact NBA.com schemas, for smoke tests only."""
import numpy as np, pandas as pd
from courtside import teams as T
rng = np.random.default_rng(0)
ID = {t: 1610612737 + i for i, t in enumerate(T.TEAMS)}

def make(seasons=("2022-23", "2023-24", "2024-25"), games_per_day=7):
    tr, pr, sz = [], [], []
    strength = {t: rng.normal(0, 4) for t in T.TEAMS}
    players = {t: [(ID[t] * 100 + k, f"Player {t}{k}") for k in range(12)] for t in T.TEAMS}
    gid = 0
    for si, s in enumerate(seasons):
        start = pd.Timestamp(f"{2000 + int(s[2:4])}-10-20")
        for day in range(170):
            date = start + pd.Timedelta(days=day)
            tms = rng.permutation(list(T.TEAMS))[: 2 * games_per_day]
            for k in range(games_per_day):
                h, a = tms[2 * k], tms[2 * k + 1]; gid += 1
                g = f"002{si:02d}{gid:05d}"
                margin = strength[h] - strength[a] + 3 + rng.normal(0, 12)
                ph = int(110 + margin / 2); pa = int(110 - margin / 2)
                if ph == pa: ph += 1
                for t, o, pts, opts, home in [(h, a, ph, pa, 1), (a, h, pa, ph, 0)]:
                    fga = rng.integers(80, 95); fg3a = rng.integers(28, 45)
                    row = dict(SEASON_ID="2" + s[:4], TEAM_ID=ID[t], TEAM_ABBREVIATION=t, TEAM_NAME=t, GAME_ID=g,
                               GAME_DATE=date.strftime("%Y-%m-%d"), MATCHUP=f"{t} vs. {o}" if home else f"{t} @ {o}",
                               WL="W" if pts > opts else "L", MIN=240, FGM=int(fga * 0.47), FGA=fga,
                               FG_PCT=0.47, FG3M=int(fg3a * 0.36), FG3A=fg3a, FG3_PCT=.36, FTM=17, FTA=22, FT_PCT=.77,
                               OREB=rng.integers(7, 14), DREB=rng.integers(30, 38), REB=44, AST=25, STL=7, BLK=5,
                               TOV=rng.integers(10, 17), PF=19, PTS=pts, PLUS_MINUS=pts - opts, VIDEO_AVAILABLE=1,
                               SEASON=s, SEASON_TYPE="Regular Season")
                    tr.append(row)
                    for j, (pid, nm) in enumerate(players[t][:10]):
                        if rng.random() < 0.08: continue
                        pr.append(dict(SEASON_ID=row["SEASON_ID"], PLAYER_ID=pid, PLAYER_NAME=nm, TEAM_ID=ID[t],
                                       TEAM_ABBREVIATION=t, TEAM_NAME=t, GAME_ID=g, GAME_DATE=row["GAME_DATE"],
                                       MATCHUP=row["MATCHUP"], WL=row["WL"], MIN=36 - 3 * j,
                                       PLUS_MINUS=int(rng.normal((pts - opts) / 2, 8)), PTS=10, SEASON=s,
                                       SEASON_TYPE="Regular Season"))
                    for z, n in [("Restricted Area", 30), ("Mid-Range", 12), ("Above the Break 3", 28), ("Left Corner 3", 5)]:
                        sz.append(dict(GAME_ID=g, TEAM_ID=ID[t], SHOT_ZONE_BASIC=z, FGA=n, FGM=int(n * 0.45)))
    return pd.DataFrame(tr), pd.DataFrame(pr), pd.DataFrame(sz)
