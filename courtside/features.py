"""Feature engineering. Every feature for a game uses only information from BEFORE tip-off.

Main entry: build_features(team_log, player_log, shot_zones, future=None, outs=None)
  -> (games DataFrame with one row per game and all features, availability detail for future games)
"""
import numpy as np
import pandas as pd
from . import teams as T

ROLL = 10            # games in the rolling "recent form" window
ELO_K, ELO_HOME, ELO_MEAN, ELO_CARRY = 20.0, 100.0, 1505.0, 0.75


# ---------------------------------------------------------------- loading
def team_long(tg: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, with the opponent's box score joined."""
    d = tg.copy()
    d["GAME_ID"] = d["GAME_ID"].astype(str).str.zfill(10)
    d["TEAM"] = d["TEAM_ABBREVIATION"].map(T.norm)
    d["DATE"] = pd.to_datetime(d["GAME_DATE"])
    d["HOME"] = d["MATCHUP"].str.contains("vs.").astype(int)
    d = d[d["TEAM"].isin(T.TEAMS)].copy()
    for c in ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "TOV", "MIN", "TEAM_ID"]:
        if c not in d:
            d[c] = np.nan
    stats = ["PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "TOV", "MIN"]
    opp = d[["GAME_ID", "TEAM"] + stats].rename(columns={c: "O_" + c for c in stats + ["TEAM"]})
    d = d.merge(opp, on="GAME_ID")
    d = d[d["TEAM"] != d["O_TEAM"]].copy()
    d = d.drop_duplicates(["GAME_ID", "TEAM"])
    # possessions & advanced box stats
    pos = lambda p: d[p + "FGA"] - d[p + "OREB"] + d[p + "TOV"] + 0.44 * d[p + "FTA"]
    d["POSS"] = (pos("") + pos("O_")) / 2
    d["ORTG"] = 100 * d["PTS"] / d["POSS"]
    d["DRTG"] = 100 * d["O_PTS"] / d["POSS"]
    d["NETRTG"] = d["ORTG"] - d["DRTG"]
    d["PACE"] = 48 * d["POSS"] / (d["MIN"].fillna(240).clip(lower=240) / 5)
    d["EFG"] = (d["FGM"] + 0.5 * d["FG3M"]) / d["FGA"]
    d["TOVP"] = d["TOV"] / d["POSS"]
    d["ORBP"] = d["OREB"] / (d["OREB"] + d["O_DREB"])
    d["FTR"] = d["FTM"] / d["FGA"]
    d["O_EFG"] = (d["O_FGM"] + 0.5 * d["O_FG3M"]) / d["O_FGA"]
    d["MARGIN"] = d["PTS"] - d["O_PTS"]
    if "PAINT" in d:
        d["THREERATE_G"] = d["FG3A"] / d["FGA"]
        d["PAINTSHARE_G"] = d["PAINT"] / d["PTS"]
        d["FASTBREAK_G"] = 100 * d["FASTBREAK"] / d["POSS"]
        d["BENCHSHARE_G"] = d["BENCH"] / d["PTS"]
        d["ASTRATE_G"] = d["AST"] / d["FGM"]
        d["SECONDCH_G"] = 100 * d["SECONDCH"] / d["POSS"]
    d["WIN"] = (d["MARGIN"] > 0).astype(float)
    d["PLAYOFF"] = (d["SEASON_TYPE"] != "Regular Season").astype(int)
    return d.sort_values(["DATE", "GAME_ID", "HOME"]).reset_index(drop=True)


def add_future(tl: pd.DataFrame, future: pd.DataFrame | None) -> pd.DataFrame:
    """Append unplayed games (DATE, GAME_ID, HOME_TEAM, AWAY_TEAM, SEASON) as rows with NaN results."""
    if future is None or not len(future):
        tl["FUTURE"] = 0
        return tl
    rows = []
    for _, g in future.iterrows():
        for team, opp, home in [(g.HOME_TEAM, g.AWAY_TEAM, 1), (g.AWAY_TEAM, g.HOME_TEAM, 0)]:
            rows.append({"GAME_ID": str(g.GAME_ID), "TEAM": team, "O_TEAM": opp, "HOME": home,
                         "DATE": pd.Timestamp(g.DATE), "SEASON": g.SEASON,
                         "SEASON_TYPE": g.get("SEASON_TYPE", "Regular Season"), "FUTURE": 1})
    f = pd.DataFrame(rows)
    f["PLAYOFF"] = (f["SEASON_TYPE"] != "Regular Season").astype(int)
    tl = tl.assign(FUTURE=0)
    return pd.concat([tl, f], ignore_index=True).sort_values(["DATE", "GAME_ID", "HOME"]).reset_index(drop=True)


# ---------------------------------------------------------------- Elo
def add_elo(tl: pd.DataFrame, init: dict | None = None) -> pd.DataFrame:
    """init: {"elo": {team: rating}, "season": {team: season}} to continue from a saved state."""
    elo, season_of = dict((init or {}).get("elo", {})), dict((init or {}).get("season", {}))
    pre = {}
    for gid, g in tl.groupby("GAME_ID", sort=False):
        if len(g) != 2:
            continue
        h = g[g.HOME == 1].iloc[0]; a = g[g.HOME == 0].iloc[0]
        for r in (h, a):
            if r.TEAM not in elo:
                elo[r.TEAM] = ELO_MEAN
            elif season_of[r.TEAM] != r.SEASON:
                elo[r.TEAM] = ELO_CARRY * elo[r.TEAM] + (1 - ELO_CARRY) * ELO_MEAN
            season_of[r.TEAM] = r.SEASON
        eh, ea = elo[h.TEAM], elo[a.TEAM]
        pre[(gid, h.TEAM)], pre[(gid, a.TEAM)] = eh, ea
        if h.get("FUTURE", 0) == 1 or pd.isna(h.MARGIN):
            continue
        exp_h = 1 / (1 + 10 ** (-(eh + ELO_HOME - ea) / 400))
        mov = abs(h.MARGIN)
        win_diff = (eh + ELO_HOME - ea) if h.MARGIN > 0 else (ea - eh - ELO_HOME)
        mult = ((mov + 3) ** 0.8) / (7.5 + 0.006 * win_diff)
        delta = ELO_K * mult * ((1.0 if h.MARGIN > 0 else 0.0) - exp_h)
        elo[h.TEAM] = eh + delta; elo[a.TEAM] = ea - delta
    tl["ELO"] = [pre.get((g, t), np.nan) for g, t in zip(tl.GAME_ID, tl.TEAM)]
    o = tl[["GAME_ID", "TEAM", "ELO"]].rename(columns={"TEAM": "O_TEAM", "ELO": "O_ELO"})
    res = tl.merge(o, on=["GAME_ID", "O_TEAM"], how="left")
    res.attrs["elo_state"] = {"elo": dict(elo), "season": dict(season_of)}
    return res


# ---------------------------------------------------------------- per-team rolling features
def add_team_rolling(tl: pd.DataFrame) -> pd.DataFrame:
    tl = tl.sort_values(["TEAM", "DATE", "GAME_ID"]).reset_index(drop=True)
    grp_ts = tl.groupby(["TEAM", "SEASON"], sort=False)
    # season-to-date (before this game)
    tl["GP"] = grp_ts.cumcount()
    tl["W_STD"] = grp_ts["WIN"].transform(lambda s: s.shift().fillna(0).cumsum())
    tl["L_STD"] = tl["GP"] - tl["W_STD"]
    tl["WINPCT"] = (tl["W_STD"] + 5) / (tl["GP"] + 10)          # shrunk toward .500 early season
    for side, flag in [("HOMEWINPCT", 1), ("ROADWINPCT", 0)]:
        m = tl["HOME"] == flag
        w = tl["WIN"].where(m)
        cw = w.fillna(0).groupby([tl.TEAM, tl.SEASON]).transform(lambda s: s.shift().fillna(0).cumsum())
        cg = m.astype(float).groupby([tl.TEAM, tl.SEASON]).transform(lambda s: s.shift().fillna(0).cumsum())
        tl[side] = (cw + 3) / (cg + 6)
    # rolling recent form (last ROLL games, within season)
    roll_cols = {"NETRTG": "NET10", "ORTG": "ORTG10", "DRTG": "DRTG10", "PACE": "PACE10", "EFG": "EFG10",
                 "TOVP": "TOVP10", "ORBP": "ORBP10", "FTR": "FTR10", "MARGIN": "MARGIN10"}
    for c, n in roll_cols.items():
        tl[n] = grp_ts[c].transform(lambda s: s.shift().rolling(ROLL, min_periods=1).mean())
    for c, n in [("THREERATE_G", "THREERATE10"), ("PAINTSHARE_G", "PAINTSHARE10"), ("FASTBREAK_G", "FASTBREAK10"),
                 ("BENCHSHARE_G", "BENCHSHARE10"), ("ASTRATE_G", "ASTRATE10"), ("SECONDCH_G", "SECONDCH10")]:
        tl[n] = grp_ts[c].transform(lambda s: s.shift().rolling(ROLL, min_periods=1).mean()) if c in tl else np.nan
    tl["NETSEASON"] = grp_ts["NETRTG"].transform(lambda s: s.shift().expanding().mean())
    # 3-point luck: opponents' 3P% vs league, season to date
    for who, m, a in [("O3PCT", "O_FG3M", "O_FG3A"), ("OWN3PCT", "FG3M", "FG3A")]:
        cm = grp_ts[m].transform(lambda s: s.shift().fillna(0).cumsum())
        ca = grp_ts[a].transform(lambda s: s.shift().fillna(0).cumsum())
        tl[who] = (cm + 0.36 * 50) / (ca + 50)
    lg = tl[tl.FUTURE == 0].groupby("SEASON")[["FG3M", "FG3A"]].sum()
    lg = (lg.FG3M / lg.FG3A.replace(0, np.nan)).dropna()
    tl["LG3"] = tl.SEASON.map(lg).fillna(lg.iloc[-1] if len(lg) else 0.36)
    tl["OPP3LUCK"] = tl["O3PCT"] - tl["LG3"]      # negative = opponents shot cold (team was lucky on defense)
    tl["OWN3LUCK"] = tl["OWN3PCT"] - tl["LG3"]
    # schedule strength: mean opponent Elo over last ROLL games
    tl["SOS10"] = grp_ts["O_ELO"].transform(lambda s: s.shift().rolling(ROLL, min_periods=1).mean())
    # rest, fatigue, travel
    grp_t = tl.groupby("TEAM", sort=False)
    prev_date = grp_t["DATE"].shift()
    tl["REST"] = ((tl["DATE"] - prev_date).dt.days - 1).clip(0, 7).fillna(7)
    tl.loc[tl["GP"] == 0, "REST"] = 7
    tl["B2B"] = (tl["REST"] == 0).astype(int)
    tl["LOC"] = np.where(tl["HOME"] == 1, tl["TEAM"], tl["O_TEAM"])
    prev_loc = grp_t["LOC"].shift()
    tl["KM_LAST"] = [T.km(p, c) if isinstance(p, str) else 0.0 for p, c in zip(prev_loc, tl["LOC"])]
    tl.loc[tl["GP"] == 0, "KM_LAST"] = 0.0
    tl["TZ_SHIFT"] = [abs(T.tz(c) - T.tz(p)) if isinstance(p, str) else 0 for p, c in zip(prev_loc, tl["LOC"])]
    tl["G7"] = 0; tl["KM10D"] = 0.0
    for team, idx in grp_t.groups.items():
        sub = tl.loc[idx]
        s_g = pd.Series(1.0, index=sub["DATE"]).rolling("7D", closed="left").sum().fillna(0).values
        s_k = pd.Series(sub["KM_LAST"].values, index=sub["DATE"]).rolling("10D", closed="both").sum().values
        tl.loc[idx, "G7"] = s_g
        tl.loc[idx, "KM10D"] = s_k
    road = (tl["HOME"] == 0).astype(int)
    tl["ROADTRIP"] = road.groupby([tl.TEAM, (road != road.groupby(tl.TEAM).shift()).cumsum()]).cumsum() * road
    return tl


# ---------------------------------------------------------------- standings
def add_standings(tl: pd.DataFrame) -> pd.DataFrame:
    """Conference rank and games behind 10th (play-in line), as of the morning of each game date."""
    tl["CONF"] = tl["TEAM"].map(T.conf)
    out = []
    reg = tl[tl.SEASON_TYPE == "Regular Season"]
    for season, s in reg.groupby("SEASON"):
        dates = np.sort(s["DATE"].unique())
        played = s[s.FUTURE == 0]
        w = played.pivot_table(index="DATE", columns="TEAM", values="WIN", aggfunc="sum").reindex(dates).fillna(0)
        g = played.pivot_table(index="DATE", columns="TEAM", values="WIN", aggfunc="count").reindex(dates).fillna(0)
        W = w.cumsum().shift().fillna(0); G = g.cumsum().shift().fillna(0); L = G - W
        pct = (W + 0.5) / (G + 1)
        for c in ["E", "W"]:
            cols = [t for t in pct.columns if T.conf(t) == c]
            if not cols:
                continue
            p = pct[cols]
            rank = p.rank(axis=1, ascending=False, method="min")
            # team in 10th place each date
            gb = pd.DataFrame(index=p.index, columns=cols, dtype=float)
            for d in p.index:
                order = p.loc[d].sort_values(ascending=False).index
                tenth = order[min(9, len(order) - 1)]
                gb.loc[d] = ((W.loc[d, tenth] - W.loc[d, cols]) + (L.loc[d, cols] - L.loc[d, tenth])) / 2
            gb.index.name = "DATE"; gb.columns.name = "TEAM"; rank.index.name = "DATE"; rank.columns.name = "TEAM"
            r = pd.concat([rank.stack().rename("CONFRANK"), gb.astype(float).stack().rename("GB10")], axis=1)
            r = r.reset_index()
            r["SEASON"] = season
            out.append(r)
    st = pd.concat(out)
    tl = tl.merge(st, on=["DATE", "TEAM", "SEASON"], how="left")
    tl["CONFRANK"] = tl["CONFRANK"].fillna(8); tl["GB10"] = tl["GB10"].fillna(0)
    tl["TANK"] = ((tl["GP"] >= 55) & (tl["GB10"] >= 5) & (tl["PLAYOFF"] == 0)).astype(int)
    return tl


# ---------------------------------------------------------------- head to head
def add_h2h(tl: pd.DataFrame) -> pd.DataFrame:
    tl = tl.sort_values(["DATE", "GAME_ID"]).reset_index(drop=True)
    key = tl["TEAM"] + "|" + tl["O_TEAM"] + "|" + tl["SEASON"]
    g = tl.groupby(key, sort=False)
    tl["H2H_W"] = g["WIN"].transform(lambda s: s.shift().fillna(0).cumsum())
    tl["H2H_G"] = g.cumcount()
    tl["H2H"] = (tl["H2H_W"] - (tl["H2H_G"] - tl["H2H_W"]))         # season series balance
    pair = tl["TEAM"] + "|" + tl["O_TEAM"]
    tl["LASTMEET"] = tl.groupby(pair, sort=False)["MARGIN"].shift().fillna(0).clip(-30, 30)
    return tl


# ---------------------------------------------------------------- shot profile
ZONES = {"Restricted Area": "RIM", "In The Paint (Non-RA)": "PAINT", "Mid-Range": "MID",
         "Left Corner 3": "C3", "Right Corner 3": "C3", "Above the Break 3": "AB3", "Backcourt": None}


def add_shots(tl: pd.DataFrame, sz: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["RIMSHARE", "MIDSHARE", "THREESHARE", "RIMFG"]
    if sz is None or not len(sz):
        for c in cols: tl[c] = np.nan
        return tl
    z = sz.copy()
    z["GAME_ID"] = z["GAME_ID"].astype(str).str.zfill(10)
    z["Z"] = z["SHOT_ZONE_BASIC"].map(ZONES)
    z = z.dropna(subset=["Z"])
    p = z.pivot_table(index=["GAME_ID", "TEAM_ID"], columns="Z", values=["FGA", "FGM"], aggfunc="sum").fillna(0)
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p = p.reset_index()
    p["GAME_ID"] = p["GAME_ID"].astype(str)
    tl = tl.merge(p, on=["GAME_ID", "TEAM_ID"], how="left") if "TEAM_ID" in tl else tl
    grp = tl.sort_values(["TEAM", "DATE"]).groupby(["TEAM", "SEASON"], sort=False)
    def std(c):
        return grp[c].transform(lambda s: s.shift().fillna(0).cumsum()) if c in tl else 0
    tot = sum(std(f"FGA_{k}") for k in ["RIM", "PAINT", "MID", "C3", "AB3"]) + 1e-9
    tl["RIMSHARE"] = (std("FGA_RIM") + 0.3 * 20) / (tot + 20)
    tl["MIDSHARE"] = (std("FGA_MID") + 0.15 * 20) / (tot + 20)
    tl["THREESHARE"] = (std("FGA_C3") + std("FGA_AB3") + 0.38 * 20) / (tot + 20)
    tl["RIMFG"] = (std("FGM_RIM") + 0.65 * 20) / (std("FGA_RIM") + 20)
    return tl


# ---------------------------------------------------------------- availability (players)
def player_impact(pl: pd.DataFrame) -> pd.DataFrame:
    """Each player's plus-minus per 48 over his previous 30 games, shrunk toward 0, as of each date."""
    p = pl[["PLAYER_ID", "PLAYER_NAME", "DATE", "MIN", "PLUS_MINUS"]].sort_values(["PLAYER_ID", "DATE"]).copy()
    g = p.groupby("PLAYER_ID", sort=False)
    pm = g["PLUS_MINUS"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    mn = g["MIN"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    n = g.cumcount() + 1
    p["IMPACT"] = (48 * pm / mn.clip(lower=1)) * (n.clip(upper=30) / (n.clip(upper=30) + 10))
    return p[["PLAYER_ID", "PLAYER_NAME", "DATE", "IMPACT"]]


def add_availability(tl: pd.DataFrame, pg: pd.DataFrame | None, outs: dict | None = None, only_future=False):
    """Missing-minutes share and roster strength of available regulars.

    Regulars = players averaging >= 12 min in the team's previous 10 games (played >= 3 of them).
    History: 'available' = actually played. Future games: available = not listed in outs[team].
    Returns tl with features, and a detail table of regulars for future games (for the What-if panel).
    """
    if pg is None or not len(pg):
        for c in ["MISSMIN", "ROSTER", "MISSIMPACT"]: tl[c] = np.nan
        return tl, pd.DataFrame()
    pl = pg.copy()
    pl["GAME_ID"] = pl["GAME_ID"].astype(str).str.zfill(10)
    pl["TEAM"] = pl["TEAM_ABBREVIATION"].map(T.norm)
    pl["DATE"] = pd.to_datetime(pl["GAME_DATE"])
    pl["MIN"] = pd.to_numeric(pl["MIN"], errors="coerce").fillna(0)
    if "assists" in pl:
        from .ratings import learn_weights, player_ratings
        import json, os
        wpath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "rating_weights.json")
        if os.path.exists(wpath):
            w = json.load(open(wpath))
        else:
            w = learn_weights(pl); os.makedirs(os.path.dirname(wpath), exist_ok=True); json.dump(w, open(wpath, "w"), indent=1)
        imp = player_ratings(pl, w).sort_values("DATE")
    else:
        imp = player_impact(pl).sort_values("DATE")
    outs = {k: {n.lower() for n in v} for k, v in (outs or {}).items()}
    feats, detail = [], []
    for (team, season), sub in tl.sort_values("DATE").groupby(["TEAM", "SEASON"], sort=False):
        gids = list(sub["GAME_ID"]); fut = list(sub["FUTURE"]); dates = list(sub["DATE"])
        if only_future and not any(fut):
            continue
        m = pl[(pl.TEAM == team) & (pl.GAME_ID.isin(gids))].pivot_table(
            index="GAME_ID", columns="PLAYER_ID", values="MIN", aggfunc="sum").reindex(gids).fillna(0)
        names = pl[pl.TEAM == team].drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")["PLAYER_NAME"]
        vals = m.values
        for k, gid in enumerate(gids):
            if only_future and not fut[k]:
                continue
            lo = max(0, k - 10)
            win = vals[lo:k]
            if k < 3 or win.shape[0] == 0:
                feats.append((gid, team, np.nan, np.nan, np.nan)); continue
            played_n = (win > 0).sum(0)
            avg = np.where(played_n > 0, win.sum(0) / np.maximum(played_n, 1), 0)
            reg = np.where((avg >= 12) & (played_n >= 3))[0]
            rows = []
            for j in reg:
                pid = m.columns[j]
                nm = names.get(pid, str(pid))
                if fut[k]:
                    avail = nm.lower() not in outs.get(team, set())
                else:
                    avail = vals[k, j] > 0
                rows.append((pid, nm, avg[j], avail))
            r = pd.DataFrame(rows, columns=["PLAYER_ID", "PLAYER_NAME", "AVG_MIN", "AVAIL"])
            if len(r):
                ii = imp[imp.PLAYER_ID.isin(r.PLAYER_ID) & (imp.DATE < dates[k])].groupby("PLAYER_ID")["IMPACT"].last()
                r["IMPACT"] = r.PLAYER_ID.map(ii).fillna(0)
            else:
                r["IMPACT"] = []
            tot = r.AVG_MIN.sum()
            miss = r.loc[~r.AVAIL, "AVG_MIN"].sum() / 240
            strength = (r.loc[r.AVAIL, "IMPACT"] * r.loc[r.AVAIL, "AVG_MIN"] / 48).sum()
            miss_imp = (r.loc[~r.AVAIL, "IMPACT"].clip(lower=0) * r.loc[~r.AVAIL, "AVG_MIN"] / 48).sum()
            feats.append((gid, team, miss, strength, miss_imp))
            if fut[k]:
                r["GAME_ID"] = gid; r["TEAM"] = team
                detail.append(r)
    f = pd.DataFrame(feats, columns=["GAME_ID", "TEAM", "MISSMIN", "ROSTER", "MISSIMPACT"])
    tl = tl.merge(f, on=["GAME_ID", "TEAM"], how="left")
    det = pd.concat(detail, ignore_index=True) if detail else pd.DataFrame()
    return tl, det


# ---------------------------------------------------------------- assemble one row per game
TEAM_FEATS = ["ELO", "WINPCT", "CONFRANK", "GB10", "NET10", "NETSEASON", "ORTG10", "DRTG10", "PACE10", "EFG10",
              "TOVP10", "ORBP10", "FTR10", "OPP3LUCK", "OWN3LUCK", "SOS10", "REST", "B2B", "G7", "KM_LAST",
              "KM10D", "TZ_SHIFT", "ROADTRIP", "MISSMIN", "ROSTER", "MISSIMPACT", "RIMSHARE", "MIDSHARE",
              "THREESHARE", "RIMFG", "TANK", "THREERATE10", "PAINTSHARE10", "FASTBREAK10", "BENCHSHARE10",
              "ASTRATE10", "SECONDCH10", "MARGIN10"]

# model features: home-minus-away differences + a few context ones
FEATURES = [f"D_{c}" for c in TEAM_FEATS] + ["H_HOMEWINPCT", "A_ROADWINPCT", "ALTITUDE", "H2H", "LASTMEET",
                                               "GAMENUM", "PLAYOFF"]

LABELS = {
    "D_ELO": "Elo rating", "D_WINPCT": "Season win %", "D_CONFRANK": "Conference rank", "D_GB10": "Games behind play-in",
    "D_NET10": "Net rating, last 10", "D_NETSEASON": "Net rating, season", "D_ORTG10": "Offense, last 10",
    "D_DRTG10": "Defense allowed, last 10", "D_PACE10": "Pace, last 10", "D_EFG10": "Shooting (eFG%), last 10",
    "D_TOVP10": "Turnover rate, last 10", "D_ORBP10": "Offensive rebounding, last 10", "D_FTR10": "Free-throw rate, last 10",
    "D_OPP3LUCK": "Opponents' 3P luck", "D_OWN3LUCK": "Own 3P luck", "D_SOS10": "Strength of recent schedule",
    "D_REST": "Rest days", "D_B2B": "Back-to-back", "D_G7": "Games in last 7 days", "D_KM_LAST": "Km travelled to this game",
    "D_KM10D": "Km travelled, last 10 days", "D_TZ_SHIFT": "Time zones crossed", "D_ROADTRIP": "Road trip length",
    "D_MISSMIN": "Rotation minutes missing", "D_ROSTER": "Strength of available players", "D_MISSIMPACT": "Impact of missing players",
    "D_RIMSHARE": "Share of shots at the rim", "D_MIDSHARE": "Share of mid-range shots", "D_THREESHARE": "Share of 3-pointers",
    "D_RIMFG": "Finishing at the rim", "D_TANK": "Out of the playoff race", "H_HOMEWINPCT": "Home team's home record",
    "A_ROADWINPCT": "Away team's road record", "ALTITUDE": "Altitude (Denver/Utah)", "H2H": "Season series",
    "LASTMEET": "Last meeting margin", "D_THREERATE10": "3-point attempt rate, last 10",
    "D_PAINTSHARE10": "Share of points in the paint, last 10", "D_FASTBREAK10": "Fast-break points, last 10",
    "D_BENCHSHARE10": "Bench scoring share, last 10", "D_ASTRATE10": "Assisted baskets, last 10",
    "D_SECONDCH10": "Second-chance points, last 10", "D_MARGIN10": "Point margin, last 10", "GAMENUM": "Point in season", "PLAYOFF": "Playoff game",
}


def to_games(tl: pd.DataFrame) -> pd.DataFrame:
    h = tl[tl.HOME == 1].set_index("GAME_ID"); a = tl[tl.HOME == 0].set_index("GAME_ID")
    common = h.index.intersection(a.index)
    h, a = h.loc[common], a.loc[common]
    g = pd.DataFrame(index=common)
    g["DATE"] = h["DATE"]; g["SEASON"] = h["SEASON"]; g["SEASON_TYPE"] = h["SEASON_TYPE"]; g["FUTURE"] = h["FUTURE"]
    g["HOME_TEAM"] = h["TEAM"]; g["AWAY_TEAM"] = a["TEAM"]
    g["HOME_PTS"] = h["PTS"]; g["AWAY_PTS"] = a["PTS"]
    g["HOME_WIN"] = h["WIN"]
    for c in TEAM_FEATS:
        g[f"H_{c}"] = h[c]; g[f"A_{c}"] = a[c]
        g[f"D_{c}"] = h[c] - a[c]
    g["H_HOMEWINPCT"] = h["HOMEWINPCT"]; g["A_ROADWINPCT"] = a["ROADWINPCT"]
    g["ALTITUDE"] = h["TEAM"].isin(T.HIGH_ALTITUDE).astype(int)
    g["H2H"] = h["H2H"]; g["LASTMEET"] = h["LASTMEET"]
    g["GAMENUM"] = (h["GP"] + a["GP"]) / 2
    g["PLAYOFF"] = h["PLAYOFF"]
    g["ELO_PROB"] = 1 / (1 + 10 ** (-(h["ELO"] + ELO_HOME - a["ELO"]) / 400))
    g = g.copy()
    return g.reset_index().rename(columns={"index": "GAME_ID"}).sort_values(["DATE", "GAME_ID"]).reset_index(drop=True)


def elo_state_before(tg, date) -> dict:
    """Elo ratings of all teams after every game played before `date` (to start a shorter live run)."""
    tl = team_long(tg[pd.to_datetime(tg["GAME_DATE"]) < pd.Timestamp(date)])
    tl["FUTURE"] = 0
    return add_elo(tl).attrs.get("elo_state", {})


def build_features(tg, pg, sz=None, future=None, outs=None, elo_init=None, only_future=False):
    tl = team_long(tg)
    tl = add_future(tl, future)
    tl = add_elo(tl, elo_init)
    tl = add_team_rolling(tl)
    tl = add_standings(tl)
    tl = add_h2h(tl)
    tl = add_shots(tl, sz)
    tl, detail = add_availability(tl, pg, outs, only_future=only_future)
    return to_games(tl), detail, tl
