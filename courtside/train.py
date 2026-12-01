"""Train the model ladder, backtest it against the bookmakers, prune features, explain with SHAP.

python -m courtside.train      -> writes everything the app needs into artifacts/
"""
import json, os, time, warnings
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from sklearn.inspection import permutation_importance
from . import features as F
from .odds import load_odds, odds_as_teamlog, attach_market

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, ART = os.path.join(ROOT, "data"), os.path.join(ROOT, "artifacts")
FIRST_SEASON = "2013-14"                       # warm-up season for Elo / rolling stats
TRAIN = [f"{y}-{str(y + 1)[2:]}" for y in range(2014, 2024)]
VAL, TEST = "2024-25", "2025-26"


def load_sources():
    odds = load_odds(os.path.join(DATA, "nba_odds_2008_2026.csv"))
    tpath, ppath, spath = (os.path.join(DATA, f) for f in ["gamelog_T.csv.gz", "gamelog_P.csv.gz", "shot_zones.csv.gz"])
    kt, kp = os.path.join(DATA, "kaggle_team.csv.gz"), os.path.join(DATA, "kaggle_player.csv.gz")
    if os.path.exists(kt):
        from . import kaggle
        tg = kaggle.team_log(kt)
        tg, n = kaggle.fill_missing_games(tg, odds_as_teamlog(odds[odds.season >= 2014]))
        pg = kaggle.player_log(kp) if os.path.exists(kp) else None
        tg = tg[tg["SEASON"] >= FIRST_SEASON]
        if pg is not None:
            pg = pg[pg["SEASON"] >= FIRST_SEASON]
        return odds, tg, pg, None, f"Kaggle box scores + player minutes ({n} games filled from the odds file)"
    if os.path.exists(tpath):
        tg = pd.read_csv(tpath, dtype={"GAME_ID": str}); src = "box scores"
    else:
        tg = odds_as_teamlog(odds); src = "scores only (odds file)"
    pg = pd.read_csv(ppath, dtype={"GAME_ID": str}) if os.path.exists(ppath) else None
    sz = pd.read_csv(spath, dtype={"GAME_ID": str}) if os.path.exists(spath) else None
    tg = tg[tg["SEASON"] >= FIRST_SEASON]
    if pg is not None:
        pg = pg[pg["SEASON"] >= FIRST_SEASON]
    return odds, tg, pg, sz, src


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p), "accuracy": float(((p > .5) == y).mean()),
            "auc": roc_auc_score(y, p), "n": int(len(y))}


def boot_diff(y, p1, p2, n=1000, seed=0):
    """95% CI of log-loss(p1) - log-loss(p2) by bootstrapping games."""
    rng = np.random.default_rng(seed)
    l1 = -(y * np.log(np.clip(p1, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p1, 1e-6, 1)))
    l2 = -(y * np.log(np.clip(p2, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p2, 1e-6, 1)))
    d = l1 - l2
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def calib(y, p, bins=10):
    b = pd.cut(p, np.linspace(0, 1, bins + 1), include_lowest=True)
    t = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True)


LGB_PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=2000, num_leaves=8, min_child_samples=80,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, random_state=0)


def fit_lgb(Xtr, ytr, Xva, yva, params=None):
    m = lgb.LGBMClassifier(**(params or LGB_PARAMS))
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def logit_model(C=0.1):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=2000))


def main():
    t0 = time.time(); os.makedirs(ART, exist_ok=True)
    odds, tg, pg, sz, src = load_sources()
    print(f"data source: {src}; team rows {len(tg)}")
    games, _, _ = F.build_features(tg, pg, sz)
    games = attach_market(games, odds)
    games = games[(games.FUTURE == 0) & games.HOME_WIN.notna() & (games.SEASON >= TRAIN[0])].copy()
    games.to_parquet(os.path.join(ART, "all_games_features.parquet"))
    print(f"features built in {time.time() - t0:.0f}s: {len(games)} games, market matched "
          f"{games.MARKET_PROB.notna().mean():.1%}")

    feats = [f for f in F.FEATURES if f in games and games.loc[games.SEASON.isin(TRAIN), f].notna().mean() > 0.5
             and games.loc[games.SEASON.isin(TRAIN), f].nunique() > 1]
    tr, va, te = (games[games.SEASON.isin(TRAIN)], games[games.SEASON == VAL], games[games.SEASON == TEST])
    ytr, yva, yte = tr.HOME_WIN.values, va.HOME_WIN.values, te.HOME_WIN.values

    # -------- pruning on the validation season (LightGBM permutation importance)
    m_all = fit_lgb(tr[feats], ytr, va[feats], yva)
    pi = permutation_importance(m_all, va[feats], yva, scoring="neg_log_loss", n_repeats=10, random_state=0)
    imp = pd.DataFrame({"feature": feats, "perm_importance": pi.importances_mean, "perm_std": pi.importances_std}) \
        .sort_values("perm_importance", ascending=False)
    keep = imp.loc[imp.perm_importance > 0, "feature"].tolist()
    m_keep = fit_lgb(tr[keep], ytr, va[keep], yva)
    ll_all = log_loss(yva, m_all.predict_proba(va[feats])[:, 1]); ll_keep = log_loss(yva, m_keep.predict_proba(va[keep])[:, 1])
    final_feats = keep if ll_keep <= ll_all + 0.001 else feats
    print(f"pruning: {len(feats)} -> {len(keep)} features, val logloss {ll_all:.4f} -> {ll_keep:.4f}; using {len(final_feats)}")

    # -------- the ladder, refit on train+val, evaluated once on test
    trva = pd.concat([tr, va]); ytrva = trva.HOME_WIN.values
    preds = {}
    preds["Home team always (base rate)"] = np.full(len(te), ytrva.mean())
    elo = LogisticRegression().fit(trva[["D_ELO"]].fillna(0), ytrva)
    preds["Elo only (logistic)"] = elo.predict_proba(te[["D_ELO"]].fillna(0))[:, 1]
    best_c, best_ll = None, 9
    for C in [0.01, 0.03, 0.1, 0.3, 1.0]:
        lm = logit_model(C).fit(tr[final_feats], ytr)
        ll = log_loss(yva, lm.predict_proba(va[final_feats])[:, 1])
        if ll < best_ll: best_c, best_ll = C, ll
    logit = logit_model(best_c).fit(trva[final_feats], ytrva)
    preds["Logistic regression (all features)"] = logit.predict_proba(te[final_feats])[:, 1]
    n_iter = m_keep.best_iteration_ or 300
    params = dict(LGB_PARAMS, n_estimators=int(n_iter * 1.1))
    gbm = lgb.LGBMClassifier(**params).fit(trva[final_feats], ytrva)
    preds["LightGBM (all features)"] = gbm.predict_proba(te[final_feats])[:, 1]
    mk = te.MARKET_PROB.notna().values
    rows = []
    for name, p in preds.items():
        r = metrics(yte[mk], p[mk]); r["model"] = name; rows.append(r)
    r = metrics(yte[mk], te.MARKET_PROB.values[mk]); r["model"] = "Bookmakers (closing line)"; rows.append(r)
    mt = pd.DataFrame(rows)[["model", "log_loss", "brier", "accuracy", "auc", "n"]]
    print(mt.round(4).to_string(index=False))
    diff = boot_diff(yte[mk], preds["LightGBM (all features)"][mk], te.MARKET_PROB.values[mk])
    diff_lr = boot_diff(yte[mk], preds["Logistic regression (all features)"][mk], te.MARKET_PROB.values[mk])

    # -------- SHAP for the test season
    expl = shap.TreeExplainer(gbm)
    sv = expl.shap_values(te[final_feats])
    sv = sv[1] if isinstance(sv, list) else sv
    base = float(np.atleast_1d(expl.expected_value)[-1])

    # -------- production model: all seasons up to today
    prod = lgb.LGBMClassifier(**params).fit(games[final_feats], games.HOME_WIN.values)
    prod_logit = logit_model(best_c).fit(games[final_feats], games.HOME_WIN.values)

    # -------- save
    te = te.copy()
    for name, p in preds.items():
        te["P_" + name.split(" ")[0].upper()] = p
    te["P_MODEL"] = preds["LightGBM (all features)"]; te["P_LOGIT"] = preds["Logistic regression (all features)"]
    keep_cols = ["GAME_ID", "DATE", "SEASON", "SEASON_TYPE", "HOME_TEAM", "AWAY_TEAM", "HOME_PTS", "AWAY_PTS", "HOME_WIN",
                 "MARKET_PROB", "MARKET_SRC", "HOME_LINE", "P_MODEL", "P_LOGIT", "P_ELO", "ELO_PROB"] + final_feats + \
                [c for c in te.columns if c.startswith(("H_", "A_")) and c[2:] in F.TEAM_FEATS]
    te[[c for c in dict.fromkeys(keep_cols) if c in te]].to_parquet(os.path.join(ART, "test_games.parquet"))
    pd.DataFrame(sv, columns=final_feats, index=te.GAME_ID).to_parquet(os.path.join(ART, "test_shap.parquet"))
    lr = logit[-1]; sc = logit[1]
    coefs = pd.DataFrame({"feature": final_feats, "coef_per_sd": lr.coef_[0], "mean": sc.mean_, "sd": sc.scale_})
    coefs.to_csv(os.path.join(ART, "logit_coefs.csv"), index=False)
    imp.to_csv(os.path.join(ART, "perm_importance.csv"), index=False)
    mt.to_csv(os.path.join(ART, "metrics.csv"), index=False)
    cal = {k: calib(yte[mk], p[mk]).to_dict("list") for k, p in
           [("LightGBM", preds["LightGBM (all features)"]), ("Logistic", preds["Logistic regression (all features)"]),
            ("Bookmakers", te.MARKET_PROB.values)]}
    meta = {"data_source": src, "features": final_feats, "all_features": feats, "dropped": [f for f in feats if f not in final_feats],
            "val_logloss_all": ll_all, "val_logloss_pruned": ll_keep, "logit_C": best_c, "lgb_trees": int(params["n_estimators"]),
            "shap_base_logodds": base, "train_seasons": TRAIN, "val_season": VAL, "test_season": TEST,
            "lgb_minus_market_logloss": diff, "logit_minus_market_logloss": diff_lr, "calibration": cal,
            "spread_fit": list(odds.attrs.get("spread_fit", [])), "home_rate": float(ytrva.mean()),
            "built": pd.Timestamp.utcnow().isoformat(), "n_train": int(len(trva))}
    json.dump(meta, open(os.path.join(ART, "meta.json"), "w"), indent=1, default=float)
    json.dump(F.elo_state_before(tg, "2025-10-01"), open(os.path.join(ART, "elo_state_2025-10-01.json"), "w"))
    joblib.dump({"gbm": prod, "logit": prod_logit, "gbm_test": gbm, "logit_test": logit, "features": final_feats, "elo": elo}, os.path.join(ART, "models.joblib"))
    print(f"done in {time.time() - t0:.0f}s; lgb-market logloss diff {diff}")


if __name__ == "__main__":
    main()
