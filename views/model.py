import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from courtside import ui
from courtside.train import ART

ui.page_setup("Inside the model")
m = ui.meta()


@st.cache_data(show_spinner="Explaining every game...")
def all_shap():
    """SHAP of the backtest model for every game it never trained on (2025-26 and 2026-27 so far)."""
    g, sv = ui.test_games()
    P = ui.predictor()
    a = pd.read_parquet(os.path.join(ART, "all_games_features.parquet"))
    a = a[(a.SEASON > m["test_season"]) & (a.FUTURE == 0)] if "FUTURE" in a else a[a.SEASON > m["test_season"]]
    if len(a):
        X = a.reindex(columns=P.feats).astype(float)
        s2 = P.expl_test.shap_values(X); s2 = s2[1] if isinstance(s2, list) else s2
        sv = pd.concat([sv, pd.DataFrame(s2, index=a.GAME_ID, columns=P.feats)[sv.columns]])
        g = pd.concat([g, a], ignore_index=True)
    return g, sv


g, sv = all_shap()
st.title("Inside the model")
st.markdown("<div class='cs-muted'>The Game explainer shows why the model likes one team in <b>one</b> game. This page zooms out: across "
            "hundreds of games, which factors does the model lean on most, and in which direction? All games here were never used for "
            "training, so the patterns are what the model learned, not what it memorised.</div>", unsafe_allow_html=True)
f1, f2 = st.columns(2)
seas = f1.multiselect("Season", sorted(set(g.SEASON)), default=sorted(set(g.SEASON)))
TY = {"Regular Season": "Regular season", "PlayIn": "Play-in", "Playoffs": "Playoffs"}
typ = f2.multiselect("Games", [k for k in TY if k in set(g.SEASON_TYPE)], default=[k for k in TY if k in set(g.SEASON_TYPE)], format_func=TY.get)
g = g[g.SEASON.isin(seas) & g.SEASON_TYPE.isin(typ)]
sv = sv.loc[sv.index.intersection(g.GAME_ID)]
if not len(sv):
    st.info("No games for this selection."); st.stop()
st.caption(f"{len(sv):,} games")
t1, t2, t3 = st.tabs(["What matters most", "One factor up close", "Simple vs complex model"])

feats = list(sv.columns)
mean_abs = sv.abs().mean().sort_values(ascending=False)
with t1:
    st.caption("How far each factor pushes a typical prediction, in percentage points, averaged over all selected games. "
               "Longer bar = the model leans on it more. Direction differs per game.")
    top = (mean_abs.head(15)[::-1] * 0.244 * 100)        # log-odds -> % points near a 58% prediction
    fig = go.Figure(go.Bar(x=top.values, y=[ui.label(f) for f in top.index], orientation="h", marker_color=ui.HOME_C,
                           hovertemplate="%{y}: %{x:.1f} pts<extra></extra>"))
    fig.update_layout(height=40 + 28 * len(top), margin=dict(l=10, r=10, t=10, b=30), xaxis=dict(gridcolor=ui.GRID_C, title="Average push on the win chance (% points)"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

with t2:
    st.caption("Each dot is one game. Left-right: the factor's value (home minus away). Up = pushes toward the home team. "
               "An upward slope means 'more of this, better chances'.")
    f = st.selectbox("Factor", list(mean_abs.index), format_func=ui.label)
    x = g.set_index("GAME_ID").loc[sv.index, f]
    fig = go.Figure(go.Scatter(x=x, y=sv[f], mode="markers", marker=dict(size=6, color=ui.HOME_C, opacity=.45),
                               hovertemplate=f"{ui.label(f)} = %{{x:.2f}}<br>effect %{{y:+.3f}} log-odds<extra></extra>"))
    fig.add_hline(y=0, line_color=ui.GRID_C)
    fig.update_layout(height=380, xaxis=dict(title=f"{ui.label(f)} (home minus away)", gridcolor=ui.GRID_C),
                      yaxis=dict(title="Effect on home win log-odds (SHAP)", gridcolor=ui.GRID_C), margin=dict(l=10, r=10, t=10, b=30),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

with t3:
    st.caption("Two very different models trained on the same data. If both point the same way for a factor, that conclusion is robust. "
               "Right: factors that did not improve predictions on the 2024-25 season were dropped.")
    co = ui.csv("logit_coefs.csv")
    co = co.assign(abs=co.coef_per_sd.abs()).sort_values("abs").tail(15)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Logistic regression**", help="L1-regularised. Effect on the log-odds of a one-standard-deviation change.")
        fig = go.Figure(go.Bar(x=co.coef_per_sd, y=[ui.label(f) for f in co.feature], orientation="h",
                               marker_color=[ui.HOME_C if v > 0 else ui.AWAY_C for v in co.coef_per_sd],
                               hovertemplate="%{y}: %{x:+.3f} log-odds per SD<extra></extra>"))
        fig.update_layout(height=40 + 28 * len(co), margin=dict(l=10, r=10, t=10, b=30), xaxis=dict(gridcolor=ui.GRID_C),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with c2:
        pi = ui.csv("perm_importance.csv")
        st.markdown("**Feature pruning**", help="Permutation importance on the 2024-25 validation season. Features at or below zero did not help and were dropped.")
        pi["Kept"] = pi.feature.isin(m["features"])
        st.dataframe(pd.DataFrame({"Feature": pi.feature.map(ui.label), "Log-loss gain": pi.perm_importance, "Kept": pi.Kept}),
                     hide_index=True, width="stretch", height=420)
        st.caption(f"Validation log loss with all {len(m['all_features'])} features: {m['val_logloss_all']:.4f}; "
                   f"after pruning: {m['val_logloss_pruned']:.4f}.")
