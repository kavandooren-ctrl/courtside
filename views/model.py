import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from courtside import ui

ui.page_setup("How the model thinks")
m = ui.meta(); g, sv = ui.test_games()
st.title("How the model thinks")
st.caption(f"Global explanations over all {len(g):,} games of the {m['test_season']} season.")

feats = list(sv.columns)
mean_abs = sv.abs().mean().sort_values(ascending=False)
st.subheader("What matters most")
st.markdown("Average size of each feature's push on the win probability (mean |SHAP|, in log-odds).")
top = mean_abs.head(15)[::-1]
fig = go.Figure(go.Bar(x=top.values, y=[ui.label(f) for f in top.index], orientation="h", marker_color=ui.HOME_C,
                       hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
fig.update_layout(height=40 + 28 * len(top), margin=dict(l=10, r=10, t=10, b=30), xaxis=dict(gridcolor=ui.GRID_C, title="mean |SHAP|"),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig, use_container_width=True)

st.subheader("How one factor moves the odds")
f = st.selectbox("Feature", list(mean_abs.index), format_func=ui.label)
x = g.set_index("GAME_ID").loc[sv.index, f]
fig = go.Figure(go.Scatter(x=x, y=sv[f], mode="markers", marker=dict(size=6, color=ui.HOME_C, opacity=.45),
                           hovertemplate=f"{ui.label(f)} = %{{x:.2f}}<br>effect %{{y:+.3f}} log-odds<extra></extra>"))
fig.add_hline(y=0, line_color=ui.GRID_C)
fig.update_layout(height=380, xaxis=dict(title=f"{ui.label(f)} (home minus away)", gridcolor=ui.GRID_C),
                  yaxis=dict(title="Effect on home win log-odds (SHAP)", gridcolor=ui.GRID_C), margin=dict(l=10, r=10, t=10, b=30),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig, use_container_width=True)
st.caption("Each dot is one game. Above zero helps the home team. A smooth upward line means 'more of this, better chances'.")

st.subheader("Do the simple and the complex model agree?")
co = ui.csv("logit_coefs.csv")
co = co.assign(abs=co.coef_per_sd.abs()).sort_values("abs").tail(15)
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Logistic regression** (L1-regularised): effect of a one-standard-deviation change.")
    fig = go.Figure(go.Bar(x=co.coef_per_sd, y=[ui.label(f) for f in co.feature], orientation="h",
                           marker_color=[ui.HOME_C if v > 0 else ui.AWAY_C for v in co.coef_per_sd],
                           hovertemplate="%{y}: %{x:+.3f} log-odds per SD<extra></extra>"))
    fig.update_layout(height=40 + 28 * len(co), margin=dict(l=10, r=10, t=10, b=30), xaxis=dict(gridcolor=ui.GRID_C),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    pi = ui.csv("perm_importance.csv")
    st.markdown("**Feature pruning**: permutation importance on the 2024-25 validation season. "
                "Features at or below zero did not help and were dropped.")
    pi["Kept"] = pi.feature.isin(m["features"])
    st.dataframe(pd.DataFrame({"Feature": pi.feature.map(ui.label), "Log-loss gain": pi.perm_importance, "Kept": pi.Kept}),
                 hide_index=True, use_container_width=True, height=420)
    st.caption(f"Validation log loss with all {len(m['all_features'])} features: {m['val_logloss_all']:.4f}; "
               f"after pruning: {m['val_logloss_pruned']:.4f}.")
