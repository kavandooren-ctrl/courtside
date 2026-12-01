import streamlit as st
from courtside import ui

ui.page_setup("About")
m = ui.meta()
st.title("About Courtside")
st.markdown(f"""
**Question.** How close can an *explainable* machine-learning model get to the NBA betting market, and where do they disagree?

**Data.**
- Game results and betting lines 2008-2026: [Kaggle NBA Betting Data](https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024) (CC0).
- Box scores and player minutes: [Kaggle NBA Dataset, Box Scores and Stats](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) (CC0, built from NBA.com).
- Live schedule, DraftKings lines and the injury report: ESPN's public scoreboard API.
- Current data source for features: **{m['data_source']}**.

**Method.**
1. Every feature is computed only from games played *before* tip-off (no peeking at the result).
2. Features are home-minus-away differences so each explanation reads as "this favours the home/away team".
3. Model ladder: home-team-always → Elo only → L1 logistic regression → LightGBM. Train {m['train_seasons'][0]}–{m['train_seasons'][-1]},
   tune/prune on {m['val_season']}, test once on {m['test_season']}.
4. Explanations: SHAP (TreeExplainer), converted to percentage points; global importance, dependence plots and the logistic
   coefficients as a cross-check.

**Limits.** The market sees late injury news and lineup decisions; the model only sees the official injury report when you open the page.
Historical "injuries" are reconstructed from who actually played. Not betting advice.

Built with Python, scikit-learn, LightGBM, SHAP, Streamlit and Plotly, with an AI coding assistant, for the Vlerick Machine Learning course.
""")
