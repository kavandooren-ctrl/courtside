import streamlit as st
from courtside import ui

ui.page_setup("About")
m = ui.meta()
st.title("About Courtside")
st.markdown("<div class='cs-big'>Can an <span style='color:#ffb000'>explainable</span> model keep up with the NBA betting market?</div>",
            unsafe_allow_html=True)
st.write("")
CARD = "<div class='cs-card'><div style='font-family:Oswald;text-transform:uppercase;color:#ffb000;letter-spacing:1px'>{}</div>{}</div>"
c = st.columns(3)
c[0].markdown(CARD.format("Data", f"""<ul style='margin:6px 0 0 -10px'>
<li><a href='https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores'>Box scores</a> 2013-2026 (CC0)</li>
<li><a href='https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024'>Betting lines</a> 2008-2026 (CC0)</li>
<li>ESPN live scores, odds, injuries</li></ul>"""), unsafe_allow_html=True)
c[1].markdown(CARD.format("Method", f"""<ul style='margin:6px 0 0 -10px'>
<li>Only pre-tip-off information</li><li>Home minus away features</li>
<li>Home always → Elo → logistic → LightGBM</li>
<li>Train {m['train_seasons'][0]}–{m['train_seasons'][-1]} · tune {m['val_season']} · test {m['test_season']}</li></ul>"""), unsafe_allow_html=True)
c[2].markdown(CARD.format("Explain", """<ul style='margin:6px 0 0 -10px'>
<li>SHAP waterfall per game</li><li>Global importance + pruning</li>
<li>Logistic coefficients as cross-check</li><li>Live drivers during games</li></ul>"""), unsafe_allow_html=True)
st.caption("Limits: the market sees late lineup news the model can't. Past absences are rebuilt from who actually played. Not betting advice. "
           "Built with Python, scikit-learn, LightGBM, SHAP, Streamlit and Plotly, with an AI coding assistant, for the Vlerick Machine Learning course.")

st.subheader("Method: what we chose, what the data decided")
c1, c2 = st.columns(2)
c1.markdown(CARD.format("Chosen by us (basketball sense + common practice)", """<ul style='margin:6px 0 0 -10px'>
<li>The ~40 candidate factors (Elo, form, rest, travel, players out, ...)</li>
<li>Exam design: train up to 2023-24, tune on 2024-25, test on 2025-26</li>
<li>The models to compare: home always → Elo → logistic → LightGBM</li>
<li>Elo settings copied from FiveThirtyEight (K=20, home court 100)</li>
<li>Windows like 'last 10 games' and the LightGBM tree size</li></ul>"""), unsafe_allow_html=True)
c2.markdown(CARD.format("Optimised from the data", f"""<ul style='margin:6px 0 0 -10px'>
<li>Every weight in both models (fitted on {m['n_train']:,} training games)</li>
<li>Regularisation strength of the logistic model: best of 5 values on 2024-25 (C={m['logit_C']})</li>
<li>Number of trees in LightGBM: stopped when 2024-25 stopped improving ({m['lgb_trees']} trees)</li>
<li>Which factors to keep: those that improved 2024-25 predictions ({len(m['features'])} of {len(m['all_features'])})</li>
<li>Player rating weights (ridge regression on plus-minus) and the spread-to-probability curve</li></ul>"""), unsafe_allow_html=True)
st.caption("The 2025-26 test season was used exactly once, at the end, so the reported scores are not tuned to it.")
