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
