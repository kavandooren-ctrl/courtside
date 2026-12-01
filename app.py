"""Courtside entry point: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Courtside", page_icon="🏀", layout="wide")
pg = st.navigation([
    st.Page("views/tonight.py", title="Tonight", icon="🏀", default=True),
    st.Page("views/explainer.py", title="Game explainer", icon="🔍"),
    st.Page("views/team.py", title="Team records", icon="📅"),
    st.Page("views/ingame.py", title="In-game replay", icon="⏱️"),
    st.Page("views/backtest.py", title="Backtest vs bookmakers", icon="📊"),
    st.Page("views/model.py", title="Inside the model", icon="🧠"),
    st.Page("views/glossary.py", title="Glossary", icon="📖"),
    st.Page("views/about.py", title="About", icon="ℹ️"),
])
pg.run()
