"""What the numbers mean: every metric in plain words, with how it is calculated."""
import html
import streamlit as st
from courtside import ui

ui.page_setup("Glossary")
st.title("What the numbers mean")

# (term, what it tells you, how we calculate it)
G = {
    "Predictions": [
        ("Win probability", "How likely the home team is to win, according to our model.",
         "A model trained on 10 seasons of games turns the pre-game feature differences into a number between 0 and 100%."),
        ("Market probability", "What the bookmakers think.",
         "From the moneyline odds with the bookmaker's margin removed. Where only a point spread exists, we convert the spread "
         "with a curve fitted on how often teams with that spread actually won in past seasons."),
        ("Fair market conversion", "Turning a point spread into a win chance without adding our own bias.",
         "Instead of a textbook formula, we fit a logistic curve on ~10,000 past games: for each spread, how often did the "
         "favourite win? That curve is honest by construction, so the comparison with our model is fair."),
        ("Edge", "Where we disagree with the bookmakers.",
         "Model probability minus market probability, in percentage points. +6 means we rate the team 6 points higher than the market."),
        ("Live win probability", "The chance to win during a game, updated every 30 seconds.",
         "A second model that uses the current score margin, time left, possession and the pre-game estimate."),
        ("Brussels / local time", "Tip-off in Belgium and in the home arena's own time zone.", "From ESPN's UTC start time."),
    ],
    "Model scores": [
        ("Accuracy", "How often the favourite we picked actually won.", "Games where the team above 50% won, divided by all games."),
        ("Log loss", "How good the probabilities are, not just the picks. Lower is better.",
         "Average of −log(probability given to the team that won). Saying 90% and being wrong costs much more than saying 55%. "
         "Coin flip = 0.693."),
        ("Brier score", "Another probability score. Lower is better.", "Average of (probability − outcome)², with outcome 1 or 0. Coin flip = 0.25."),
        ("AUC", "How well the model ranks games from most to least likely home win.",
         "Chance that a random home win got a higher probability than a random home loss. 0.5 = random, 1 = perfect."),
        ("Calibration", "Do 70% predictions come true 70% of the time?",
         "Group games by predicted probability and compare with the actual win rate in each group."),
        ("Confidence interval", "Whether a difference with the market is real or noise.",
         "Resample the test games 1,000 times (bootstrap) and look at the middle 95% of the log-loss differences."),
        ("Train / validation / test", "Honest testing.",
         "Learn on 2014-15 to 2023-24, tune on 2024-25, and report on 2025-26, which the model never saw."),
    ],
    "Team strength": [
        ("Elo rating", "A single strength number per team, used by FiveThirtyEight for NBA forecasts.",
         "Everyone starts near 1500. After each game the winner takes points from the loser: more for an upset or a big win "
         "(K=20, home court worth 100 points). Between seasons ratings move 25% back toward average."),
        ("Net rating", "Points scored minus points allowed per 100 possessions.",
         "Per-100-possessions removes the effect of pace. We use the last 10 games and the season so far."),
        ("Offense / defense rating", "Points scored (offense) or allowed (defense) per 100 possessions.",
         "Possessions ≈ shots + 0.44 × free throws − offensive rebounds + turnovers."),
        ("Pace", "How many possessions a team plays per 48 minutes.", "Average of both teams' possessions, last 10 games."),
        ("Four factors", "The four things that decide basketball games.",
         "Shooting (eFG% = (FG + 0.5 × 3PM) / FGA), turnover rate, offensive rebound rate and free-throw rate (FTA / FGA)."),
        ("3-point luck", "Whether a team or its opponents have shot unusually well or badly from three.",
         "Season-to-date 3P% minus league average, pulled toward the average for small samples. 3P% swings are mostly noise, so they tend to revert."),
        ("Standings", "Season win %, conference rank, games behind the play-in spot.", "From results before the game."),
        ("Out of the race", "Teams that have little left to play for.", "55+ games played, 5+ games behind the play-in, not in the playoffs."),
        ("Style", "3-point rate, paint points, fast breaks, bench share, assisted baskets, second chances.", "Average of the last 10 games."),
        ("Home / road record", "How the home team does at home and the away team on the road.", "Win % this season, in those venues only."),
    ],
    "Schedule": [
        ("Rest days", "Days since the previous game.", "Capped at 7; back-to-back = 0 days rest."),
        ("Games in last 7 days", "Recent workload.", "Count of games in the 7 days before tip-off."),
        ("Travel (km, last 10 days)", "Fatigue from flying.", "Distance between arenas of consecutive games, summed over the last 10 days."),
        ("Point in season", "Early-season numbers are less reliable.", "Average games played by both teams."),
    ],
    "Players": [
        ("Player rating", "Points per 48 minutes a player adds to his team's margin.",
         "We let the data choose the weights: a ridge regression predicts each player-season's on-court plus-minus from his box "
         "score per 48 minutes (points, rebounds, assists, steals, turnovers, ...). Each player's rating is his last 30 games, "
         "pulled toward a below-average −2 until he has played about 400 minutes."),
        ("Strength of available players", "How good the players who will actually play are.",
         "Sum of rating × usual minutes / 48 over the rotation players (12+ minutes a game) who are available."),
        ("Rotation minutes missing", "How much of the usual rotation is out.", "Usual minutes of injured players divided by 240."),
        ("Impact of missing players", "How much quality is out.", "Sum of positive ratings × usual minutes of players listed out."),
        ("Injury list", "Who is out tonight.", "ESPN's injury report; players marked 'Out' are removed."),
    ],
    "Explanations": [
        ("SHAP value", "How much one feature pushed this prediction up or down.",
         "Shapley values from game theory: each feature's fair share of the gap between the average prediction and this one. "
         "The bars in the waterfall add up exactly to the final probability."),
        ("Permutation importance", "Which features the model really needs.",
         "Shuffle one feature on the validation season and measure how much log loss gets worse. Features that don't matter were removed."),
        ("In-game drivers", "Why the live probability is what it is.",
         "SHAP on the in-game model, grouped into score margin, time left, pre-game team strength and possession."),
        ("Swing", "How much one play moved the win probability.", "Change in win probability from the previous play, in points."),
    ],
}

q = st.text_input("Search", placeholder="e.g. Elo, log loss, rating", label_visibility="collapsed").strip().lower()
tabs = st.tabs(list(G)) if not q else [st.container()]
groups = G.items() if not q else [("all", [t for v in G.values() for t in v if q in " ".join(t).lower()])]
for tab, (_, items) in zip(tabs, groups):
    with tab:
        cols = st.columns(2)
        for i, (term, what, how) in enumerate(items):
            cols[i % 2].markdown(
                f"<div class='cs-card'><div style='font-family:Oswald;text-transform:uppercase;color:#ffb000;letter-spacing:1px'>"
                f"{html.escape(term)}</div><div style='margin:4px 0 6px'>{html.escape(what)}</div>"
                f"<div class='cs-muted'>{html.escape(how)}</div></div>", unsafe_allow_html=True)
        if not items:
            st.caption("Nothing found.")
