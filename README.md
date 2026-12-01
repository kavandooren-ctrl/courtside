# 🏀 Courtside

**Explainable NBA win probabilities, side by side with the betting market.**

Courtside predicts the winner of every NBA game, explains each prediction in plain English (SHAP), replays
games with a play-by-play win-probability model, and backtests itself honestly against the bookmakers' closing line.

| Page | What it shows |
| --- | --- |
| Tonight | Rotating jumbotron, one face per game: model % vs market, live win % during games (30 s refresh), Brussels + local tip-off |
| Team season | Every 2025-26+ game of a team: score, pre-game model %, market %, click through to the replay |
| Game explainer | SHAP waterfall in percentage points, logistic vs LightGBM vs market, What-if panel (rest days, players out) |
| In-game replay | Win-probability curve for any 2025-26 game, biggest swings, SHAP at any moment |
| Backtest vs bookmakers | Model ladder on the held-out 2025-26 season, calibration, where model and market disagree |
| How the model thinks | Global SHAP importance, dependence plots, logistic coefficients, feature pruning |
| What the numbers mean | Every metric in plain words, with how it is calculated |

## Results (2025-26 season, 1,322 games, never seen in training)

| Model | Log loss | Accuracy |
| --- | --- | --- |
| Home team always | 0.687 | 55.5% |
| Elo only | 0.602 | 68.2% |
| Logistic regression (31 features) | 0.583 | 68.2% |
| LightGBM (31 features) | 0.587 | 68.1% |
| Bookmakers (closing line) | 0.578 | 69.0% |

A scheduled GitHub Action (`.github/workflows/track_record.yml`) logs every pre-game prediction at 17:00 Brussels and the results the next day in `data/track_record.csv`.

## Data (all free)
- `data/nba_odds_2008_2026.csv`: scores, spreads, totals, moneylines, [Kaggle NBA Betting Data](https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024) (CC0)
- `data/kaggle_*`: team and player box scores 2013-2026 and play-by-play 2022-2026, [Kaggle NBA Dataset](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) (CC0), trimmed by `scripts/prepare_kaggle.py`
- Live: ESPN public scoreboard and injuries API

## Run it
```bash
pip install -r requirements.txt
python -m courtside.train      # features, model ladder, backtest, SHAP  (~5 min)
python -m courtside.ingame     # in-game model from play-by-play       (~3 min)
streamlit run app.py
```
Deploy: [share.streamlit.io](https://share.streamlit.io) → New app → this repo, branch `main`, file `app.py`, Python 3.13.

## Code map
- `courtside/features.py`: every pre-game feature, computed only from earlier games (Elo, standings, form, four factors, style, rest, travel, availability)
- `courtside/train.py`: model ladder, permutation-importance pruning, bootstrap test vs market, SHAP
- `courtside/ingame.py`: play-by-play win probability (LightGBM with monotone constraints)
- `courtside/predict.py`, `courtside/live.py`: tonight's slate from ESPN
- `views/`: Streamlit pages

Not betting advice. Built for the Vlerick Machine Learning course with an AI coding assistant.
