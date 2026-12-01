# How Courtside could get closer to (or beat) the bookmakers

## The bar to clear (seasons 2013-14 to 2025-26, `nba_odds_2008_2026.csv`)
- The spread favourite wins **68.5%** of games.
- The closing spread misses the final margin by **10.0 points** on average (MAE); the total misses by **14.1 points**.
- The home team covers **49.0%** of the time, so there's no simple home bias to exploit.
- To make money against the spread at -110 odds you need **>52.4%** correct picks. So the realistic goal is a *calibrated* model that matches the market on log-loss and finds a small edge in specific situations. It won't beat the market on every game.

## Where an edge can come from (most promising first)

1. **Availability, the biggest lever.** Who actually plays. From `kaggle_player`: minutes-weighted player ratings (rolling plus-minus, points per 36, or a simple RAPM from play-by-play), then the *missing value* when a starter or a high-minute player was absent in the last game (`comment` = DNP / Inactive). The market reacts to star injuries quickly, but less well to depth or rotation injuries.
2. **Schedule and fatigue.** Back-to-backs, 3 games in 4 nights, rest-day difference, road-trip length, time-zone changes, altitude (Denver/Utah), first game home after a long trip. All of these can be computed from dates and venues alone.
3. **Team strength done properly.** Elo with margin of victory, adjusted for home court; rolling offensive and defensive efficiency per 100 possessions from `kaggle_team` (possessions ≈ FGA − OREB + TOV + 0.44·FTA); four factors (eFG%, TOV%, ORB%, FT rate); shrink early-season numbers toward last season.
4. **Style matchups.** Pace × pace for totals; 3-point attempt rate vs opponent 3-point defence; rim attempts vs rim protection (shot `area` and `shotDistance` in play-by-play).
5. **Lineup and garbage-time cleaning.** Strip garbage time out of margins and plus-minus with play-by-play (score difference above about 20 late in the game). That gives a less noisy strength signal than final scores do.
6. **Market-aware features.** Use the market's own line as an input and model only the residual (actual margin − spread). Look for repeatable biases: big favourites, totals after high-scoring games, teams the public overrates (big-market teams), and late-season tanking or resting (`seasonWins`, `seed`).
7. **Situational / motivation.** Playoff seeding still at stake vs already locked, tanking teams, play-in race, the second game of a home-and-home series, revenge after a blowout.

## Data worth adding
- **Opening lines and line movement.** Opening→closing movement is a strong "sharp money" signal, and the residual against the *opening* line is easier to beat than the closing line.
- **Injury reports** (official NBA injury report PDFs, archived) to get availability before tip-off instead of inferring it after the game.
- **Moneylines for 2023-2026.** They're missing in our odds file; we can derive implied win probability from the spread meanwhile.
- **Travel distances** (arena coordinates, about 30 rows to type in).

## How to evaluate it honestly
- Walk-forward by season: train on seasons ≤ N, test on N+1. Never use random splits, because they leak future information.
- Metrics: log-loss and Brier score vs the probability implied by the market, a calibration plot, and the against-the-spread hit rate with a confidence interval. Also a simulated ROI with flat stakes and Kelly stakes on games where the edge exceeds a threshold.
- SHAP on the residual model explains *why* the model disagrees with the bookmaker on a given game. That's the "explainable" part of Courtside.
