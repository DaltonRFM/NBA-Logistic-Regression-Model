# NBA Logistic Regression Model

A Python project that estimates NBA win probabilities, compares them with sportsbook odds, and tracks pretend bets to see whether the model can beat the market.

I built it to practice data science and statistics on real data, and to learn how sports betting works without risking money.

> **This is a learning project, not betting advice.** All bets are simulated, and there is no evidence that the model beats the market.

## How it works

1. **Collect** regular-season results from NBA.com, 2018-19 through 2025-26.
2. **Build features** using only information available before each game.
3. **Train** a logistic regression on older seasons and test it on newer ones.
4. **Log** current moneyline odds from several sportsbooks.
5. **Predict** upcoming games, record pretend bets, and score them once the games finish.

### Features

Each feature is the home team's value minus the away team's.

| Feature | Meaning |
|---|---|
| `elo_diff` | Team strength, from Elo ratings updated after every game |
| `form_diff` | Average point margin over the last 10 games |
| `rest_diff` | Days since the last game, capped at 7 |
| `b2b_diff` | Whether a team is playing on back-to-back days |

## Results

Trained on 5,829 games (2019-20 to 2023-24) and tested on 2,450 games (2024-25 and 2025-26). The 2018-19 season is used only to warm up the Elo ratings.

| Model | Accuracy | Log loss | Brier score |
|---|---|---|---|
| Home-win rate (baseline) | 54.9% | 0.6883 | 0.2476 |
| Elo only | 66.8% | 0.6119 | 0.2118 |
| **Logistic regression** | **67.4%** | **0.6041** | **0.2086** |

Lower is better for log loss and Brier score. Most of the improvement comes from Elo, with a small extra gain from the other features.

These results compare the model with simple baselines, not with sportsbooks. That comparison is being collected through paper betting.

## Setup

Requires Python 3 and a free API key from [The Odds API](https://the-odds-api.com) for steps 4 and 5.

```bash
git clone https://github.com/DaltonRFM/NBA-Logistic-Regression-Model.git
cd NBA-Logistic-Regression-Model
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
cd Project
pip install -r requirements.txt
```

## Usage

Run everything from the `Project` folder.

**Build and test the model:**

```bash
python 1_collect.py
python 2_features.py
python 3_model.py
```

**Track upcoming games (daily):**

```bash
export ODDS_API_KEY="your_key"      # PowerShell: $env:ODDS_API_KEY="your_key"
python 4_log_odds.py
python 5_paper_bets.py
```

Running `4_log_odds.py` again shortly before tipoff captures near-closing odds, which are used to judge the pretend bets.

## Files

| File | Purpose |
|---|---|
| `1_collect.py` | Downloads game results |
| `2_features.py` | Builds one row of pre-game features per game |
| `3_model.py` | Trains and tests the model, and saves a calibration chart |
| `4_log_odds.py` | Saves a snapshot of current sportsbook odds |
| `5_paper_bets.py` | Predicts games, records pretend bets, and keeps score |

Output is saved to `Project/data/`, which is not included in the repo!

## Limitations

- **No injury or lineup data.** Sportsbooks react to this news and the model can't.
- **Possible home-team lean.** In early predictions, the model often rated home teams higher than the market did. In testing, it also overrated the biggest home underdogs.
- **Small samples mislead.** Hundreds of bets are needed before a win-loss record says much about skill.

## Next steps

- Investigate the home-team lean using the training seasons
- Add injury and lineup data
- Compare the model's log loss with the market's over a full season

## Data sources

- Game results: NBA.com, through [`nba_api`](https://github.com/swar/nba_api)
- Odds: [The Odds API](https://the-odds-api.com)