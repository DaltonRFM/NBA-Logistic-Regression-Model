"""Step 5: predict upcoming games, record PRETEND bets, and keep score.

Run it right after 4_log_odds.py. No real money is involved.
"""
import importlib
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Python can't "import" file names that start with a digit, so load them this way.
collect = importlib.import_module("1_collect")
features = importlib.import_module("2_features")
settings = importlib.import_module("3_model")

MIN_EDGE = 0.05       # only "bet" when expected profit is at least 5% of the stake
HOURS_AHEAD = 24      # only predict games starting this soon
MAX_ODDS_AGE = 3      # refuse to use odds older than this many hours
ODDS = Path("data/odds_log.csv")
BETS = Path("data/paper_bets.csv")
ALIASES = {"Los Angeles Clippers": "LA Clippers"}  # odds site name -> NBA.com name


def current_season(now):
    d = now.tz_convert("America/New_York")
    start = d.year if d.month >= 10 else d.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


def decimal(american):
    """Total returned per $1 staked, including the stake."""
    return 1 + (100 / -american if american < 0 else american / 100)


def load_results(season):
    """Saved past seasons, plus a fresh download of the current one."""
    past = pd.read_csv("data/games_raw.csv", dtype={"GAME_ID": str})
    past = past[past["SEASON"] != season]
    current = collect.fetch_season(season)
    current["SEASON"] = season
    current = current[current["WL"].isin(["W", "L"])]  # finished games only
    raw = pd.concat([past, current], ignore_index=True)
    raw["GAME_DATE"] = pd.to_datetime(raw["GAME_DATE"])
    return raw


def load_odds():
    odds = pd.read_csv(ODDS)
    odds["logged_at"] = pd.to_datetime(odds["logged_at"], utc=True)
    odds["tipoff"] = pd.to_datetime(odds["tipoff"], utc=True)
    odds = odds[odds["logged_at"] < odds["tipoff"]].copy()  # drop in-game odds
    odds["home"] = odds["home"].replace(ALIASES)
    odds["away"] = odds["away"].replace(ALIASES)
    # NBA.com dates games in US Eastern time.
    odds["date"] = odds["tipoff"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    return odds


def upcoming_games(odds, now):
    """One row per game: the market's probability and the best price per side."""
    fresh = odds[(odds["tipoff"] > now)
                 & (odds["tipoff"] <= now + pd.Timedelta(hours=HOURS_AHEAD))
                 & (odds["logged_at"] >= now - pd.Timedelta(hours=MAX_ODDS_AGE))]
    rows = []
    for (date, home, away), g in fresh.groupby(["date", "home", "away"]):
        g = g[g["logged_at"] == g["logged_at"].max()]
        h, a = g.loc[g["home_odds"].idxmax()], g.loc[g["away_odds"].idxmax()]
        rows.append({
            "date": date, "home": home, "away": away,
            "logged_at": g["logged_at"].max(),
            "market_prob": g["fair_home_prob"].mean(),
            "home_odds": h["home_odds"], "home_book": h["book"],
            "away_odds": a["away_odds"], "away_book": a["book"],
        })
    return pd.DataFrame(rows)


def predict(raw, games, season):
    """Add the model's home win probability to each upcoming game."""
    now_names = raw[raw["SEASON"] == season]
    ids = dict(zip(now_names["TEAM_NAME"], now_names["TEAM_ID"]))
    known = games["home"].isin(ids) & games["away"].isin(ids)
    for g in games[~known].itertuples():
        print(f"Skipping {g.away} at {g.home}: team name not recognized")
    games = games[known].reset_index(drop=True)
    if games.empty:
        return games

    # Add blank rows for upcoming games so they get exactly the same features.
    blanks = []
    for i, g in enumerate(games.itertuples()):
        for team, matchup in ((g.home, "vs."), (g.away, "@")):
            blanks.append({
                "GAME_ID": f"UP{i}", "TEAM_ID": ids[team], "TEAM_ABBREVIATION": team,
                "GAME_DATE": pd.Timestamp(g.date), "SEASON": season, "MATCHUP": matchup})
    table = pd.concat([raw, pd.DataFrame(blanks)], ignore_index=True)
    table = features.add_elo(features.to_games(features.team_features(table)))

    # Testing is done, so train on every finished season after the warm-up one.
    train = table[~table["SEASON"].isin(settings.WARMUP + [season])]
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[settings.FEATURES], train["home_win"])

    new = table.set_index("GAME_ID").loc[[f"UP{i}" for i in range(len(games))]]
    games["model_prob"] = model.predict_proba(new[settings.FEATURES])[:, 1]
    return games


def choose_bets(games):
    """Pretend to bet 1 unit when the model sees enough expected profit."""
    rows = []
    for g in games.to_dict("records"):
        home_edge = g["model_prob"] * decimal(g["home_odds"]) - 1
        away_edge = (1 - g["model_prob"]) * decimal(g["away_odds"]) - 1
        side = "home" if home_edge >= away_edge else "away"
        edge = max(home_edge, away_edge)
        rows.append({
            "date": g["date"], "home": g["home"], "away": g["away"],
            "logged_at": g["logged_at"],
            "model_prob": round(g["model_prob"], 4),
            "market_prob": round(g["market_prob"], 4),
            "bet": side if edge >= MIN_EDGE else "none",
            "odds": g[f"{side}_odds"], "book": g[f"{side}_book"],
            "edge": round(edge, 4),
        })
    return pd.DataFrame(rows)


def save_new(picks):
    """Add only games not already recorded, so old picks can't be rewritten."""
    old = pd.read_csv(BETS) if BETS.exists() else None
    if old is not None and not picks.empty:
        seen = set(zip(old["date"], old["home"]))
        picks = picks[[k not in seen for k in zip(picks["date"], picks["home"])]]
    if not picks.empty:
        picks.to_csv(BETS, mode="a", header=old is None, index=False)
    return len(picks)


def show(picks):
    print(f"\n{'Game':<48}{'Model':>7}{'Market':>8}  Pretend bet")
    for p in picks.itertuples():
        bet = "-"
        if p.bet != "none":
            team = p.home if p.bet == "home" else p.away
            bet = f"{team} {p.odds:+.0f} ({p.book}), edge {p.edge:.1%}"
        print(f"{p.away + ' at ' + p.home:<48}{p.model_prob:>7.1%}{p.market_prob:>8.1%}  {bet}")
    print("Model and Market are both the HOME team's chance of winning.")


def report(raw, odds):
    """Score every recorded game that has finished."""
    if not BETS.exists():
        return
    bets = pd.read_csv(BETS)
    home = raw[raw["MATCHUP"].str.contains("vs.", regex=False)]
    won = {(d.strftime("%Y-%m-%d"), t): int(r == "W")
           for d, t, r in zip(home["GAME_DATE"], home["TEAM_NAME"], home["WL"])}
    bets["home_win"] = [won.get(k) for k in zip(bets["date"], bets["home"])]
    done = bets.dropna(subset=["home_win"]).copy()
    print(f"\nScoreboard: {len(done)} games finished, {len(bets) - len(done)} pending")
    if done.empty:
        return

    y = done["home_win"].astype(int)
    print(f"  Log loss, all games (lower is better): "
          f"model {log_loss(y, done['model_prob'], labels=[0, 1]):.4f}, "
          f"market {log_loss(y, done['market_prob'], labels=[0, 1]):.4f}")

    placed = done[done["bet"] != "none"]
    if placed.empty:
        print("  No pretend bets settled yet")
        return
    profit, clv = [], []
    for b in placed.itertuples():
        hit = (b.bet == "home") == (b.home_win == 1)
        profit.append(decimal(b.odds) - 1 if hit else -1)
        # Closing line: the last odds logged before tipoff, if later than the bet.
        g = odds[(odds["date"] == b.date) & (odds["home"] == b.home)
                 & (odds["logged_at"] > pd.Timestamp(b.logged_at))]
        if not g.empty:
            p = g.loc[g["logged_at"] == g["logged_at"].max(), "fair_home_prob"].mean()
            clv.append((p if b.bet == "home" else 1 - p) * decimal(b.odds) - 1)
    wins = sum(x > 0 for x in profit)
    print(f"  Pretend bets: {wins}-{len(profit) - wins}, {sum(profit):+.2f} units "
          f"({sum(profit) / len(profit):+.1%} per bet)")
    if clv:
        print(f"  Edge against closing odds: {sum(clv) / len(clv):+.1%} over {len(clv)} bets")
    if len(profit) < 500:
        print("  Fewer than 500 bets: these results are still mostly luck")


def main(now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    if not ODDS.exists():
        raise SystemExit("No odds yet. Run 4_log_odds.py first.")
    season = current_season(now)
    print(f"Downloading {season} results...")
    raw = load_results(season)
    odds = load_odds()
    games = upcoming_games(odds, now)
    if not games.empty:
        games = predict(raw, games, season)
    if games.empty:
        print(f"No games in the next {HOURS_AHEAD} hours with fresh odds. "
              "If there should be, run 4_log_odds.py and try again.")
    else:
        picks = choose_bets(games)
        show(picks)
        print(f"Recorded {save_new(picks)} new games in {BETS}")
    report(raw, odds)


if __name__ == "__main__":
    main()