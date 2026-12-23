"""Step 2: build one row per game, using only facts known BEFORE tipoff."""
import pandas as pd

K = 20            # how fast Elo ratings react to a result
HOME_ADV = 60     # home court, in Elo points
CARRYOVER = 0.75  # share of a team's rating kept between seasons
MEAN = 1500


def team_features(raw):
    """Rest and recent form, per team."""
    df = raw.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).copy()
    by_team = df.groupby(["TEAM_ID", "SEASON"])
    # Days since the last game, capped so season openers don't look extreme.
    df["rest"] = by_team["GAME_DATE"].diff().dt.days.clip(upper=7).fillna(7)
    df["b2b"] = (df["rest"] == 1).astype(int)
    # shift(1) is crucial: it leaves tonight's result out of tonight's average.
    df["form"] = by_team["PLUS_MINUS"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    ).fillna(0)
    return df


def to_games(df):
    """Join each game's home and away rows into a single row."""
    cols = ["GAME_ID", "TEAM_ABBREVIATION", "TEAM_ID", "PTS", "rest", "b2b", "form"]
    is_home = df["MATCHUP"].str.contains("vs.", regex=False)
    home = df[is_home][cols + ["GAME_DATE", "SEASON"]]
    away = df[~is_home][cols]
    # An inner join also drops neutral-site games that list no home team.
    games = home.merge(away, on="GAME_ID", suffixes=("_home", "_away"))
    games = games.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    games["home_win"] = (games["PTS_home"] > games["PTS_away"]).astype(int)
    games["b2b_diff"] = games["b2b_home"] - games["b2b_away"]
    games["rest_diff"] = games["rest_home"] - games["rest_away"]
    games["form_diff"] = games["form_home"] - games["form_away"]
    return games


def add_elo(games):
    """Record each team's rating before the game, then update it."""
    ratings, season, diffs, probs = {}, None, [], []
    for g in games.itertuples():
        if g.SEASON != season:
            ratings = {t: MEAN + CARRYOVER * (r - MEAN) for t, r in ratings.items()}
            season = g.SEASON
        h = ratings.get(g.TEAM_ID_home, MEAN)
        a = ratings.get(g.TEAM_ID_away, MEAN)
        p = 1 / (1 + 10 ** (-(h + HOME_ADV - a) / 400))
        diffs.append(h - a)
        probs.append(p)
        change = K * (g.home_win - p)
        ratings[g.TEAM_ID_home] = h + change
        ratings[g.TEAM_ID_away] = a - change
    return games.assign(elo_diff=diffs, elo_prob=probs)


def main():
    raw = pd.read_csv("data/games_raw.csv", dtype={"GAME_ID": str},
                      parse_dates=["GAME_DATE"])
    games = add_elo(to_games(team_features(raw)))
    games.to_csv("data/games.csv", index=False)
    print(f"Saved data/games.csv: {len(games)} games, "
          f"home teams won {games['home_win'].mean():.1%}")


if __name__ == "__main__":
    main()