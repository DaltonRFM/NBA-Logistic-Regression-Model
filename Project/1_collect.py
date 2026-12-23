"""Step 1: download NBA game results and save them to data/games_raw.csv."""
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22",
           "2022-23", "2023-24", "2024-25", "2025-26"]
DATA = Path("data")


def fetch_season(season, tries=3):
    """Return one row per team per game. Retries because NBA.com often times out."""
    for attempt in range(1, tries + 1):
        try:
            return leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                timeout=60,
            ).get_data_frames()[0]
        except Exception as err:
            print(f"  attempt {attempt} failed: {err}")
            if attempt == tries:
                raise
            time.sleep(5 * attempt)


def main():
    DATA.mkdir(exist_ok=True)
    frames = []
    for season in SEASONS:
        cache = DATA / f"raw_{season}.csv"
        if cache.exists():  # don't download the same season twice
            df = pd.read_csv(cache, dtype={"GAME_ID": str})
        else:
            print(f"Downloading {season}...")
            df = fetch_season(season)
            df["SEASON"] = season
            df.to_csv(cache, index=False)
            time.sleep(2)  # be polite to the server
        print(f"{season}: {df['GAME_ID'].nunique()} games")
        frames.append(df)
    pd.concat(frames).to_csv(DATA / "games_raw.csv", index=False)
    print("Saved data/games_raw.csv")


if __name__ == "__main__":
    main()