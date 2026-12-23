"""Step 4: append today's moneyline odds to data/odds_log.csv. Run it daily."""
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
LOG = Path("data/odds_log.csv")


def implied(american):
    """Turn American odds into a probability, with the book's fee still in it."""
    if american < 0:
        return -american / (-american + 100)
    return 100 / (american + 100)


def remove_vig(home_odds, away_odds):
    """Fair home win probability: rescale both sides so they sum to 1."""
    h, a = implied(home_odds), implied(away_odds)
    return h / (h + a)


def parse(events, now):
    rows = []
    for e in events:
        for book in e["bookmakers"]:
            for market in book["markets"]:
                if market["key"] != "h2h":
                    continue
                price = {o["name"]: o["price"] for o in market["outcomes"]}
                h, a = price[e["home_team"]], price[e["away_team"]]
                rows.append({
                    "logged_at": now, "tipoff": e["commence_time"],
                    "home": e["home_team"], "away": e["away_team"],
                    "book": book["key"], "home_odds": h, "away_odds": a,
                    "fair_home_prob": round(remove_vig(h, a), 4),
                })
    return pd.DataFrame(rows)


def main():
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise SystemExit("Set the ODDS_API_KEY environment variable first.")
    r = requests.get(URL, timeout=30, params={
        "apiKey": key, "regions": "us", "markets": "h2h", "oddsFormat": "american"})
    if not r.ok:  # avoid raise_for_status(): its message would print your key
        raise SystemExit(f"Odds API returned status {r.status_code}")
    df = parse(r.json(), datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if df.empty:
        raise SystemExit("No upcoming games with odds right now.")
    LOG.parent.mkdir(exist_ok=True)
    df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"Logged {len(df)} rows. Credits left: {r.headers.get('x-requests-remaining')}")


if __name__ == "__main__":
    main()