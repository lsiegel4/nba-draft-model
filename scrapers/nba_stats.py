"""
Fetches the raw NBA.com (stats.nba.com) data used to build NBA outcome labels
for every player, drafted or undrafted.

Run this yourself: nba.com's robots.txt disallows Anthropic's agents, so Claude
does not fetch from it.

Four sources, all through nba_api:
  1. LeagueGameLog, players — every player's box score in every regular-season
     game. One request per season.
  2. LeagueGameLog, teams — every team's box score in every game. Opponent
     totals come from pairing the two rows of each GAME_ID. One request per season.
  3. DraftHistory — every draft pick with its NBA PERSON_ID. One request.
  4. PlayerIndex (historical) — every player in league history with college,
     draft year/round/pick and first/last season. This is how undrafted players
     get linked back to their college records. One request.

Box score metrics (BPM, VORP, WS) are computed from these files later; nothing
here is derived.

Output: data/raw/nba_player_games_{SEASON_END}.csv  (e.g. 2018 = 2017-18)
        data/raw/nba_team_games_{SEASON_END}.csv
        data/raw/nba_draft_history.csv
        data/raw/nba_player_index.csv

Usage:
    python scrapers/nba_stats.py                        # seasons 2008-09 .. 2025-26
    python scrapers/nba_stats.py --seasons 2027 --force # re-fetch the in-progress season
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import DraftHistory, LeagueGameLog, PlayerIndex

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DATA_RAW, NBA_STATS_DELAY_SECONDS

# Season-end years: 2009 = 2008-09 (first season of the 2008 draft class)
# through 2026 = 2025-26 (last completed season). 2026-27 is in progress.
DEFAULT_SEASONS = list(range(2009, 2027))

TIMEOUT_SECONDS = 60
RETRY_WAITS = [5, 20, 60]  # stats.nba.com times out often; back off before retrying


def _season_str(season_end: int) -> str:
    """2018 → '2017-18'."""
    return f"{season_end - 1}-{str(season_end)[2:]}"


def _fetch(make_endpoint, label: str) -> pd.DataFrame:
    """Call an nba_api endpoint with retries; return its first result set."""
    for attempt, wait in enumerate([0] + RETRY_WAITS):
        if wait:
            print(f"    retry {attempt} for {label} in {wait}s …", flush=True)
            time.sleep(wait)
        try:
            return make_endpoint().get_data_frames()[0]
        except Exception as e:  # timeouts, connection resets, bad JSON
            print(f"    {label}: {type(e).__name__}: {e}")
    raise RuntimeError(f"Giving up on {label} after {len(RETRY_WAITS) + 1} attempts")


def fetch_game_logs(season_end: int, force: bool = False) -> None:
    season = _season_str(season_end)
    for kind, flag in (("player", "P"), ("team", "T")):
        path = DATA_RAW / f"nba_{kind}_games_{season_end}.csv"
        if path.exists() and not force:
            continue
        df = _fetch(
            lambda: LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation=flag,
                timeout=TIMEOUT_SECONDS,
            ),
            f"{season} {kind} games",
        )
        df["season_end"] = season_end
        df.to_csv(path, index=False)
        print(f"  {season} {kind} games: {len(df):,} rows → {path.name}")
        time.sleep(NBA_STATS_DELAY_SECONDS)


def fetch_draft_history(force: bool = False) -> None:
    path = DATA_RAW / "nba_draft_history.csv"
    if path.exists() and not force:
        return
    df = _fetch(lambda: DraftHistory(league_id="00", timeout=TIMEOUT_SECONDS), "draft history")
    df.to_csv(path, index=False)
    print(f"  draft history: {len(df):,} picks → {path.name}")
    time.sleep(NBA_STATS_DELAY_SECONDS)


def fetch_player_index(force: bool = False) -> None:
    path = DATA_RAW / "nba_player_index.csv"
    if path.exists() and not force:
        return
    df = _fetch(
        lambda: PlayerIndex(historical_nullable="1", timeout=TIMEOUT_SECONDS),
        "player index",
    )
    df.to_csv(path, index=False)
    print(f"  player index: {len(df):,} players → {path.name}")
    time.sleep(NBA_STATS_DELAY_SECONDS)


def run(seasons: list[int], force: bool = False) -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    fetch_draft_history(force)
    fetch_player_index(force)
    for season_end in seasons:
        fetch_game_logs(season_end, force)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch raw NBA.com data for outcome labels")
    parser.add_argument("--seasons", nargs="+", type=int, default=DEFAULT_SEASONS,
                        help="Season-end years (2018 = 2017-18)")
    parser.add_argument("--force", action="store_true", help="Re-fetch files that already exist")
    args = parser.parse_args()
    run(args.seasons, force=args.force)
