"""
Pulls player season shooting splits from CollegeBasketballData.com (CBBD).

Endpoint: GET /stats/player/shooting/season?season=YYYY&conference=ABBR, one call
per conference per season (season = ending year: 2026 means 2025-26). The
conferences that existed in each season come from one call to /conferences/history.

Each row is one player-team-season, built from play-by-play shot events:
dunks, layups, tipIns, twoPointJumpers, threePointJumpers and freeThrows
(made / attempted, and assisted makes for dunks, layups and both jumper types),
plus trackedShots, assistedPct (share of made field goals that were assisted)
and freeThrowRate.

Auth: the API key comes from the CBBD_API_KEY environment variable and is never
written to disk. The free tier allows 1,000 calls a month, shared with
CollegeFootballData.com. Raw responses are cached per conference-season, so a
rerun only requests what is missing (--offline rebuilds the CSV from the cache
with no requests). CBBD's terms allow model training and private caching but
not redistributing the raw data.

NOT USED BY ANY MODEL. Shot-type features built from this data did not improve
the hurdle model in forward CV (December 2026). If you revisit it:
  - 2008-2013 is unusable: missed jumpers and all free throws are absent. Use 2014+.
  - Some players who reached the NBA (e.g. Bam Adebayo, Mo Bamba) have no rows, and
    are missing about twice as often as other players, so a missing value leaks the
    label. Drop unmatched players instead of leaving NaN.

Output: data/raw/cbbd/conference_history.json
        data/raw/cbbd/shooting/shooting_{season}_{conf}.json   (raw responses)
        data/processed/cbbd_shooting_all.csv                   (one row per player-team-season)

Usage:
    CBBD_API_KEY=... python scrapers/cbbd_shooting.py                  # seasons 2008-2026
    CBBD_API_KEY=... python scrapers/cbbd_shooting.py --seasons 2026
    python scrapers/cbbd_shooting.py --offline                         # rebuild the CSV from the cache
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DATA_PROCESSED, DATA_RAW

API_URL = "https://api.collegebasketballdata.com"
CACHE_DIR = DATA_RAW / "cbbd"
SHOOTING_DIR = CACHE_DIR / "shooting"
DEFAULT_SEASONS = list(range(2008, 2027))
DELAY_SECONDS = 0.5        # between requests; the terms ask clients not to poll excessively
MIN_CALLS_LEFT = 25        # stop before the monthly quota runs out completely
SHOT_TYPES = ["dunks", "layups", "tipIns", "twoPointJumpers", "threePointJumpers", "freeThrows"]


class QuotaExhausted(RuntimeError):
    pass


def _session(api_key: str) -> requests.Session:
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
    return session


def _get(session: requests.Session, path: str, params: dict | None = None, retries: int = 4):
    for attempt in range(retries + 1):
        try:
            resp = session.get(f"{API_URL}{path}", params=params, timeout=60)
            if resp.status_code < 500:
                break
            error = f"HTTP {resp.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            error = type(e).__name__
        if attempt == retries:
            raise RuntimeError(f"{path} {params}: {error} after {retries + 1} attempts")
        wait = 5 * 2 ** attempt
        print(f"    {error} on {path} {params} — retrying in {wait}s")
        time.sleep(wait)
    if resp.status_code == 429:
        raise QuotaExhausted(f"HTTP 429 on {path} {params}: monthly quota or concurrency limit reached")
    resp.raise_for_status()
    remaining = resp.headers.get("X-CallLimit-Remaining")
    if remaining is not None and int(remaining) < MIN_CALLS_LEFT:
        raise QuotaExhausted(f"only {remaining} calls left this month; stopping")
    return resp.json()


def conference_history(session: requests.Session | None) -> list[dict]:
    """Every conference with its member teams' start/end seasons (cached after the first call)."""
    path = CACHE_DIR / "conference_history.json"
    if path.exists():
        return json.loads(path.read_text())
    if session is None:
        raise FileNotFoundError(f"{path} not cached; run without --offline first")
    history = _get(session, "/conferences/history")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history))
    return history


def conferences_in(history: list[dict], season: int) -> list[str]:
    """Abbreviations of the conferences with at least one member team in this season."""
    active = []
    for conf in history:
        for team in conf["teams"]:
            if team["startSeason"] <= season and (team["endSeason"] is None or team["endSeason"] >= season):
                active.append(conf["abbreviation"])
                break
    return sorted(active)


def fetch_season(session: requests.Session, history: list[dict], season: int) -> int:
    """Cache every conference's shooting splits for one season; return the number of API calls made."""
    SHOOTING_DIR.mkdir(parents=True, exist_ok=True)
    calls = 0
    for conf in conferences_in(history, season):
        path = SHOOTING_DIR / f"shooting_{season}_{conf}.json"
        if path.exists():
            continue
        rows = _get(session, "/stats/player/shooting/season", {"season": season, "conference": conf})
        path.write_text(json.dumps(rows))
        calls += 1
        time.sleep(DELAY_SECONDS)
    return calls


def flatten(rows: list[dict]) -> pd.DataFrame:
    """Raw shooting rows → one flat row per player-team-season (made/attempted per shot type)."""
    out = []
    for r in rows:
        row = {
            "season": r["season"], "athlete_id": r["athleteId"], "athlete_name": r["athleteName"],
            "team_id": r["teamId"], "team": r["team"], "conference": r["conference"],
            "tracked_shots": r["trackedShots"], "assisted_pct": r["assistedPct"],
            "ft_rate": r["freeThrowRate"],
        }
        for shot in SHOT_TYPES:
            split = r.get(shot) or {}
            row[f"{shot}_made"] = split.get("made")
            row[f"{shot}_att"] = split.get("attempted")
            # Assisted makes: present in responses for field-goal types, though the
            # OpenAPI schema (v1.34.0) doesn't list it; absent for tipIns/freeThrows
            if shot not in ("tipIns", "freeThrows"):
                row[f"{shot}_assisted"] = split.get("assisted")
        out.append(row)
    return pd.DataFrame(out)


def build_csv(seasons: list[int]) -> pd.DataFrame:
    frames = []
    for season in seasons:
        rows = []
        for path in sorted(SHOOTING_DIR.glob(f"shooting_{season}_*.json")):
            rows.extend(json.loads(path.read_text()))
        if rows:
            frames.append(flatten(rows))
            print(f"  {season}: {len(rows):,} player rows")
        else:
            print(f"  {season}: nothing cached")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED / "cbbd_shooting_all.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df):,} player-seasons → {out_path}")
    return df


def run(seasons: list[int], offline: bool = False) -> pd.DataFrame:
    if not offline:
        api_key = os.environ.get("CBBD_API_KEY")
        if not api_key:
            raise SystemExit("Set CBBD_API_KEY (or use --offline to rebuild from the cache)")
        session = _session(api_key)
        info = _get(session, "/info")  # does not count against the quota
        print(f"CBBD tier: {info['tierName']} | calls left this month: {info['remainingCalls']} "
              f"of {info['monthlyLimit']} (resets {info['resetAt']})")
        history = conference_history(session)
        total = 0
        try:
            for season in seasons:
                calls = fetch_season(session, history, season)
                total += calls
                print(f"  {season}: {len(conferences_in(history, season))} conferences, {calls} new calls")
        except QuotaExhausted as e:
            print(f"\nSTOPPED: {e}. Rerun next month (or after upgrading) to fetch the rest.")
        print(f"API calls this run: {total}")
    return build_csv(seasons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pull CBBD player season shooting splits")
    parser.add_argument("--seasons", nargs="+", type=int, default=DEFAULT_SEASONS,
                        help="Ending years (2026 = 2025-26); default 2008-2026")
    parser.add_argument("--offline", action="store_true",
                        help="Rebuild the CSV from cached responses without any requests")
    args = parser.parse_args()
    run(args.seasons, offline=args.offline)
