"""
Scrapes per-season advanced stats for every player in bbref_draft_all.csv.

For each drafted player (identified by bbref_id), fetches their BBRef player
page and extracts year-by-year VORP, BPM, WS. Computes:
  - peak_vorp_1yr  : best single season VORP
  - peak_vorp_3yr  : best rolling 3-season average VORP (min 20 G per season)
  - peak_bpm_1yr   : best single season BPM
  - peak_ws_1yr    : best single season Win Shares
  - vorp_per_season: career total / seasons (recomputed from per-season data)

Output:
  data/raw/bbref_career_{bbref_id}.csv   (per-season rows, one file per player)
  data/processed/bbref_careers_all.csv   (one row per player, peak metrics)

Usage:
    python scrapers/bbref_careers.py            # all players in bbref_draft_all.csv
    python scrapers/bbref_careers.py --force    # re-scrape even if cached
"""

import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import BBREF_CAREER_DELAY_SECONDS, DATA_PROCESSED, DATA_RAW

BBREF_BASE = "https://www.basketball-reference.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# Minimum games in a season to count toward the rolling peak average.
# Filters out injury-shortened cup-of-coffee seasons (e.g. Rose 2013-14, 10 G).
MIN_GAMES_SEASON = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_advanced_table(soup: BeautifulSoup):
    """Return the advanced stats <table> element, checking comments if needed."""
    tbl = soup.find("table", id="advanced")
    if tbl:
        return tbl
    # BBRef sometimes hides tables inside HTML comments
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if 'id="advanced"' in comment:
            return BeautifulSoup(comment, "lxml").find("table", id="advanced")
    return None


def _dedupe_multiteam(df: pd.DataFrame) -> pd.DataFrame:
    """
    BBRef shows multi-team seasons as both a 'TOT'/'2TM'/'3TM' summary row
    AND one row per team. Keep only the summary row to avoid double-counting.

    Strategy: for each (Season, Age) group with more than one row, keep
    the first row (which is always the total/summary).
    """
    return (
        df.sort_values("Team")               # 'TOT'/'2TM' sorts before team codes
          .groupby(["Season", "Age"], sort=False)
          .first()
          .reset_index()
    )


# ---------------------------------------------------------------------------
# Single-player scraper
# ---------------------------------------------------------------------------

def scrape_player(bbref_id: str) -> pd.DataFrame | None:
    """
    Fetch and parse a player's BBRef advanced stats page.

    Returns a DataFrame with one row per NBA season (multi-team deduped),
    or None if the page could not be parsed.
    """
    first_letter = bbref_id[0]
    url = f"{BBREF_BASE}/players/{first_letter}/{bbref_id}.html"

    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                break
            if resp.status_code == 429:
                wait = BBREF_CAREER_DELAY_SECONDS * (2 ** attempt) * 5
                print(f"\n    429 rate-limit, waiting {wait:.0f}s …", end="", flush=True)
                time.sleep(wait)
            else:
                print(f" HTTP {resp.status_code}", end="", flush=True)
                return None
        except requests.RequestException as e:
            print(f" error: {e}", end="", flush=True)
            return None

    # If we exhausted retries on a 429, abort rather than parsing garbage
    if resp.status_code != 200:
        raise RuntimeError(f"rate_limited after retries (HTTP {resp.status_code})")

    soup = BeautifulSoup(resp.text, "lxml")
    tbl = _get_advanced_table(soup)
    if tbl is None:
        return None

    df = pd.read_html(io.StringIO(str(tbl)))[0]

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)

    # Drop header-repeat rows (BBRef inserts a header row every ~20 rows)
    df = df[df["Season"].notna() & (df["Season"] != "Season")].copy()

    # NBA rows only
    df = df[df["Lg"] == "NBA"].copy()
    if df.empty:
        return None

    # Coerce numerics
    for col in ["G", "VORP", "BPM", "WS"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Age"] = pd.to_numeric(df.get("Age"), errors="coerce")

    # Deduplicate multi-team seasons (keep total row)
    df = _dedupe_multiteam(df)

    df["bbref_id"] = bbref_id
    return df[["bbref_id", "Season", "Age", "Team", "G", "VORP", "BPM", "WS"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Peak metric computation
# ---------------------------------------------------------------------------

def compute_peak_metrics(seasons: pd.DataFrame) -> dict:
    """
    Given a per-season DataFrame for one player, compute peak career metrics.

    Uses only seasons with >= MIN_GAMES_SEASON to filter garbage-time / injury stubs.
    """
    qualified = seasons[seasons["G"] >= MIN_GAMES_SEASON].copy()

    def safe_max(series):
        return float(series.max()) if not series.empty else float("nan")

    vorp = qualified["VORP"].dropna()
    bpm  = qualified["BPM"].dropna()
    ws   = qualified["WS"].dropna()

    peak_1yr  = safe_max(vorp)
    peak_bpm  = safe_max(bpm)
    peak_ws   = safe_max(ws)

    # Rolling 3-season average (requires at least 3 qualified seasons)
    peak_3yr = float("nan")
    if len(vorp) >= 3:
        peak_3yr = float(vorp.rolling(3).mean().max())

    # Recomputed career average using all seasons (including short ones)
    all_vorp = seasons["VORP"].dropna()
    vorp_per_season = float(all_vorp.mean()) if not all_vorp.empty else float("nan")
    n_seasons = int(seasons["VORP"].notna().sum())

    return {
        "peak_vorp_1yr":   round(peak_1yr, 2),
        "peak_vorp_3yr":   round(peak_3yr, 2) if not pd.isna(peak_3yr) else float("nan"),
        "peak_bpm_1yr":    round(peak_bpm, 2),
        "peak_ws_1yr":     round(peak_ws, 2),
        "vorp_per_season": round(vorp_per_season, 3),
        "n_seasons_scraped": n_seasons,
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(force: bool = False) -> pd.DataFrame:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    draft = pd.read_csv(DATA_PROCESSED / "bbref_draft_all.csv")
    players = draft[draft["bbref_id"].notna()][["bbref_id", "player_name", "draft_year"]].drop_duplicates("bbref_id")
    print(f"Players to scrape: {len(players)}")

    results = []
    n_cached = 0
    n_scraped = 0
    n_failed = 0

    for i, row in players.iterrows():
        bbref_id   = row["bbref_id"]
        name       = row["player_name"]
        draft_year = row["draft_year"]

        cache_path    = DATA_RAW / f"bbref_career_{bbref_id}.csv"
        sentinel_path = DATA_RAW / f"bbref_career_{bbref_id}.nodata"

        # Already cached (data or confirmed no-data)
        if not force and sentinel_path.exists():
            n_cached += 1
            continue
        if not force and cache_path.exists():
            seasons = pd.read_csv(cache_path)
            n_cached += 1
        else:
            print(f"  [{n_scraped + n_cached + n_failed + 1}/{len(players)}] {name} ({bbref_id}) …", end=" ", flush=True)
            try:
                seasons = scrape_player(bbref_id)
            except RuntimeError as e:
                print(f"\n\nRate-limit exhausted ({e}). Stopping early — run again once IP ban clears.")
                break

            # Always sleep after an HTTP request, regardless of outcome
            time.sleep(BBREF_CAREER_DELAY_SECONDS)

            if seasons is None or seasons.empty:
                print("no data")
                n_failed += 1
                sentinel_path.touch()   # skip this player on future runs
                continue

            seasons.to_csv(cache_path, index=False)
            print(f"{len(seasons)} seasons")
            n_scraped += 1

        if seasons is not None and not seasons.empty:
            metrics = compute_peak_metrics(seasons)
            metrics["bbref_id"]    = bbref_id
            metrics["player_name"] = name
            metrics["draft_year"]  = draft_year
            results.append(metrics)

    print(f"\nDone — scraped: {n_scraped}, cached: {n_cached}, failed: {n_failed}")

    if not results:
        return pd.DataFrame()

    out = pd.DataFrame(results)[[
        "bbref_id", "player_name", "draft_year",
        "peak_vorp_1yr", "peak_vorp_3yr",
        "peak_bpm_1yr", "peak_ws_1yr",
        "vorp_per_season", "n_seasons_scraped",
    ]]
    out.to_csv(DATA_PROCESSED / "bbref_careers_all.csv", index=False)
    print(f"Saved {len(out)} player career summaries → {DATA_PROCESSED / 'bbref_careers_all.csv'}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape BBRef per-season advanced stats")
    parser.add_argument("--force", action="store_true", help="Re-scrape even if cached")
    args = parser.parse_args()
    run(force=args.force)
