"""
Scrapes Barttorvik.com for college player advanced stats via the JSON API
used by the playerstat.php page.

Endpoint: barttorvik.com/getadvstats.php?year=YYYY&...
The page requires passing a JS browser challenge first (POST js_test_submitted=1),
which sets a session cookie that unlocks the JSON endpoint.

Column mapping (reverse-engineered from page JS + cross-validation):
  [0]  player_name
  [1]  team
  [2]  conference
  [3]  games
  [4]  min_pct          (% of team minutes; MPG ≈ min_pct * 0.4)
  [5]  ortg             (offensive rating)
  [6]  usg_pct          (usage %)
  [7]  efg_pct          (effective FG%)
  [8]  ts_pct           (true shooting %)
  [9]  orb_pct          (offensive rebound %)
  [10] drb_pct          (defensive rebound %)
  [11] ast_pct          (assist %)
  [12] tov_pct          (turnover rate)
  [13] ftm              (FT made, cumulative)
  [14] fta              (FT attempts, cumulative)
  [15] ft_pct           (FT %)
  [16] two_pm           (2PM cumulative)
  [17] two_pa           (2PA cumulative)
  [18] two_pct          (2P %)
  [19] three_pm         (3PM cumulative)
  [20] three_pa         (3PA cumulative)
  [21] three_pct        (3P %)
  [22] blk_pct          (block %)
  [23] stl_pct          (steal %)
  [24] ft_rate          (FT rate: FTA/FGA)
  [25] class_year       (Fr/So/Jr/Sr/Grad)
  [26] height_str       ('6-4' format)
  [27] rec_rank_age     (unclear — not used)
  [28] porpag           (Points Over Replacement Per Adjusted Game)
  [29] adj_porpag       (adjusted version)
  [30] foul_rate        (personal fouls per 40 min)
  [31] season_year      (e.g. 2020)
  [32] torvik_id        (Barttorvik internal player ID)
  [33] hometown
  [34] recruit_rank     (247Sports composite, 0-100 scale)
  [36] rim_makes
  [37] rim_attempts
  [38] mid_makes
  [39] mid_attempts
  [40] rim_pct
  [41] mid_pct
  [42] dunks
  [45] draft_pick       (actual NBA draft pick if drafted, else None)
  [47] adj_drtg         (adjusted defensive rating)
  [48] d_porpag
  [53] bpm              (Box Plus-Minus)
  [55] obpm             (Offensive BPM)
  [56] dbpm             (Defensive BPM)
  [59] reb_per_game
  [60] ast_per_game
  [61] stl_per_game
  [62] blk_per_game
  [63] pts_per_game
  [64] role             (position label, e.g. 'Wing G', 'Stretch 4')
  [65] three_per_100    (3P attempts per 100 possessions)
  [66] birthdate        (ISO date string)

Output: data/raw/barttorvik_{YEAR}.csv  (one file per year)
        data/processed/barttorvik_all.csv (concatenated)

Usage:
    python scrapers/barttorvik.py --years 2020 2021
    python scrapers/barttorvik.py            # scrapes all configured years
    python scrapers/barttorvik.py --from-file barttorvik_2027.json.mhtml

--from-file reads a getadvstats.php response saved from a browser (the raw JSON,
or Chrome's "Save as single file" .mhtml), writes it as that season's cache file,
then rebuilds barttorvik_all.csv from the cache files alone (no network requests).
"""

import argparse
import email
import html
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import ALL_SCRAPE_YEARS, DATA_PROCESSED, DATA_RAW, TORVIK_DELAY_SECONDS

# ---------------------------------------------------------------------------
# Column index → canonical name mapping
# Only columns used in modeling or pipeline matching are kept.
# ---------------------------------------------------------------------------
COL_MAP: dict[int, str] = {
    0:  "player_name",
    1:  "team",
    2:  "conference",
    3:  "games",
    4:  "min_pct",
    5:  "ortg",
    6:  "usg_pct",
    7:  "efg_pct",
    8:  "ts_pct",
    9:  "orb_pct",
    10: "drb_pct",
    11: "ast_pct",
    12: "tov_pct",
    15: "ft_pct",
    18: "two_pct",
    21: "three_pct",
    22: "blk_pct",
    23: "stl_pct",
    24: "ft_rate",
    25: "class_year",
    26: "height_str",
    28: "porpag",
    30: "foul_rate",
    31: "season_year",
    32: "torvik_id",
    34: "recruit_rank",
    36: "rim_makes",
    37: "rim_attempts",
    40: "rim_pct",
    45: "torvik_draft_pick",
    47: "adj_drtg",
    53: "bpm",
    55: "obpm",
    56: "dbpm",
    59: "reb_per_game",
    60: "ast_per_game",
    61: "stl_per_game",
    62: "blk_per_game",
    63: "pts_per_game",
    64: "role",
    66: "birthdate",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://barttorvik.com/",
}

PLAYERSTAT_URL = "https://barttorvik.com/playerstat.php"
DATA_URL = "https://barttorvik.com/getadvstats.php"


def _get_session(year: int) -> requests.Session:
    """
    Create an authenticated session by passing the JS bot challenge.
    Barttorvik uses a JS form submission to set a session cookie.
    We replicate this with a POST request.
    """
    session = requests.Session()
    session.headers.update(HEADERS)
    # Step 1: GET to receive challenge page (may set initial cookies)
    session.get(PLAYERSTAT_URL, params={"year": year}, timeout=15)
    # Step 2: POST the JS challenge form
    session.post(
        PLAYERSTAT_URL,
        params={"year": year},
        data={"js_test_submitted": "1"},
        timeout=15,
    )
    return session


def _parse_height(val) -> float | None:
    """Convert '6-4' or '76' (inches) to total inches as float."""
    if not val or pd.isna(val):
        return None
    val = str(val).strip()
    if "-" in val:
        parts = val.split("-")
        try:
            return int(parts[0]) * 12 + int(parts[1])
        except (ValueError, IndexError):
            return None
    try:
        return float(val)
    except ValueError:
        return None


def parse_raw(raw: list) -> pd.DataFrame:
    """getadvstats.php rows (lists, positions per COL_MAP) → one row per player."""
    # Build DataFrame from selected columns only
    rows = []
    for player in raw:
        row = {name: player[idx] if idx < len(player) else None
               for idx, name in COL_MAP.items()}
        rows.append(row)

    df = pd.DataFrame(rows)

    # Derived columns
    df["height_inches"] = df["height_str"].apply(_parse_height)
    df["mins_per_game"] = (df["min_pct"] * 0.4).round(1)  # Min% × 0.4 ≈ MPG

    # three_par: ratio of 3PA to total FGA (proxy for 3-point rate)
    # We don't have total FGA directly, but can compute from ts_pct and pts_per_game
    # Simpler: use ft_rate and three_pct to derive
    # For now, store min_pct as is; three_par will be computed in features.py

    # Numeric coercion for all stat columns
    stat_cols = [
        "games", "min_pct", "mins_per_game", "ortg", "usg_pct", "efg_pct",
        "ts_pct", "orb_pct", "drb_pct", "ast_pct", "tov_pct", "ft_pct",
        "two_pct", "three_pct", "blk_pct", "stl_pct", "ft_rate",
        "porpag", "foul_rate", "recruit_rank", "rim_makes", "rim_attempts",
        "rim_pct", "adj_drtg", "bpm", "obpm", "dbpm",
        "reb_per_game", "ast_per_game", "stl_per_game", "blk_per_game",
        "pts_per_game", "torvik_draft_pick", "height_inches",
    ]
    for col in stat_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop players with no name
    df = df[df["player_name"].notna() & (df["player_name"] != "")]
    return df.reset_index(drop=True)


def read_saved_page(path: Path) -> list:
    """
    Rows of a getadvstats.php response saved from a browser: the raw JSON, or
    Chrome's .mhtml, which wraps it in quoted-printable HTML (team names such as
    "Texas A&M" come back HTML-escaped, hence html.unescape).
    """
    text = path.read_bytes()
    if path.suffix.lower() in (".mhtml", ".mht"):
        msg = email.message_from_bytes(text)
        pages = [part for part in msg.walk() if part.get_content_type() == "text/html"]
        if len(pages) != 1:
            raise ValueError(f"expected one HTML part in {path}, found {len(pages)}")
        doc = pages[0].get_payload(decode=True).decode("utf-8")
        body = re.search(r"<body[^>]*>(.*)</body>", doc, re.S)
        if body is None:
            raise ValueError(f"no <body> in {path}")
        return json.loads(html.unescape(re.sub(r"<[^>]+>", "", body.group(1))).strip())
    return json.loads(text)


def load_saved_page(path: Path) -> int:
    """Parse a saved response into its season's cache file; return the season."""
    df = parse_raw(read_saved_page(path))
    seasons = df["season_year"].dropna().unique()
    if len(seasons) != 1:
        raise ValueError(f"expected one season in {path}, found {sorted(seasons)}")
    year = int(seasons[0])
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_RAW / f"barttorvik_{year}.csv"
    df.to_csv(cache_path, index=False)
    print(f"  {year}: {len(df)} players from {path.name} → {cache_path}")
    return year


def scrape_year(year: int) -> pd.DataFrame:
    print(f"  Fetching {year} from Barttorvik …", end=" ", flush=True)
    try:
        session = _get_session(year)
        resp = session.get(
            DATA_URL,
            params={
                "year": year,
                "specialSource": 0,
                "conyes": 0,
                "start": "",
                "end": "",
                "top": "",
                "xvalue": "player",
                "page": "playerstat",
                "team": "",
            },
            timeout=30,
        )
        resp.raise_for_status()

        raw = resp.json()
        if not raw:
            print("no data")
            return pd.DataFrame()

        df = parse_raw(raw)

        print(f"{len(df)} players")
        return df.reset_index(drop=True)

    except Exception as e:
        print(f"ERROR: {e}")
        return pd.DataFrame()


def run(years: list[int], offline: bool = False) -> pd.DataFrame:
    """Load or scrape each year, then write barttorvik_all.csv; offline=True never scrapes."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    for i, year in enumerate(years):
        cache_path = DATA_RAW / f"barttorvik_{year}.csv"
        if cache_path.exists():
            df = pd.read_csv(cache_path)
            print(f"  {year}: loaded from cache ({len(df)} players)")
            all_dfs.append(df)
            continue
        if offline:
            print(f"  {year}: no cache file — skipped (offline)")
            continue

        df = scrape_year(year)
        if not df.empty:
            df.to_csv(cache_path, index=False)
            all_dfs.append(df)

        if i < len(years) - 1:
            time.sleep(TORVIK_DELAY_SECONDS)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv(DATA_PROCESSED / "barttorvik_all.csv", index=False)
        print(f"\nSaved {len(combined)} player-seasons → {DATA_PROCESSED / 'barttorvik_all.csv'}")
        return combined
    return pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape Barttorvik player stats")
    parser.add_argument("--years", nargs="+", type=int)
    parser.add_argument("--from-file", type=Path,
                        help="Saved getadvstats.php response (.json or Chrome .mhtml) to load instead of scraping")
    args = parser.parse_args()
    if args.from_file:
        load_saved_page(args.from_file)
        print(f"Rebuilding barttorvik_all.csv from cache files: {ALL_SCRAPE_YEARS[0]}–{ALL_SCRAPE_YEARS[-1]}")
        run(ALL_SCRAPE_YEARS, offline=True)
        sys.exit()
    years = args.years or ALL_SCRAPE_YEARS
    print(f"Scraping Barttorvik for years: {years}")
    run(years)
