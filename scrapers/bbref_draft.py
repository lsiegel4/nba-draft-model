"""
Scrapes Basketball-Reference draft pages to build the ground-truth label dataset.

For each draft year, fetches:
  - Pick number, round, drafting team
  - Player name and BBRef player ID (from the anchor href)
  - College / university
  - Career NBA stats available on the draft page:
      Win Shares (WS), Box Plus-Minus (BPM), Value Over Replacement (VORP)

Output: data/raw/bbref_draft_{YEAR}.csv  (one file per year)
        data/processed/bbref_draft_all.csv (concatenated)

Usage:
    python scrapers/bbref_draft.py --years 2012 2013 2014
    python scrapers/bbref_draft.py            # scrapes all configured years
"""

import argparse
import io
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    ALL_SCRAPE_YEARS,
    BBREF_DELAY_SECONDS,
    DATA_PROCESSED,
    DATA_RAW,
)

BBREF_BASE = "https://www.basketball-reference.com"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# BBRef uses table id="stats" on draft pages (not "picks")
TABLE_ID = "stats"


def _fetch_html(year: int) -> str:
    url = f"{BBREF_BASE}/draft/NBA_{year}.html"
    for attempt in range(3):
        resp = requests.get(url, headers=HEADERS, timeout=20)
        if resp.status_code == 200:
            return resp.text
        if resp.status_code == 429:
            wait = BBREF_DELAY_SECONDS * (2 ** attempt) * 2
            print(f"\n    429 rate-limit, waiting {wait:.0f}s …")
            time.sleep(wait)
        else:
            resp.raise_for_status()
    raise RuntimeError(f"Failed to fetch {year} after 3 attempts")


def _extract_player_ids(table_tag) -> dict[str, str]:
    """Extract {player_name: bbref_player_id} from the table's anchor tags."""
    player_ids: dict[str, str] = {}
    for row in table_tag.find_all("tr"):
        cell = row.find("td", {"data-stat": "player"})
        if cell:
            link = cell.find("a")
            if link and link.get("href"):
                match = re.search(r"/players/\w+/(\w+)\.html", link["href"])
                if match:
                    name = cell.get_text(strip=True)
                    player_ids[name] = match.group(1)
    return player_ids


def _extract_college_links(table_tag) -> dict[str, str]:
    """Extract {player_name: college_name} from college_name cells."""
    colleges: dict[str, str] = {}
    for row in table_tag.find_all("tr"):
        player_cell = row.find("td", {"data-stat": "player"})
        college_cell = row.find("td", {"data-stat": "college_name"})
        if player_cell and college_cell:
            name = player_cell.get_text(strip=True)
            college = college_cell.get_text(strip=True)
            if name:
                colleges[name] = college
    return colleges


def scrape_year(year: int) -> pd.DataFrame:
    print(f"  Fetching {year} draft …", end=" ", flush=True)
    html = _fetch_html(year)

    soup = BeautifulSoup(html, "lxml")
    table_tag = soup.find("table", {"id": TABLE_ID})

    # Some years the table is inside an HTML comment
    if table_tag is None:
        for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
            if f'id="{TABLE_ID}"' in comment:
                inner = BeautifulSoup(comment, "lxml")
                table_tag = inner.find("table", {"id": TABLE_ID})
                if table_tag:
                    break

    if table_tag is None:
        print("table not found")
        return pd.DataFrame()

    player_ids = _extract_player_ids(table_tag)
    colleges = _extract_college_links(table_tag)

    # Parse table — use StringIO to avoid pandas treating HTML as a file path
    df = pd.read_html(io.StringIO(str(table_tag)))[0]

    # Flatten multi-level columns; keep the innermost level
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)

    # Remove header-repeat rows (Rk is literally "Rk" instead of a number)
    df = df[pd.to_numeric(df.iloc[:, 0], errors="coerce").notna()]

    # Rename columns to canonical names
    # Note: "Rk" is the row rank; "Pk" is the actual overall pick number
    rename = {
        "Pk": "pick_number",
        "Tm": "team",
        "Player": "player_name",
        "College": "college",
        "Yrs": "nba_seasons",
        "G": "nba_games",
        "WS": "career_ws",
        "WS/48": "career_ws48",
        "BPM": "career_bpm",
        "VORP": "career_vorp",
    }
    df = df.rename(columns={c: rename[c] for c in df.columns if c in rename})

    df["draft_year"] = year
    df["round"] = (pd.to_numeric(df["pick_number"], errors="coerce") > 30).astype(int) + 1

    # Attach BBRef IDs and college names from HTML (more reliable than table text)
    df["bbref_id"] = df["player_name"].map(player_ids)
    # Overwrite college from anchor text (cleaner)
    if "college" not in df.columns:
        df["college"] = df["player_name"].map(colleges)
    else:
        # Fill missing colleges from the link-parsed dict
        df["college"] = df["player_name"].map(colleges).fillna(df["college"])

    # Numeric coercion
    for col in ["pick_number", "round", "nba_seasons", "nba_games",
                "career_ws", "career_ws48", "career_bpm", "career_vorp"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Keep only rows with a valid player name
    df = df[df["player_name"].notna() & (df["player_name"] != "")]

    keep = [c for c in [
        "draft_year", "pick_number", "round", "team", "player_name",
        "bbref_id", "college", "nba_seasons", "nba_games",
        "career_ws", "career_ws48", "career_bpm", "career_vorp",
    ] if c in df.columns]

    df = df[keep].reset_index(drop=True)
    print(f"{len(df)} picks")
    return df


def run(years: list[int]) -> pd.DataFrame:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    for i, year in enumerate(years):
        try:
            df = scrape_year(year)
            if not df.empty:
                df.to_csv(DATA_RAW / f"bbref_draft_{year}.csv", index=False)
                all_dfs.append(df)
        except Exception as e:
            print(f"  ERROR scraping {year}: {e}")

        if i < len(years) - 1:
            time.sleep(BBREF_DELAY_SECONDS)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv(DATA_PROCESSED / "bbref_draft_all.csv", index=False)
        print(f"\nSaved {len(combined)} total draft picks → {DATA_PROCESSED / 'bbref_draft_all.csv'}")
        return combined
    return pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape BBRef draft pages")
    parser.add_argument("--years", nargs="+", type=int)
    args = parser.parse_args()
    years = args.years or ALL_SCRAPE_YEARS
    print(f"Scraping BBRef draft pages for years: {years}")
    run(years)
