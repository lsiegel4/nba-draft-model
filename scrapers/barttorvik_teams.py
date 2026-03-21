"""
Fetches Barttorvik team efficiency ratings from trank.php.

Provides a continuous team strength metric (Adjusted Efficiency Margin)
for each college team per year. AdjEM = AdjO - AdjD (net points per 100
possessions vs. average opponent). Higher = better team.

This replaces the binary conf_tier feature with a continuous measure:
  - Duke 2025:         ~+28 AdjEM
  - Davidson 2009:     ~+8 AdjEM  (Steph Curry's team)
  - Kennesaw State 2025: ~-6 AdjEM (mid-major false positive territory)

Output: data/raw/barttorvik_teams_{YEAR}.csv  (one per year)
        data/processed/barttorvik_teams_all.csv (all years concatenated)

Usage:
    python scrapers/barttorvik_teams.py --years 2020 2021
    python scrapers/barttorvik_teams.py            # all configured years
"""

import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import ALL_SCRAPE_YEARS, DATA_PROCESSED, DATA_RAW, TORVIK_DELAY_SECONDS

TRANK_URL = "https://barttorvik.com/trank.php"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://barttorvik.com/",
}


def _get_session(year: int) -> requests.Session:
    """Pass the Barttorvik JS bot challenge for the trank page."""
    session = requests.Session()
    session.headers.update(HEADERS)
    session.get(TRANK_URL, params={"year": year}, timeout=15)
    session.post(
        TRANK_URL,
        params={"year": year},
        data={"js_test_submitted": "1"},
        timeout=15,
    )
    return session


def scrape_year(year: int) -> pd.DataFrame:
    print(f"  Fetching {year} team ratings …", end=" ", flush=True)
    try:
        session = _get_session(year)
        resp = session.get(
            TRANK_URL,
            params={"year": year, "conyes": 0, "top": 400},
            timeout=30,
        )
        resp.raise_for_status()

        tables = pd.read_html(io.StringIO(resp.text))
        if not tables:
            print("no tables found")
            return pd.DataFrame()

        df = tables[0]

        # Flatten multi-level columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(-1)

        # Drop fully-unnamed columns (row-number artifacts)
        df = df[[c for c in df.columns if not str(c).startswith("Unnamed")]]

        # Normalize column names for matching
        df.columns = [
            str(c).strip().lower().replace(" ", "_").replace(".", "").replace("-", "")
            for c in df.columns
        ]

        # ── Identify key columns ─────────────────────────────────────────────
        # Team name
        team_col = next(
            (c for c in df.columns if c in ("team", "t", "squad", "school")), None
        )
        if team_col is None:
            team_col = df.columns[1]  # usually 2nd column after rank

        # Conference
        conf_col = next(
            (c for c in df.columns if c in ("conf", "conference", "con")), None
        )

        # Rank
        rank_col = next(
            (c for c in df.columns if c in ("rk", "rank", "#")), None
        )

        # AdjEM: might be a direct column or computed from AdjO - AdjD
        adj_em_col = next(
            (c for c in df.columns if "adjem" in c or c == "em" or c == "adjeff"),
            None,
        )
        adj_o_col = next(
            (c for c in df.columns if c in ("adjoe", "adjo", "adj_o", "adjoff")),
            None,
        )
        adj_d_col = next(
            (c for c in df.columns if c in ("adjde", "adjd", "adj_d", "adjdef")),
            None,
        )

        # ── Build output ──────────────────────────────────────────────────────
        # Barttorvik cells contain "value rank" (e.g. "124.7 11") — extract the
        # first float from each cell before numeric coercion.
        def _extract_first_float(series: pd.Series) -> pd.Series:
            return (
                series.astype(str)
                .str.extract(r"(-?\d+\.?\d*)", expand=False)
                .pipe(pd.to_numeric, errors="coerce")
            )

        out = pd.DataFrame()

        # Team names may have tournament results appended with ≥2 spaces.
        # e.g. "Duke  1 seed, Final Four" → "Duke"
        out["team"] = (
            df[team_col].astype(str)
            .str.split(r"\s{2,}").str[0]
            .str.strip()
        )

        if adj_em_col:
            out["adj_em"] = _extract_first_float(df[adj_em_col])
        elif adj_o_col and adj_d_col:
            adj_o = _extract_first_float(df[adj_o_col])
            adj_d = _extract_first_float(df[adj_d_col])
            out["adj_em"] = (adj_o - adj_d).round(2)
        else:
            print(f"\n    WARNING: no AdjEM column found. Cols: {list(df.columns)}")
            out["adj_em"] = float("nan")

        if adj_o_col:
            out["adj_o"] = _extract_first_float(df[adj_o_col])
        if adj_d_col:
            out["adj_d"] = _extract_first_float(df[adj_d_col])
        if conf_col:
            out["conference"] = df[conf_col]

        if rank_col:
            out["team_rank"] = _extract_first_float(df[rank_col])

        # Drop header repeat rows
        out = out[
            out["team"].notna()
            & (out["team"] != "Team")
            & (out["team"] != "School")
            & (out["team"] != "nan")
        ].reset_index(drop=True)

        # Fill team_rank from AdjEM if missing
        if "team_rank" not in out.columns or out["team_rank"].isna().all():
            out["team_rank"] = (
                out["adj_em"].rank(ascending=False, method="min").astype("Int64")
            )

        out["season_year"] = year

        print(f"{len(out)} teams")
        return out

    except Exception as e:
        print(f"ERROR: {e}")
        return pd.DataFrame()


def run(years: list[int]) -> pd.DataFrame:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    for i, year in enumerate(years):
        df = scrape_year(year)
        if not df.empty:
            df.to_csv(DATA_RAW / f"barttorvik_teams_{year}.csv", index=False)
            all_dfs.append(df)

        if i < len(years) - 1:
            time.sleep(TORVIK_DELAY_SECONDS)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv(DATA_PROCESSED / "barttorvik_teams_all.csv", index=False)
        print(
            f"\nSaved {len(combined)} team-seasons → "
            f"{DATA_PROCESSED / 'barttorvik_teams_all.csv'}"
        )
        return combined
    return pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape Barttorvik team efficiency ratings")
    parser.add_argument("--years", nargs="+", type=int)
    args = parser.parse_args()
    years = args.years or ALL_SCRAPE_YEARS
    print(f"Scraping Barttorvik team ratings for years: {years}")
    run(years)
