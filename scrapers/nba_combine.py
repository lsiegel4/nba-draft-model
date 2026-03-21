"""
Fetches NBA Draft Combine measurables via the nba_api library.

Two endpoints are used:
  - DraftCombinePlayerAnthro: height (w/ and w/o shoes), weight, wingspan,
    standing reach, hand length, hand width, body fat %
  - DraftCombineDrillResults: no-step vertical, max vertical, lane agility,
    3/4-court sprint, bench press reps

Output: data/raw/combine_{YEAR}.csv  (one file per year)
        data/processed/combine_all.csv (concatenated)

Usage:
    python scrapers/nba_combine.py --years 2019 2020
    python scrapers/nba_combine.py            # scrapes all configured years
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    DraftCombineDrillResults,
    DraftCombinePlayerAnthro,
)

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import ALL_SCRAPE_YEARS, COMBINE_DELAY_SECONDS, DATA_PROCESSED, DATA_RAW

# Column renames for anthropometric data
ANTHRO_RENAME = {
    "PLAYER_NAME": "player_name",
    "PLAYER_ID": "nba_player_id",
    "POSITION": "position",
    "HEIGHT_WO_SHOES": "height_no_shoes",
    "HEIGHT_W_SHOES": "height_w_shoes",
    "WEIGHT": "weight",
    "WINGSPAN": "wingspan",
    "STANDING_REACH": "standing_reach",
    "HAND_LENGTH": "hand_length",
    "HAND_WIDTH": "hand_width",
    "BODY_FAT_PCT": "body_fat_pct",
    "SEASON": "combine_season",
}

# Column renames for drill/athleticism results
DRILL_RENAME = {
    "PLAYER_NAME": "player_name",
    "PLAYER_ID": "nba_player_id",
    "POSITION": "position",
    "STANDING_VERTICAL_LEAP": "no_step_vertical",
    "MAX_VERTICAL_LEAP": "max_vertical",
    "LANE_AGILITY_TIME": "lane_agility",
    "THREE_QUARTER_SPRINT": "sprint_34",
    "BENCH_PRESS": "bench_press",
    "MODIFIED_LANE_AGILITY_TIME": "modified_lane_agility",
    "SEASON": "combine_season",
}


def _season_str(year: int) -> str:
    """Convert draft year integer to NBA season string format.

    The nba_api labels the draft combine by the upcoming season.
    Draft year 2019 (June 2019) → season string "2019-20".
    Verified empirically: "2019-20" returns RJ Barrett / Ja Morant class.
    """
    return f"{year}-{str(year + 1)[2:]}"


def _fetch_anthro(year: int) -> pd.DataFrame:
    season = _season_str(year)
    try:
        endpoint = DraftCombinePlayerAnthro(season_year=season)
        df = endpoint.get_data_frames()[0]
        return df
    except Exception as e:
        print(f"    Anthro fetch error for {year}: {e}")
        return pd.DataFrame()


def _fetch_drills(year: int) -> pd.DataFrame:
    season = _season_str(year)
    try:
        endpoint = DraftCombineDrillResults(season_year=season)
        df = endpoint.get_data_frames()[0]
        return df
    except Exception as e:
        print(f"    Drills fetch error for {year}: {e}")
        return pd.DataFrame()


def scrape_year(year: int) -> pd.DataFrame:
    print(f"  Fetching {year} combine …", end=" ", flush=True)

    anthro = _fetch_anthro(year)
    time.sleep(COMBINE_DELAY_SECONDS)
    drills = _fetch_drills(year)

    if anthro.empty and drills.empty:
        print("no data")
        return pd.DataFrame()

    # Rename columns
    if not anthro.empty:
        anthro = anthro.rename(columns={c: ANTHRO_RENAME[c] for c in anthro.columns if c in ANTHRO_RENAME})
        anthro = anthro[[c for c in ANTHRO_RENAME.values() if c in anthro.columns]]

    if not drills.empty:
        drills = drills.rename(columns={c: DRILL_RENAME[c] for c in drills.columns if c in DRILL_RENAME})
        drill_keep = [c for c in DRILL_RENAME.values() if c in drills.columns]
        # Keep only drill-specific columns (not duplicates from anthro)
        drill_keep = [c for c in drill_keep if c not in ("player_name", "position", "combine_season") or "nba_player_id" == c]
        # Actually merge on nba_player_id
        drills = drills.rename(columns={c: DRILL_RENAME[c] for c in drills.columns if c in DRILL_RENAME})

    # Merge anthro + drills on player ID
    if not anthro.empty and not drills.empty:
        drill_cols = ["nba_player_id"] + [
            c for c in DRILL_RENAME.values()
            if c not in ("player_name", "position", "combine_season", "nba_player_id")
            and c in drills.columns
        ]
        drills_slim = drills[[c for c in drill_cols if c in drills.columns]]
        df = anthro.merge(drills_slim, on="nba_player_id", how="left")
    elif not anthro.empty:
        df = anthro
    else:
        df = drills

    # Numeric coercion
    numeric_cols = [
        "height_no_shoes", "height_w_shoes", "weight", "wingspan",
        "standing_reach", "hand_length", "hand_width", "body_fat_pct",
        "no_step_vertical", "max_vertical", "lane_agility",
        "sprint_34", "bench_press", "modified_lane_agility",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Add draft year column
    df["draft_year"] = year

    # Derived features useful for modeling
    if "wingspan" in df.columns and "height_no_shoes" in df.columns:
        df["wingspan_minus_height"] = df["wingspan"] - df["height_no_shoes"]
    if "weight" in df.columns and "height_no_shoes" in df.columns:
        # BMI-like metric (weight in lbs, height in inches)
        df["bmi_proxy"] = df["weight"] / (df["height_no_shoes"] ** 2) * 703

    df = df[df["player_name"].notna()].reset_index(drop=True)

    print(f"{len(df)} players")
    return df


def run(years: list[int]) -> pd.DataFrame:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    for i, year in enumerate(years):
        df = scrape_year(year)
        if not df.empty:
            out_path = DATA_RAW / f"combine_{year}.csv"
            df.to_csv(out_path, index=False)
            all_dfs.append(df)

        if i < len(years) - 1:
            time.sleep(COMBINE_DELAY_SECONDS)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        out_path = DATA_PROCESSED / "combine_all.csv"
        combined.to_csv(out_path, index=False)
        print(f"\nSaved {len(combined)} combine entries → {out_path}")
        return combined
    return pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NBA combine measurables")
    parser.add_argument(
        "--years", nargs="+", type=int,
        help="Draft years to fetch (default: all configured years)",
    )
    args = parser.parse_args()
    years = args.years or ALL_SCRAPE_YEARS
    print(f"Fetching combine data for years: {years}")
    run(years)
