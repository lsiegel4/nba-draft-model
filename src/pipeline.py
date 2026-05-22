"""
Data pipeline: merges BBRef draft labels, Barttorvik college stats, and
NBA combine measurables into a single model-ready dataset.

Output: data/processed/full_dataset.csv
  - One row per player per draft year (both drafted and undrafted)
  - All college production features from final college season
  - Year-over-year trend features (delta from prior season)
  - Combine measurables where available (NaN otherwise)
  - NBA career outcome labels (NaN for undrafted/current prospects)

Usage:
    python src/pipeline.py
    python src/pipeline.py --years 2015 2016 2017
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    DATA_FEATURES,
    DATA_PROCESSED,
    LOTTERY_MAX,
    POWER_CONF_TORVIK,
    TRAIN_YEARS,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MIN_GAMES = 10     # minimum games played to include a season
MIN_USAGE = 8.0    # minimum usage% to filter garbage-time players
MIN_MINS = 10.0    # minimum minutes per game (filters garbage-time high-usage players)
FUZZY_THRESHOLD = 82   # name-match threshold (0–100)

# Nickname → full name mappings for combine matching.
# Keys are Barttorvik names (normalized lowercase), values are NBA.com combine names.
COMBINE_ALIASES = {
    "aj dybantsa": "anicet dybantsa",
    "mikel brown jr": "christopher brown jr",
    "chris cenac jr": "christopher cenac jr",
    "nick boyd": "nicholas boyd",
    "nate ament": "nathaniel ament",
}

# Trend features: stats for which we compute YoY deltas
TREND_STATS = [
    "bpm", "ts_pct", "usg_pct", "three_pct", "pts_per_game",
    "reb_per_game", "ast_per_game", "ortg", "adj_drtg",
]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_bbref_draft() -> pd.DataFrame:
    path = DATA_PROCESSED / "bbref_draft_all.csv"
    if not path.exists():
        raise FileNotFoundError(f"BBRef draft file not found: {path}")
    df = pd.read_csv(path)
    df["player_name"] = df["player_name"].str.strip()
    return df


def load_barttorvik() -> pd.DataFrame:
    path = DATA_PROCESSED / "barttorvik_all.csv"
    if not path.exists():
        raise FileNotFoundError(f"Barttorvik file not found: {path}")
    df = pd.read_csv(path)
    df["player_name"] = df["player_name"].str.strip()
    return df


def load_combine() -> pd.DataFrame:
    path = DATA_PROCESSED / "combine_all.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_team_ratings() -> pd.DataFrame:
    path = DATA_PROCESSED / "barttorvik_teams_all.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_careers() -> pd.DataFrame:
    path = DATA_PROCESSED / "bbref_careers_all.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Name normalization
# ---------------------------------------------------------------------------

def normalize_name(name: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    if not isinstance(name, str):
        return ""
    name = name.lower()
    name = re.sub(r"[''`]", "", name)
    name = re.sub(r"[^a-z\s]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def best_match(query: str, choices: list[str], threshold: int = FUZZY_THRESHOLD) -> str | None:
    if not query or not choices:
        return None
    result = process.extractOne(
        query, choices,
        scorer=fuzz.token_sort_ratio,
        score_cutoff=threshold,
    )
    return result[0] if result else None


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

def encode_conf_tier(conf: str) -> int:
    """1 = power conference, 0 = mid-major."""
    if not isinstance(conf, str):
        return 0
    return int(any(p in conf for p in POWER_CONF_TORVIK))


def encode_class_year(cls: str) -> int:
    """Fr=1, So=2, Jr=3, Sr=4, Grad/5th=5, unknown=0."""
    mapping = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4, "Grad": 5, "5th": 5}
    if not isinstance(cls, str):
        return 0
    return mapping.get(cls.strip(), 0)


def encode_pick_tier(pick) -> int:
    """0=undrafted, 1=2nd round (31-60), 2=late 1st (15-30), 3=lottery (1-14)."""
    if pick is None or pd.isna(pick):
        return 0
    p = int(pick)
    if p <= LOTTERY_MAX:
        return 3
    if p <= 30:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Prospect pool builder
# ---------------------------------------------------------------------------

def build_prospect_pool(torvik: pd.DataFrame, draft_year: int) -> pd.DataFrame:
    """
    Return the final college season for every player eligible in the given draft
    year — i.e., played in the season ending that year and meets minimum thresholds.
    """
    season = torvik[torvik["season_year"] == draft_year].copy()
    # Compute minutes per game from min_pct.
    # min_pct = player_total_minutes / (team_total_games × 40) × 100
    # So actual MPG = min_pct × 0.4 × (team_total_games / player_games_played)
    # This corrects for players who miss games (injury/suspension): their
    # min_pct is diluted across all team games, not just the ones they played.
    # Barttorvik pre-computes mins_per_game = min_pct × 0.4, which is wrong
    # for part-season players — we always override it when min_pct is available.
    if "min_pct" in season.columns:
        team_max_games = season.groupby("team")["games"].transform("max")
        season["mins_per_game"] = (
            season["min_pct"] * 0.4 * team_max_games / season["games"]
        ).round(1)
    mask = (season["games"] >= MIN_GAMES) & (season["usg_pct"] >= MIN_USAGE)
    if "mins_per_game" in season.columns:
        mask = mask & (season["mins_per_game"] >= MIN_MINS)
    season = season[mask]
    # One row per player; keep highest-usage row if somehow duplicated
    season = season.sort_values("usg_pct", ascending=False)
    season = season.drop_duplicates("torvik_id", keep="first")
    return season.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Draft outcome matching
# ---------------------------------------------------------------------------

def attach_draft_outcomes(
    prospects: pd.DataFrame,
    bbref_draft: pd.DataFrame,
    draft_year: int,
) -> pd.DataFrame:
    """
    Match BBRef drafted players to Torvik prospects by fuzzy name matching.

    Logic:
      1. Start with BBRef draft picks for this year (college players only —
         skip international players with no college listed).
      2. For each BBRef pick, find the best fuzzy name match in the Torvik
         prospect pool.
      3. Merge pick number + career stats into the matched Torvik row.
      4. Torvik players with no BBRef match are labelled undrafted (pick_number=NaN).

    Returns the prospects DataFrame with added columns:
      pick_number, round, bbref_id, career_ws, career_ws48,
      career_bpm, career_vorp, nba_seasons, nba_games
    """
    outcome_cols = [
        "pick_number", "round", "bbref_id",
        "career_ws", "career_ws48", "career_bpm", "career_vorp",
        "nba_seasons", "nba_games",
    ]
    for col in outcome_cols:
        # Use None (object dtype) so both strings and numbers can be assigned
        prospects[col] = None

    year_draft = bbref_draft[bbref_draft["draft_year"] == draft_year].copy()
    # Only try to match players who have a college listed (skip international/G-League)
    year_draft_college = year_draft[year_draft["college"].notna() & (year_draft["college"] != "")].copy()

    if year_draft_college.empty:
        return prospects

    # Build normalized name → index lookup for prospects
    prospect_names_normed = {
        normalize_name(row["player_name"]): idx
        for idx, row in prospects.iterrows()
    }

    matched_prospect_indices = set()

    for _, drow in year_draft_college.iterrows():
        normed = normalize_name(drow["player_name"])
        match = best_match(normed, list(prospect_names_normed.keys()))
        if match is None:
            continue
        pidx = prospect_names_normed[match]
        if pidx in matched_prospect_indices:
            # Already matched — skip to avoid double-assigning
            continue
        matched_prospect_indices.add(pidx)
        for col in outcome_cols:
            if col in drow.index and not pd.isna(drow[col]):
                prospects.at[pidx, col] = drow[col]

    return prospects


# ---------------------------------------------------------------------------
# Combine measurables merger
# ---------------------------------------------------------------------------

def attach_combine(
    prospects: pd.DataFrame,
    combine: pd.DataFrame,
    draft_year: int,
) -> pd.DataFrame:
    """Merge combine measurables into prospects by fuzzy name match."""
    if combine.empty:
        return prospects

    year_combine = combine[combine["draft_year"] == draft_year].copy()
    if year_combine.empty:
        return prospects

    measurable_cols = [
        "height_no_shoes", "height_w_shoes", "weight",
        "wingspan", "standing_reach", "hand_length", "hand_width",
        "body_fat_pct", "no_step_vertical", "max_vertical",
        "lane_agility", "sprint_34", "bench_press",
        "wingspan_minus_height", "bmi_proxy",
    ]
    measurable_cols = [c for c in measurable_cols if c in year_combine.columns]

    # Initialize combine columns
    for col in measurable_cols:
        prospects[f"combine_{col}"] = np.nan

    combine_names_normed = {
        normalize_name(row["player_name"]): i
        for i, row in year_combine.iterrows()
    }
    combine_records = year_combine.to_dict("records")

    for pidx, prow in prospects.iterrows():
        normed = normalize_name(prow["player_name"])
        normed = COMBINE_ALIASES.get(normed, normed)
        match = best_match(normed, list(combine_names_normed.keys()), threshold=85)
        if match is None:
            continue
        cidx = combine_names_normed[match]
        rec = combine_records[year_combine.index.get_loc(cidx)]

        for col in measurable_cols:
            if col in rec and rec[col] is not None and not (isinstance(rec[col], float) and np.isnan(rec[col])):
                prospects.at[pidx, f"combine_{col}"] = rec[col]

    return prospects


# ---------------------------------------------------------------------------
# Age at draft
# ---------------------------------------------------------------------------

def add_age_at_draft(prospects: pd.DataFrame, draft_year: int) -> pd.DataFrame:
    """Compute decimal age at draft day (June 30) from ISO birthdate string."""
    import datetime

    def calc_age(bdate, dyear):
        if not isinstance(bdate, str) or not bdate:
            return np.nan
        try:
            bd = datetime.date.fromisoformat(bdate)
            draft_date = datetime.date(dyear, 6, 30)
            return round((draft_date - bd).days / 365.25, 2)
        except Exception:
            return np.nan

    if "birthdate" in prospects.columns:
        prospects["age_at_draft"] = prospects["birthdate"].apply(
            lambda b: calc_age(b, draft_year)
        )
    return prospects


# ---------------------------------------------------------------------------
# Team ratings merger
# ---------------------------------------------------------------------------

def attach_team_ratings(
    prospects: pd.DataFrame,
    team_ratings: pd.DataFrame,
    season_year: int,
) -> pd.DataFrame:
    """
    Merge Barttorvik team AdjEM into the prospect pool by team name + year.
    Adds: team_adj_em, team_rank, conf_avg_adj_em (all NaN if team data unavailable).
    conf_avg_adj_em = mean AdjEM of all teams in same conference (SOS proxy).
    """
    if team_ratings.empty:
        prospects["team_adj_em"] = np.nan
        prospects["team_rank"] = np.nan
        prospects["conf_avg_adj_em"] = np.nan
        return prospects

    year_teams = team_ratings[team_ratings["season_year"] == season_year][
        ["team", "conference", "adj_em", "team_rank"]
    ].copy()
    year_teams["conf_avg_adj_em"] = year_teams.groupby("conference")["adj_em"].transform("mean")
    year_teams = year_teams.rename(columns={"adj_em": "team_adj_em"}).drop(columns=["conference"])

    prospects = prospects.merge(year_teams, on="team", how="left")
    return prospects


# ---------------------------------------------------------------------------
# Year-over-year trends
# ---------------------------------------------------------------------------

def compute_trends(df: pd.DataFrame, torvik_all: pd.DataFrame) -> pd.DataFrame:
    """
    For multi-year college players, compute year-over-year deltas.
    Merge delta columns into df using torvik_id + season_year.
    """
    torvik_sorted = torvik_all[
        (torvik_all["games"] >= MIN_GAMES) &
        (torvik_all["usg_pct"] >= MIN_USAGE)
    ].sort_values(["torvik_id", "season_year"]).copy()

    for stat in TREND_STATS:
        if stat not in torvik_sorted.columns:
            continue
        torvik_sorted[f"d_{stat}"] = (
            torvik_sorted.groupby("torvik_id")[stat].diff().fillna(0)
        )

    delta_cols = [f"d_{s}" for s in TREND_STATS if f"d_{s}" in torvik_sorted.columns]
    trend_df = torvik_sorted[["torvik_id", "season_year"] + delta_cols].copy()

    df = df.merge(trend_df, on=["torvik_id", "season_year"], how="left")
    for col in delta_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df


# ---------------------------------------------------------------------------
# Teammate BPM
# ---------------------------------------------------------------------------

def compute_teammate_bpm(df: pd.DataFrame, torvik_all: pd.DataFrame) -> pd.DataFrame:
    """
    For each prospect, compute the average BPM of their teammates
    (all other players on the same team + season with >= MIN_GAMES).

    Adds:
      avg_teammate_bpm  — talent environment (high = surrounded by good players)
      bpm_vs_teammates  — player's BPM relative to teammates (stood out vs. carried)
    """
    # Team-level BPM sum + count from full Barttorvik data (MIN_GAMES only, not prospect filters)
    team_stats = (
        torvik_all[torvik_all["games"] >= MIN_GAMES]
        .groupby(["team", "season_year"])["bpm"]
        .agg(team_bpm_sum="sum", team_bpm_count="count")
        .reset_index()
        .rename(columns={"season_year": "draft_year_col"})
    )

    df = df.merge(team_stats, on=["team", "draft_year_col"], how="left")

    bpm = pd.to_numeric(df["bpm"], errors="coerce")
    team_sum = pd.to_numeric(df["team_bpm_sum"], errors="coerce")
    team_count = pd.to_numeric(df["team_bpm_count"], errors="coerce")

    # Subtract the player themselves to get teammate-only average
    teammate_sum = team_sum - bpm
    teammate_count = (team_count - 1).clip(lower=1)

    df["avg_teammate_bpm"] = (teammate_sum / teammate_count).round(3)
    df["bpm_vs_teammates"] = (bpm - df["avg_teammate_bpm"]).round(3)
    df.drop(columns=["team_bpm_sum", "team_bpm_count"], inplace=True)

    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(years: list[int] | None = None, prospect_only: bool = False) -> pd.DataFrame:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    DATA_FEATURES.mkdir(parents=True, exist_ok=True)

    if years is None:
        years = TRAIN_YEARS

    print("Loading raw data …")
    bbref_draft = load_bbref_draft()
    torvik_all = load_barttorvik()
    combine_all = load_combine()
    team_ratings = load_team_ratings()
    careers = load_careers()

    all_years = []
    for year in sorted(years):
        print(f"\n── {year} ──")
        prospects = build_prospect_pool(torvik_all, year)
        print(f"  Torvik prospects (≥{MIN_GAMES}G, ≥{MIN_USAGE}% USG, ≥{MIN_MINS} MPG): {len(prospects)}")

        prospects = attach_draft_outcomes(prospects, bbref_draft, year)
        n_drafted = int(prospects["pick_number"].notna().sum())
        print(f"  Matched college draft picks: {n_drafted}")

        prospects = attach_combine(prospects, combine_all, year)
        n_combine = int(prospects["combine_height_no_shoes"].notna().sum()) if "combine_height_no_shoes" in prospects.columns else 0
        print(f"  Combine measurements: {n_combine}")

        prospects = attach_team_ratings(prospects, team_ratings, year)
        n_team = int(prospects["team_adj_em"].notna().sum())
        print(f"  Team ratings matched: {n_team}")

        prospects = add_age_at_draft(prospects, year)

        # Outcome labels
        prospects["drafted"] = prospects["pick_number"].notna().astype(int)
        prospects["pick_tier"] = prospects["pick_number"].apply(encode_pick_tier)
        prospects["conf_tier"] = prospects["conference"].apply(encode_conf_tier)
        prospects["years_in_college"] = prospects["class_year"].apply(encode_class_year)
        prospects["draft_year_col"] = year

        # VORP per season (rate-based NBA value label)
        if "career_vorp" in prospects.columns and "nba_seasons" in prospects.columns:
            vorp = pd.to_numeric(prospects["career_vorp"], errors="coerce")
            seasons = pd.to_numeric(prospects["nba_seasons"], errors="coerce").clip(lower=1)
            prospects["vorp_per_season"] = np.where(vorp.notna(), vorp / seasons, np.nan)

        # Rim attempts per game (volume context for rim_pct)
        if "rim_attempts" in prospects.columns and "games" in prospects.columns:
            rim_att = pd.to_numeric(prospects["rim_attempts"], errors="coerce")
            games = pd.to_numeric(prospects["games"], errors="coerce").replace(0, np.nan)
            prospects["rim_attempts_per_game"] = (rim_att / games).round(2)

        all_years.append(prospects)

    combined = pd.concat(all_years, ignore_index=True)

    # Conference-adjusted BPM: bpm relative to conference average (same year)
    # Contextualizes efficiency against competition level
    if "bpm" in combined.columns and "conference" in combined.columns:
        conf_avg_bpm = (
            combined.groupby(["conference", "draft_year_col"])["bpm"]
            .transform("mean")
        )
        combined["adj_bpm"] = (
            pd.to_numeric(combined["bpm"], errors="coerce") - conf_avg_bpm
        ).round(3)

    # Merge peak VORP metrics from per-season career scrape
    if not careers.empty:
        peak_cols = ["bbref_id", "peak_vorp_1yr", "peak_vorp_3yr"]
        peak_cols = [c for c in peak_cols if c in careers.columns]
        combined = combined.merge(
            careers[peak_cols].drop_duplicates("bbref_id"),
            on="bbref_id",
            how="left",
        )
        n_peak = int(combined["peak_vorp_3yr"].notna().sum()) if "peak_vorp_3yr" in combined.columns else 0
        print(f"Peak VORP (3yr) attached: {n_peak:,} players")
    else:
        combined["peak_vorp_1yr"] = np.nan
        combined["peak_vorp_3yr"] = np.nan

    print("\nComputing teammate BPM …")
    combined = compute_teammate_bpm(combined, torvik_all)

    print("\nComputing year-over-year trends …")
    combined = compute_trends(combined, torvik_all)

    out_path = DATA_PROCESSED / "full_dataset.csv"
    combined.to_csv(out_path, index=False)
    print(f"\nFull dataset: {len(combined):,} rows × {len(combined.columns)} cols → {out_path}")

    # Summary
    drafted = combined[combined["drafted"] == 1]
    print(f"Drafted players:  {len(drafted):,}")
    print(f"Undrafted:        {len(combined) - len(drafted):,}")
    if "vorp_per_season" in combined.columns:
        print(f"With VORP labels: {drafted['vorp_per_season'].notna().sum():,}")

    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build merged draft dataset")
    parser.add_argument("--years", nargs="+", type=int)
    args = parser.parse_args()
    run(years=args.years)
