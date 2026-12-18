"""
Central configuration for NBA draft model.
Adjust years and paths here; all modules import from this file.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_FEATURES = ROOT / "data" / "features"

# ── Draft year range ─────────────────────────────────────────────────────────
# Training: 2008–2022 (players drafted by 2022 have ≥3 years of NBA data)
# Evaluation target: 2023–2025 (recent holdout)
# Prospecting: 2026 (current class, no NBA outcomes yet)
TRAIN_YEARS = list(range(2008, 2023))    # draft years 2008–2022
EVAL_YEARS = list(range(2023, 2026))     # 2023–2025 for holdout eval
PROSPECT_YEAR = 2026                      # current class to predict

# Includes 2027 (in-progress season) — used only to tell which 2026 players returned
ALL_SCRAPE_YEARS = list(range(2008, 2028))

# ── Draft tier thresholds ────────────────────────────────────────────────────
# Used to define ordinal pick_tier target variable
LOTTERY_MAX = 14      # picks 1–14
LATE_FIRST_MAX = 30   # picks 15–30
SECOND_ROUND_MAX = 60 # picks 31–60
# pick_tier: 3=lottery, 2=late 1st, 1=2nd round, 0=undrafted

# ── Power conference list (for conf_tier feature) ────────────────────────────
POWER_CONFERENCES = {
    "ACC", "Big 12", "Big East", "Big Ten", "Pac-12", "SEC",
    "American",
}

# Short conference names as they appear in Barttorvik data
POWER_CONF_TORVIK = {
    "ACC", "B12", "B10", "BE", "P12", "SEC", "Amer",
    "Big 12", "Big Ten", "Big East", "Pac-12",
}

# ── Scraping settings ────────────────────────────────────────────────────────
BBREF_DELAY_SECONDS = 3.5         # stay well under 20 req/min limit
BBREF_CAREER_DELAY_SECONDS = 10.0  # bulk player-page scrape — well inside rate limit
TORVIK_DELAY_SECONDS = 1.5
COMBINE_DELAY_SECONDS = 1.0

# ── Model settings ───────────────────────────────────────────────────────────
RANDOM_STATE = 42

# Broad position groups used for combine measurable imputation
# These strings should match position values after normalization
GUARD_POSITIONS = {"PG", "SG", "G"}
WING_POSITIONS = {"SF", "SG/SF", "G/F", "F/G"}
BIG_POSITIONS = {"PF", "C", "F/C", "C/F", "PF/C"}
