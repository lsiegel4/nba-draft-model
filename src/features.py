"""
Feature engineering for the NBA draft model.

Transforms the raw merged dataset (full_dataset.csv) into a clean feature
matrix (X) and target vectors (y_tier, y_vorp) ready for model training.

Key decisions:
  - Missing size measurements (height, weight, wingspan, reach) are predicted
    from the player's own college profile; athletic tests, which box scores
    can't predict, fall back to the position group + year median
  - Features are grouped into: production, rate/advanced, context, measurables
  - Combine features are flagged with has_combine=0/1 for the model. The flag
    is market signal (the NBA's invite list), so only the regular model uses it
  - Feature set is versioned so EDA can compare different configurations

Usage:
    from src.features import build_features
    X, y_tier, y_vorp, feature_names = build_features(df)
"""

import numpy as np
import pandas as pd
import xgboost as xgb

# ---------------------------------------------------------------------------
# Feature column definitions
# ---------------------------------------------------------------------------

# Production (per-game)
PRODUCTION_FEATURES = [
    "pts_per_game",
    "reb_per_game",
    "ast_per_game",
    "stl_per_game",
    "blk_per_game",
    "mins_per_game",
    "games",
]

# Advanced rate stats (team-context adjusted)
ADVANCED_FEATURES = [
    "bpm",
    "obpm",
    "dbpm",
    "ortg",
    "adj_drtg",
    "usg_pct",
    "ts_pct",
    "efg_pct",
    "three_pct",
    "ft_pct",
    "two_pct",
    "ft_rate",
    "orb_pct",
    "drb_pct",
    "ast_pct",
    "tov_pct",
    "stl_pct",
    "blk_pct",
    "porpag",
    "rim_pct",
    "rim_attempts_per_game",  # volume context for rim_pct
    "foul_rate",
]

# Year-over-year trend deltas (0 for freshman; negative = declined)
TREND_FEATURES = [
    "d_bpm",
    "d_ts_pct",
    "d_usg_pct",
    "d_three_pct",
    "d_pts_per_game",
    "d_reb_per_game",
    "d_ast_per_game",
    "d_ortg",
    "d_adj_drtg",
]

# Context / background
CONTEXT_FEATURES = [
    "age_at_draft",
    "years_in_college",     # 1=Fr, 2=So, 3=Jr, 4=Sr
    "conf_tier",            # 1=power, 0=mid-major (kept as binary complement)
    "recruit_rank_adj",     # recruit_rank / years_in_college (freshman #80 > senior #80)
    "team_adj_em",          # Barttorvik AdjEM: continuous team strength (net pts/100 vs avg)
    "conf_avg_adj_em",      # mean AdjEM of all teams in same conference (SOS proxy)
    "height_inches",        # Barttorvik listed height (universal — all players, not just combine)
    "adj_bpm",              # bpm minus conference+year average (contextualizes vs competition level)
    "avg_teammate_bpm",     # mean BPM of teammates — talent environment proxy
    "bpm_vs_teammates",     # player BPM minus avg_teammate_bpm — stood out vs. carried
    "freshman_factor",      # 1/years_in_college: 1.0=Fr, 0.5=So, 0.33=Jr, 0.25=Sr
]

# Per-36-minute production (normalizes for playing time; helps limited-minute bigs)
PER36_FEATURES = [
    "pts_36",
    "reb_36",
    "ast_36",
    "blk_36",
    "stl_36",
]

# Position group flags (one-hot from Barttorvik role label)
# Derived in build_features() from the 'role' column via _position_group()
POSITION_FEATURES = [
    "pos_guard",   # 1 if Guard (PG/SG/Combo G), else 0
    "pos_wing",    # 1 if Wing (SF/G-F), else 0
    "pos_big",     # 1 if Big (PF/C), else 0
]

# Combine measurables (high missingness — imputed, with flag)
COMBINE_FEATURES = [
    "combine_height_no_shoes",
    "combine_weight",
    "combine_wingspan",
    "combine_standing_reach",
    "combine_wingspan_minus_height",   # athleticism proxy
    "combine_bmi_proxy",
    "combine_no_step_vertical",
    "combine_max_vertical",
    "combine_lane_agility",
    "combine_sprint_34",
    "combine_bench_press",
]

# Size measurements predicted from the player's own college profile when missing.
# Cross-validated R² 0.53 (weight) to 0.86 (height); athletic tests only reach
# 0.12–0.15, so they are not predicted.
SIZE_FEATURES = [
    "combine_height_no_shoes",
    "combine_weight",
    "combine_wingspan",
    "combine_standing_reach",
]

# Inputs to the size models (plus a position code added in _size_profile)
SIZE_PROFILE_FEATURES = [
    "height_inches", "blk_pct", "orb_pct", "drb_pct", "stl_pct", "ast_pct",
    "ft_rate", "rim_attempts_per_game", "rim_pct", "usg_pct", "foul_rate",
    "age_at_draft", "two_pct", "three_pct", "ft_pct", "tov_pct",
]

SIZE_MODEL_PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, random_state=42, n_jobs=-1,
)

# Features that encode the market's own decisions (has_combine = the NBA's
# combine invite list). The regular model predicts the market, so it keeps them;
# hybrid and value models estimate player value and drop them.
MARKET_FEATURES = ["has_combine"]

ALL_FEATURES = (
    PRODUCTION_FEATURES +
    ADVANCED_FEATURES +
    TREND_FEATURES +
    CONTEXT_FEATURES +
    POSITION_FEATURES +
    PER36_FEATURES +
    COMBINE_FEATURES +
    ["has_combine"]
)


# ---------------------------------------------------------------------------
# Position group helper (for imputation grouping)
# ---------------------------------------------------------------------------

def _position_group(role: str) -> str:
    """Coarsen Barttorvik role labels to Guard / Wing / Big."""
    if not isinstance(role, str):
        return "Wing"
    role = role.lower()
    if "guard" in role or "combo" in role or "point" in role:
        return "Guard"
    if "big" in role or "center" in role or "power" in role or "stretch 4" in role:
        return "Big"
    return "Wing"


# ---------------------------------------------------------------------------
# Size fill from the player's own profile
# ---------------------------------------------------------------------------

def _size_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric inputs for the size models: SIZE_PROFILE_FEATURES + position code."""
    X = pd.DataFrame(
        {c: pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
         for c in SIZE_PROFILE_FEATURES},
        index=df.index,
    )
    roles = df["role"] if "role" in df.columns else pd.Series(None, index=df.index)
    X["pos_code"] = roles.apply(_position_group).map({"Guard": 0, "Wing": 1, "Big": 2})
    return X


def fit_size_models(df: pd.DataFrame, min_rows: int = 50) -> dict[str, xgb.XGBRegressor]:
    """
    Fit one regressor per size measurement on every row that has it (combine
    attendees). Targets are body measurements, not draft outcomes, and the combine
    happens before the draft, so attendees from any year can be used.
    """
    X = _size_profile(df)
    models = {}
    for col in SIZE_FEATURES:
        if col not in df.columns:
            continue
        y = pd.to_numeric(df[col], errors="coerce")
        has = y.notna()
        if has.sum() < min_rows:
            continue
        models[col] = xgb.XGBRegressor(**SIZE_MODEL_PARAMS).fit(X[has], y[has])
    return models


def fill_size_from_profile(df: pd.DataFrame, size_models: dict[str, xgb.XGBRegressor]) -> pd.DataFrame:
    """Fill missing size measurements from the size models, then the derived columns."""
    X = _size_profile(df)
    for col, model in size_models.items():
        # Every missing cell (non-attendees and the few attendees missing one
        # measurement); real measurements are never overwritten
        df[col] = pd.to_numeric(df[col], errors="coerce")
        missing = df[col].isna()
        if missing.any():
            df.loc[missing, col] = model.predict(X[missing])

    # Derived measurements follow the raw ones (real values are left as they are)
    if "combine_wingspan_minus_height" in df.columns:
        df["combine_wingspan_minus_height"] = df["combine_wingspan_minus_height"].fillna(
            df["combine_wingspan"] - df["combine_height_no_shoes"])
    if "combine_bmi_proxy" in df.columns:
        df["combine_bmi_proxy"] = df["combine_bmi_proxy"].fillna(
            df["combine_weight"] / df["combine_height_no_shoes"] ** 2 * 703)
    return df


# ---------------------------------------------------------------------------
# Main feature builder
# ---------------------------------------------------------------------------

def build_features(
    df: pd.DataFrame,
    impute_combine: bool = True,
    include_combine: bool = True,
    size_models: dict[str, xgb.XGBRegressor] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """
    Build feature matrix and target series from the merged dataset.

    Parameters
    ----------
    df : DataFrame
        Output of pipeline.run() — one row per player per draft year.
    impute_combine : bool
        If True, fill missing size measurements from the size models, then any
        remaining combine gaps (athletic tests) with position+year medians.
    include_combine : bool
        If False, drop all combine columns (useful for ablation).
    size_models : dict, optional
        Output of fit_size_models(). If None, fitted on df itself — pass models
        fitted on the full dataset when df is a single draft class.

    Returns
    -------
    X : DataFrame
        Feature matrix with column names.
    y_tier : Series
        Draft tier label (0=undrafted, 1=2nd rd, 2=late 1st, 3=lottery).
    y_vorp : Series
        VORP per season (NaN for undrafted / players without enough NBA data).
    feature_names : list[str]
        Ordered list of feature column names.
    """
    df = df.copy()

    # ── Combine flag ──────────────────────────────────────────────────────────
    # has_combine is 1 if any combine measurement is available
    combine_raw = [c for c in COMBINE_FEATURES if c in df.columns]
    if combine_raw:
        df["has_combine"] = df[combine_raw].notna().any(axis=1).astype(int)
    else:
        df["has_combine"] = 0

    # ── Combine imputation ────────────────────────────────────────────────────
    # Size from the player's own profile first; the medians below then only
    # fill what's left (athletic tests). No "imputed" flag: it would be the
    # same as has_combine.
    if impute_combine and combine_raw:
        if size_models is None:
            size_models = fit_size_models(df)
        df = fill_size_from_profile(df, size_models)

        df["_pos_group"] = df["role"].apply(_position_group)

        for col in combine_raw:
            # Compute median by position group + draft year
            medians = (
                df.groupby(["_pos_group", "draft_year_col"])[col]
                .transform("median")
            )
            # Fallback to global median if group median is NaN
            global_med = df[col].median()
            df[col] = df[col].fillna(medians).fillna(global_med)

        df.drop(columns=["_pos_group"], inplace=True)

    # ── Recruit rank normalization ────────────────────────────────────────────
    # Barttorvik uses 0-100 scale (100 = top recruit); NaN = not a recruit ranking
    # Fill NaN with 0 (unranked) — mid-majors and walk-ons
    if "recruit_rank" in df.columns:
        df["recruit_rank"] = pd.to_numeric(df["recruit_rank"], errors="coerce").fillna(0)

    # ── Age-adjusted recruit rank ─────────────────────────────────────────────
    # Divide by years in college: a freshman #80 recruit carries more upside than
    # a senior with the same rank. Unranked (0) remains 0 regardless.
    if "recruit_rank" in df.columns and "years_in_college" in df.columns:
        yrs = pd.to_numeric(df["years_in_college"], errors="coerce").clip(lower=1)
        df["recruit_rank_adj"] = (df["recruit_rank"] / yrs).round(2)
    else:
        df["recruit_rank_adj"] = 0

    # ── Freshman factor ───────────────────────────────────────────────────────
    # Continuous youth signal: 1/years_in_college. Freshmen get 1.0, seniors
    # get 0.25. Softer than a binary flag — sophomores still get partial credit,
    # and the model can learn a gradient rather than a cliff.
    if "years_in_college" in df.columns:
        yrs_clipped = pd.to_numeric(df["years_in_college"], errors="coerce").clip(lower=1)
        df["freshman_factor"] = (1.0 / yrs_clipped).round(4)
    else:
        df["freshman_factor"] = 0.25

    # ── Per-36-minute stats ───────────────────────────────────────────────────
    # Normalise counting stats for playing time. Helps limited-minute bigs
    # (e.g. shot-blocking centers) who look weak on per-game counting stats.
    if "mins_per_game" in df.columns:
        mins = pd.to_numeric(df["mins_per_game"], errors="coerce").replace(0, np.nan)
        for stat, col36 in [
            ("pts_per_game", "pts_36"),
            ("reb_per_game", "reb_36"),
            ("ast_per_game", "ast_36"),
            ("blk_per_game", "blk_36"),
            ("stl_per_game", "stl_36"),
        ]:
            if stat in df.columns:
                df[col36] = (pd.to_numeric(df[stat], errors="coerce") / mins * 36).round(2)

    # ── Position one-hot encoding ─────────────────────────────────────────────
    # Derived from Barttorvik 'role' labels via _position_group().
    # Guards/Wings/Bigs follow different draft patterns (Bigs drafted on defensive
    # impact even with low scoring; Guards need to create their own shot, etc.)
    if "role" in df.columns:
        pos_group = df["role"].apply(_position_group)
        df["pos_guard"] = (pos_group == "Guard").astype(int)
        df["pos_wing"]  = (pos_group == "Wing").astype(int)
        df["pos_big"]   = (pos_group == "Big").astype(int)
    else:
        df["pos_guard"] = 0
        df["pos_wing"]  = 1
        df["pos_big"]   = 0

    # ── Assemble feature list ─────────────────────────────────────────────────
    feature_cols = (
        PRODUCTION_FEATURES +
        ADVANCED_FEATURES +
        TREND_FEATURES +
        CONTEXT_FEATURES +
        POSITION_FEATURES
    )
    if include_combine and combine_raw:
        feature_cols = feature_cols + combine_raw + ["has_combine"]
    elif "has_combine" in df.columns:
        feature_cols = feature_cols + ["has_combine"]

    # Only keep columns that actually exist in df
    feature_cols = [c for c in feature_cols if c in df.columns]

    # ── Type coercion ─────────────────────────────────────────────────────────
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    X = df[feature_cols].copy()
    y_tier = df["pick_tier"].fillna(0).astype(int)
    y_vorp = pd.to_numeric(df.get("vorp_per_season"), errors="coerce")

    return X, y_tier, y_vorp, feature_cols


# ---------------------------------------------------------------------------
# Feature importance metadata
# ---------------------------------------------------------------------------

FEATURE_GROUPS = {
    "Production":  PRODUCTION_FEATURES,
    "Advanced":    ADVANCED_FEATURES,
    "Trend":       TREND_FEATURES,
    "Context":     CONTEXT_FEATURES,
    "Position":    POSITION_FEATURES,
    "Per36":       PER36_FEATURES,
    "Measurables": COMBINE_FEATURES + ["has_combine"],
}


def feature_group_map(feature_names: list[str]) -> dict[str, str]:
    """Return {feature_name: group_name} for labeling SHAP plots."""
    result = {}
    for group, cols in FEATURE_GROUPS.items():
        for col in cols:
            result[col] = group
    return {f: result.get(f, "Other") for f in feature_names}
