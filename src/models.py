"""
NBA Draft model training, evaluation, and prediction.

Two models:
  1. Draft Tier Classifier — predicts pick_tier (0=undrafted through 3=lottery)
     using leave-one-year-out cross-validation.

  2. NBA Value Regressor — predicts vorp_per_season for drafted players.

Both use XGBoost. SHAP is used for interpretability.

Usage:
    python src/models.py              # train on 2008-2022, holdout eval on 2023-2024, predict 2025
    python src/models.py --predict    # load saved model, predict 2025 class
    python src/models.py --holdout    # re-run holdout eval only (no retraining)
"""

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import (
    classification_report,
    ndcg_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DATA_FEATURES, DATA_PROCESSED, EVAL_YEARS, PROSPECT_YEAR, RANDOM_STATE, TRAIN_YEARS
from src.features import build_features

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Per year: include all drafted + top N undrafted by BPM (realistic fringe pool)
UNDRAFTED_POOL_PER_YEAR = 200

# Hybrid label thresholds — career-average VORP/season (legacy / fallback)
HYBRID_MIN_SEASONS = 3
VORP_TIER3 = 2.0   # star
VORP_TIER2 = 0.5   # solid rotation
VORP_TIER1 = 0.0   # fringe NBA
                    # < 0.0 → bust

                         # < 0.0 → bust

# XGBoost hyperparameters (reasonable defaults; tune after initial EDA)
CLASSIFIER_PARAMS = {
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma": 1.0,
    "reg_lambda": 2.0,
    "objective": "multi:softprob",
    "num_class": 4,
    "eval_metric": "mlogloss",
    "seed": RANDOM_STATE,
    "n_jobs": -1,
}

REGRESSOR_PARAMS = {
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.5,
    "reg_lambda": 2.0,
    "objective": "reg:squarederror",
    "seed": RANDOM_STATE,
    "n_jobs": -1,
}


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def build_training_pool(
    df: pd.DataFrame,
    top_undrafted_per_year: int = UNDRAFTED_POOL_PER_YEAR,
) -> pd.DataFrame:
    """
    Build a balanced training pool:
      - All drafted players
      - Top N undrafted players per year (ranked by BPM, as a "fringe" pool)

    This avoids flooding the model with 3,800 walk-on players per year
    who would never realistically be drafted.
    """
    drafted = df[df["drafted"] == 1].copy()
    undrafted = df[df["drafted"] == 0].copy()

    # Select top undrafted by BPM per year
    top_undrafted = (
        undrafted
        .sort_values("bpm", ascending=False)
        .groupby("draft_year_col")
        .head(top_undrafted_per_year)
    )

    pool = pd.concat([drafted, top_undrafted], ignore_index=True)
    return pool.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Hybrid label builder
# ---------------------------------------------------------------------------

def build_hybrid_labels(pool: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Replace pick_tier with performance-adjusted tiers for drafted players with
    sufficient NBA data.

    Label source (in priority order):
      1. peak_vorp_3yr  — best rolling 3-season avg VORP (min 20 G/season)
      2. peak_vorp_1yr  — best single season VORP (fallback for < 3 good seasons)
      3. vorp_per_season — career average (final fallback if per-season data missing)

    A player is eligible for relabeling if drafted AND any peak metric is available.
    Players without any VORP data keep their original pick_tier.

    All sources use the same VORP_TIER thresholds (≥2.0/≥0.5/≥0.0).
    Peak VORP is a better ceiling measure than career average but the same
    tier boundaries apply — peak ≥ 2.0 is a reasonable star-quality bar.
    """
    pool = pool.copy()
    pool["hybrid_tier"] = pool["pick_tier"].copy()

    peak_3yr = pd.to_numeric(pool.get("peak_vorp_3yr"), errors="coerce")
    peak_1yr = pd.to_numeric(pool.get("peak_vorp_1yr"), errors="coerce")
    avg_vorp = pd.to_numeric(pool.get("vorp_per_season"), errors="coerce")
    nba_seasons = pd.to_numeric(pool.get("nba_seasons"), errors="coerce").fillna(0)

    drafted = pool["drafted"] == 1

    # ── Source 1: peak 3-year (preferred) ────────────────────────────────────
    has_peak3 = drafted & peak_3yr.notna()
    vorp = peak_3yr
    pool.loc[has_peak3 & (vorp < VORP_TIER1),  "hybrid_tier"] = 0
    pool.loc[has_peak3 & (vorp >= VORP_TIER1) & (vorp < VORP_TIER2), "hybrid_tier"] = 1
    pool.loc[has_peak3 & (vorp >= VORP_TIER2) & (vorp < VORP_TIER3), "hybrid_tier"] = 2
    pool.loc[has_peak3 & (vorp >= VORP_TIER3), "hybrid_tier"] = 3

    # ── Source 2: peak 1-year fallback (no 3yr available) ────────────────────
    has_peak1_only = drafted & peak_3yr.isna() & peak_1yr.notna()
    vorp = peak_1yr
    pool.loc[has_peak1_only & (vorp < VORP_TIER1),  "hybrid_tier"] = 0
    pool.loc[has_peak1_only & (vorp >= VORP_TIER1) & (vorp < VORP_TIER2), "hybrid_tier"] = 1
    pool.loc[has_peak1_only & (vorp >= VORP_TIER2) & (vorp < VORP_TIER3), "hybrid_tier"] = 2
    pool.loc[has_peak1_only & (vorp >= VORP_TIER3), "hybrid_tier"] = 3

    # ── Source 3: career-average fallback (no per-season scrape data) ────────
    has_avg_only = drafted & peak_3yr.isna() & peak_1yr.isna() & avg_vorp.notna() & (nba_seasons >= HYBRID_MIN_SEASONS)
    vorp = avg_vorp
    pool.loc[has_avg_only & (vorp < VORP_TIER1),  "hybrid_tier"] = 0
    pool.loc[has_avg_only & (vorp >= VORP_TIER1) & (vorp < VORP_TIER2), "hybrid_tier"] = 1
    pool.loc[has_avg_only & (vorp >= VORP_TIER2) & (vorp < VORP_TIER3), "hybrid_tier"] = 2
    pool.loc[has_avg_only & (vorp >= VORP_TIER3), "hybrid_tier"] = 3

    eligible = has_peak3 | has_peak1_only | has_avg_only
    stats = {
        "eligible":            int(eligible.sum()),
        "from_peak_3yr":       int(has_peak3.sum()),
        "from_peak_1yr":       int(has_peak1_only.sum()),
        "from_avg_fallback":   int(has_avg_only.sum()),
        "relabeled_up":        int(((pool["hybrid_tier"] > pool["pick_tier"]) & eligible).sum()),
        "relabeled_down":      int(((pool["hybrid_tier"] < pool["pick_tier"]) & eligible).sum()),
        "unchanged":           int(((pool["hybrid_tier"] == pool["pick_tier"]) & eligible).sum()),
    }
    return pool, stats


# ---------------------------------------------------------------------------
# Leave-one-year-out cross-validation
# ---------------------------------------------------------------------------

def loyo_cross_val(
    pool: pd.DataFrame,
    feature_names: list[str],
    years: list[int],
    label_col: str = "pick_tier",
    verbose: bool = True,
) -> dict:
    """
    Leave-one-year-out CV for the draft tier classifier.
    For each test year, train on all other years, predict on the test year.

    Returns metrics aggregated across all test years.
    """
    all_probs = []
    all_tiers = []
    all_picks = []
    all_players = []
    all_years_out = []

    for test_year in years:
        train_mask = pool["draft_year_col"] != test_year
        test_mask = pool["draft_year_col"] == test_year

        X_train = pool.loc[train_mask, feature_names].values
        y_train = pool.loc[train_mask, label_col].values
        X_test = pool.loc[test_mask, feature_names].values
        y_test = pool.loc[test_mask, label_col].values

        # Class weights: inverse frequency
        class_counts = np.bincount(y_train, minlength=4)
        class_weights = np.where(class_counts > 0, len(y_train) / (4 * class_counts), 1.0)
        sample_weights = class_weights[y_train]

        model = xgb.XGBClassifier(**CLASSIFIER_PARAMS)
        model.fit(X_train, y_train, sample_weight=sample_weights, verbose=False)

        probs = model.predict_proba(X_test)  # shape (n, 4)
        all_probs.append(probs)
        all_tiers.append(y_test)
        all_picks.append(pool.loc[test_mask, "pick_number"].values)
        all_players.append(pool.loc[test_mask, "player_name"].values)
        all_years_out.append(np.full(test_mask.sum(), test_year))

        if verbose:
            print(f"  {test_year}: n_test={test_mask.sum()}, "
                  f"drafted={y_test.sum()}", end=" ")

            # Quick metrics
            pred_tier = probs.argmax(axis=1)
            drafted_true = (y_test > 0).astype(int)
            drafted_pred = (pred_tier > 0).astype(int)
            drafted_prob = 1 - probs[:, 0]

            if drafted_true.sum() > 0:
                try:
                    auc = roc_auc_score(drafted_true, drafted_prob)
                    print(f"| draft AUC={auc:.3f}", end="")
                except Exception:
                    pass
            print()

    all_probs = np.vstack(all_probs)
    all_tiers = np.concatenate(all_tiers)
    all_picks = np.concatenate(all_picks)
    all_players = np.concatenate(all_players)
    all_years_out = np.concatenate(all_years_out)

    # Aggregate metrics
    pred_tier = all_probs.argmax(axis=1)
    drafted_true = (all_tiers > 0).astype(int)
    drafted_prob = 1 - all_probs[:, 0]
    lottery_true = (all_tiers == 3).astype(int)
    lottery_prob = all_probs[:, 3]

    results = {
        "probs": all_probs,
        "true_tier": all_tiers,
        "pred_tier": pred_tier,
        "picks": all_picks,
        "players": all_players,
        "years": all_years_out,
    }

    if drafted_true.sum() > 0:
        results["draft_auc"] = roc_auc_score(drafted_true, drafted_prob)
        results["lottery_auc"] = roc_auc_score(lottery_true, lottery_prob)

        # Spearman correlation between lottery probability and actual pick
        drafted_mask = all_picks > 0
        if drafted_mask.sum() > 5:
            results["spearman_pick"] = spearmanr(
                -lottery_prob[drafted_mask],  # negative because lower pick = better
                all_picks[drafted_mask],
            ).statistic

    return results


# ---------------------------------------------------------------------------
# Final model training (on all years)
# ---------------------------------------------------------------------------

def train_tier_classifier(
    pool: pd.DataFrame,
    feature_names: list[str],
    label_col: str = "pick_tier",
) -> xgb.XGBClassifier:
    """Train the draft tier classifier on all available data."""
    X = pool[feature_names].values
    y = pool[label_col].values
    class_counts = np.bincount(y, minlength=4)
    class_weights = np.where(class_counts > 0, len(y) / (4 * class_counts), 1.0)
    sample_weights = class_weights[y]

    model = xgb.XGBClassifier(**CLASSIFIER_PARAMS)
    model.fit(X, y, sample_weight=sample_weights, verbose=False)
    return model


def train_value_regressor(
    pool: pd.DataFrame,
    feature_names: list[str],
    target: str = "vorp_per_season",
) -> xgb.XGBRegressor:
    """Train VORP regressor on drafted players with valid outcomes."""
    drafted = pool[
        (pool["drafted"] == 1) &
        pool[target].notna()
    ].copy()

    # Down-weight recent draft classes (less NBA data accumulated yet)
    max_year = drafted["draft_year_col"].max()
    weight = np.where(drafted["draft_year_col"] >= max_year - 1, 0.5, 1.0)

    X = drafted[feature_names].values
    y = drafted[target].values

    model = xgb.XGBRegressor(**REGRESSOR_PARAMS)
    model.fit(X, y, sample_weight=weight, verbose=False)
    return model


# ---------------------------------------------------------------------------
# Prediction and ranking
# ---------------------------------------------------------------------------

def _minmax(s: pd.Series) -> pd.Series:
    """Min-max normalize a Series to [0, 1]. Returns 0.5 if all values are equal."""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def predict_draft_class(
    df_year: pd.DataFrame,
    tier_model: xgb.XGBClassifier,
    value_model: xgb.XGBRegressor,
    feature_names: list[str],
    blend: bool = False,
    peak: bool = False,
) -> pd.DataFrame:
    """
    Apply both models to a draft class (one row per prospect).
    Returns a ranked DataFrame with probabilities and projected value.

    If blend=True, ranks by blend_score = 0.75 * norm(tier_score) + 0.25 * norm(proj_vorp).
    If peak=True, the value column is proj_peak_vorp (trained on peak_vorp_3yr).
    """
    X, _, _, _ = build_features(df_year)
    X = X.reindex(columns=feature_names, fill_value=np.nan)

    tier_probs = tier_model.predict_proba(X.values)
    proj_vorp = value_model.predict(X.values)

    results = df_year[["player_name", "team", "conference", "role",
                        "pts_per_game", "reb_per_game", "ast_per_game",
                        "bpm", "ts_pct", "usg_pct"]].copy().reset_index(drop=True)

    results["p_undrafted"] = tier_probs[:, 0].round(3)
    results["p_2nd_round"] = tier_probs[:, 1].round(3)
    results["p_late_1st"] = tier_probs[:, 2].round(3)
    results["p_lottery"] = tier_probs[:, 3].round(3)
    results["draft_prob"] = (1 - tier_probs[:, 0]).round(3)

    results["tier_score"] = (
        0 * tier_probs[:, 0] +
        1 * tier_probs[:, 1] +
        2 * tier_probs[:, 2] +
        3 * tier_probs[:, 3]
    ).round(3)

    vorp_col = "proj_peak_vorp" if peak else "proj_vorp_per_season"
    results[vorp_col] = proj_vorp.round(3)

    if blend:
        norm_tier = _minmax(results["tier_score"])
        norm_vorp = _minmax(results[vorp_col])
        results["blend_score"] = (0.75 * norm_tier + 0.25 * norm_vorp).round(4)
        results = results.sort_values("blend_score", ascending=False).reset_index(drop=True)
    else:
        results = results.sort_values("tier_score", ascending=False).reset_index(drop=True)

    results.index = results.index + 1
    results.index.name = "rank"

    return results


# ---------------------------------------------------------------------------
# Holdout evaluation (2023, 2024)
# ---------------------------------------------------------------------------

def evaluate_holdout(
    df: pd.DataFrame,
    tier_model: xgb.XGBClassifier,
    value_model: xgb.XGBRegressor,
    feature_names: list[str],
    eval_years: list[int],
) -> dict:
    """
    True out-of-sample evaluation on years held out from training.

    For metrics, uses the same pool construction as training (all drafted +
    top-200 undrafted by BPM) so numbers are directly comparable to LOYO CV.
    Also saves a full ranked sheet for each year with actual pick outcomes.
    """
    all_probs, all_tiers, all_picks = [], [], []

    for year in eval_years:
        df_year = df[df["draft_year_col"] == year].copy()
        if df_year.empty:
            print(f"  No data for {year} — skipping.")
            continue

        # ── Feature matrix ────────────────────────────────────────────────────
        df_year = df_year.reset_index(drop=True)
        X_year, y_tier, _, _ = build_features(df_year)
        X_year = X_year.reindex(columns=feature_names, fill_value=np.nan)
        df_year["pick_tier"] = y_tier.values

        # ── Filtered pool for comparable metrics ─────────────────────────────
        drafted = df_year[df_year["drafted"] == 1]
        undrafted = df_year[df_year["drafted"] == 0]
        top_und = (
            undrafted.sort_values("bpm", ascending=False)
            .head(UNDRAFTED_POOL_PER_YEAR)
        )
        # Keep original df_year indices so we can look up X_year rows
        pool_year = pd.concat([drafted, top_und])

        X_pool = X_year.loc[pool_year.index]
        probs_pool = tier_model.predict_proba(X_pool.values)
        all_probs.append(probs_pool)
        all_tiers.append(pool_year["pick_tier"].values)
        picks_raw = pd.to_numeric(pool_year.get("pick_number"), errors="coerce")
        all_picks.append(picks_raw.fillna(0).values)

        # ── Full ranked sheet (all prospects) ─────────────────────────────────
        probs_full = tier_model.predict_proba(X_year.values)
        proj_vorp = value_model.predict(X_year.values)

        tier_score = (
            1 * probs_full[:, 1] +
            2 * probs_full[:, 2] +
            3 * probs_full[:, 3]
        )

        ranked = df_year[
            ["player_name", "team", "conference", "role", "bpm", "pts_per_game",
             "ts_pct", "pick_number", "pick_tier"]
        ].copy()
        ranked["p_lottery"]   = probs_full[:, 3].round(3)
        ranked["p_late_1st"]  = probs_full[:, 2].round(3)
        ranked["p_2nd_round"] = probs_full[:, 1].round(3)
        ranked["draft_prob"]  = (1 - probs_full[:, 0]).round(3)
        ranked["tier_score"]  = tier_score.round(3)
        ranked["proj_vorp"]   = proj_vorp.round(3)
        ranked = ranked.sort_values("tier_score", ascending=False).reset_index(drop=True)
        ranked.index = ranked.index + 1
        ranked.index.name = "model_rank"

        out_path = DATA_FEATURES / f"holdout_{year}.csv"
        ranked.to_csv(out_path)

        # ── Per-year console output ───────────────────────────────────────────
        drafted_true = (pool_year["pick_tier"].values > 0).astype(int)
        drafted_prob = 1 - probs_pool[:, 0]
        lottery_true = (pool_year["pick_tier"].values == 3).astype(int)
        lottery_prob = probs_pool[:, 3]
        picks_arr = picks_raw.fillna(0).values

        print(f"\n── Holdout {year} ──")
        try:
            dauc = roc_auc_score(drafted_true, drafted_prob)
            lauc = roc_auc_score(lottery_true, lottery_prob)
            print(f"  Draft AUC:   {dauc:.3f}")
            print(f"  Lottery AUC: {lauc:.3f}")
        except Exception:
            pass
        dm = picks_arr > 0
        if dm.sum() > 5:
            rho = spearmanr(-lottery_prob[dm], picks_arr[dm]).statistic
            print(f"  Spearman ρ:  {rho:.3f}")

        print(f"\n  Classification Report ({year}):")
        print(classification_report(
            pool_year["pick_tier"].values,
            probs_pool.argmax(axis=1),
            target_names=["Undrafted", "2nd Round", "Late 1st", "Lottery"],
            zero_division=0,
        ))

        # Model top-30 vs actual
        print(f"  Top 30 by model (vs actual outcome):")
        display_cols = ["player_name", "team", "p_lottery", "p_late_1st",
                        "p_2nd_round", "draft_prob", "pick_number", "pick_tier"]
        pick_tier_label = {0: "Undrafted", 1: "2nd Rd", 2: "Late 1st", 3: "Lottery"}
        top30 = ranked.head(30).copy()
        top30["actual"] = top30["pick_tier"].map(pick_tier_label)
        top30["pick_number"] = pd.to_numeric(top30["pick_number"], errors="coerce")
        print(top30[["player_name", "team", "p_lottery", "draft_prob",
                      "pick_number", "actual"]].to_string())

        # Actual lottery picks and model rank
        actual_lottery = ranked[ranked["pick_tier"] == 3].copy()
        if not actual_lottery.empty:
            print(f"\n  Actual lottery picks (pick 1–14) and model rank:")
            print(actual_lottery[["player_name", "team", "pick_number",
                                  "p_lottery", "draft_prob"]].to_string())

        print(f"\n  Full rankings saved → {out_path}")

    # ── Aggregate across all eval years ──────────────────────────────────────
    if not all_probs:
        return {}

    all_probs  = np.vstack(all_probs)
    all_tiers  = np.concatenate(all_tiers)
    all_picks  = np.concatenate(all_picks)

    pred_tier    = all_probs.argmax(axis=1)
    drafted_true = (all_tiers > 0).astype(int)
    drafted_prob = 1 - all_probs[:, 0]
    lottery_true = (all_tiers == 3).astype(int)
    lottery_prob = all_probs[:, 3]

    results = {"true_tier": all_tiers, "pred_tier": pred_tier}
    try:
        results["draft_auc"]   = roc_auc_score(drafted_true, drafted_prob)
        results["lottery_auc"] = roc_auc_score(lottery_true, lottery_prob)
    except Exception:
        pass
    dm = all_picks > 0
    if dm.sum() > 5:
        results["spearman_pick"] = spearmanr(-lottery_prob[dm], all_picks[dm]).statistic

    print("\n── Holdout Summary (2023 + 2024 combined) ──")
    print(f"  Draft AUC:   {results.get('draft_auc', float('nan')):.3f}")
    print(f"  Lottery AUC: {results.get('lottery_auc', float('nan')):.3f}")
    if "spearman_pick" in results:
        print(f"  Spearman ρ:  {results['spearman_pick']:.3f}")
    print("\n  Classification Report (combined):")
    print(classification_report(
        all_tiers, pred_tier,
        target_names=["Undrafted", "2nd Round", "Late 1st", "Lottery"],
        zero_division=0,
    ))

    return results


# ---------------------------------------------------------------------------
# SHAP explanations
# ---------------------------------------------------------------------------

def explain_predictions(
    model: xgb.XGBClassifier | xgb.XGBRegressor,
    X: pd.DataFrame,
    feature_names: list[str],
    max_display: int = 20,
    save_path: Path | None = None,
) -> shap.Explanation:
    """Compute SHAP values and generate a summary plot."""
    import matplotlib.pyplot as plt

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, feature_names=feature_names,
                      max_display=max_display, show=False)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"SHAP plot saved → {save_path}")
    plt.close()
    return shap_values


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(predict_year: int | None = None, hybrid: bool = False, blend: bool = False, peak: bool = False):
    DATA_FEATURES.mkdir(parents=True, exist_ok=True)

    label_col = "hybrid_tier" if hybrid else "pick_tier"
    rankings_suffix = ("_hybrid" if hybrid else "") + ("_blend" if blend else "") + ("_peak" if peak else "")
    if hybrid:
        print("── HYBRID LABEL MODE ──")
        print(f"  Drafted players with ≥{HYBRID_MIN_SEASONS} NBA seasons relabeled by VORP/season")
        print(f"  Thresholds: ≥{VORP_TIER3} → tier 3, ≥{VORP_TIER2} → tier 2, "
              f"≥{VORP_TIER1} → tier 1, <{VORP_TIER1} → tier 0\n")

    print("Loading full dataset …")
    df = pd.read_csv(DATA_PROCESSED / "full_dataset.csv", low_memory=False)

    # Only use training years (where enough NBA data exists for outcome labels)
    train_df = df[df["draft_year_col"].isin(TRAIN_YEARS)].copy()
    print(f"Training rows: {len(train_df):,}")

    print("\nBuilding feature matrix …")
    X_full, y_tier, y_vorp, feature_names = build_features(train_df)
    train_df = train_df.reset_index(drop=True)
    train_df["pick_tier"] = y_tier.values
    train_df["vorp_per_season"] = y_vorp.values

    for col in feature_names:
        train_df[col] = X_full[col].values

    print(f"Features: {len(feature_names)}")

    print("\nBuilding training pool (drafted + top undrafted) …")
    pool = build_training_pool(train_df)
    print(f"Pool size: {len(pool):,} ({pool['drafted'].sum()} drafted, {(1-pool['drafted']).sum()} undrafted fringe)")

    # ── Hybrid label assignment ───────────────────────────────────────────────
    if hybrid:
        pool, label_stats = build_hybrid_labels(pool)
        print(f"\nHybrid label relabeling ({label_stats['eligible']} eligible):")
        print(f"  Source: peak 3yr={label_stats['from_peak_3yr']}, "
              f"peak 1yr={label_stats['from_peak_1yr']}, "
              f"avg fallback={label_stats['from_avg_fallback']}")
        print(f"  Relabeled up   (steals): {label_stats['relabeled_up']}")
        print(f"  Relabeled down (busts):  {label_stats['relabeled_down']}")
        print(f"  Unchanged:               {label_stats['unchanged']}")

    # ── Leave-one-year-out CV ─────────────────────────────────────────────────
    loyo_years = [y for y in TRAIN_YEARS if y >= 2010]  # enough prior data
    print(f"\n── Leave-one-year-out CV ({len(loyo_years)} years) ──")
    cv_results = loyo_cross_val(pool, feature_names, loyo_years,
                                label_col=label_col, verbose=True)

    print("\n── CV Summary ──")
    print(f"Draft AUC (drafted vs. undrafted): {cv_results.get('draft_auc', 'N/A'):.3f}")
    print(f"Lottery AUC (lottery vs. rest):    {cv_results.get('lottery_auc', 'N/A'):.3f}")
    if "spearman_pick" in cv_results:
        print(f"Spearman ρ (lottery prob vs. pick): {cv_results['spearman_pick']:.3f}")

    # Breakdown by tier
    true_t = cv_results["true_tier"]
    pred_t = cv_results["pred_tier"]
    tier_label = "Hybrid Tier" if hybrid else "Pick Tier"
    print(f"\nClassification Report (CV, {tier_label}):")
    print(classification_report(
        true_t, pred_t,
        target_names=["Undrafted", "2nd Round", "Late 1st", "Lottery"],
        zero_division=0,
    ))

    # ── Full model training ───────────────────────────────────────────────────
    print("\n── Training final models on all data ──")
    tier_model = train_tier_classifier(pool, feature_names, label_col=label_col)
    vorp_target = "peak_vorp_3yr" if peak else "vorp_per_season"
    value_model = train_value_regressor(pool, feature_names, target=vorp_target)

    # Save models
    model_dir = DATA_FEATURES / "models"
    model_dir.mkdir(exist_ok=True)
    classifier_path = model_dir / f"tier_classifier{rankings_suffix}.pkl"
    with open(classifier_path, "wb") as f:
        pickle.dump(tier_model, f)
    value_regressor_name = "value_regressor_peak.pkl" if peak else "value_regressor.pkl"
    with open(model_dir / value_regressor_name, "wb") as f:
        pickle.dump(value_model, f)
    pd.Series(feature_names).to_csv(model_dir / "feature_names.csv", index=False)
    print(f"Models saved → {model_dir}/")

    # ── Holdout evaluation (2023, 2024) ───────────────────────────────────────
    print(f"\n── Holdout Evaluation on {EVAL_YEARS} ──")
    holdout_results = evaluate_holdout(df, tier_model, value_model, feature_names, EVAL_YEARS)

    # ── SHAP importance ───────────────────────────────────────────────────────
    print("\nGenerating SHAP feature importance …")
    X_sample = pool[feature_names].head(500)
    try:
        explain_predictions(
            tier_model, X_sample, feature_names,
            save_path=DATA_FEATURES / "shap_tier_classifier.png",
        )
    except Exception as e:
        print(f"  SHAP plot failed: {e}")

    # ── Apply to current prospect year ───────────────────────────────────────
    pred_yr = predict_year or PROSPECT_YEAR
    print(f"\n── Predicting {pred_yr} draft class ──")
    df_prospect = df[df["draft_year_col"] == pred_yr].copy()

    if df_prospect.empty:
        print(f"  No data for {pred_yr} — run pipeline with that year first.")
        return tier_model, value_model, cv_results

    rankings = predict_draft_class(df_prospect, tier_model, value_model, feature_names, blend=blend, peak=peak)
    out_path = DATA_FEATURES / f"rankings_{pred_yr}{rankings_suffix}.csv"
    rankings.to_csv(out_path)
    print(f"Saved {len(rankings)} player rankings → {out_path}")
    rank_col = "blend_score" if blend else "tier_score"
    print(f"\nTop 30 (sorted by {rank_col}):")
    vorp_col = "proj_peak_vorp" if peak else "proj_vorp_per_season"
    display_cols = ["player_name", "team", "role", "bpm", "ts_pct",
                    "p_lottery", "p_late_1st", "p_2nd_round", "draft_prob",
                    "tier_score", vorp_col]
    if blend:
        display_cols.append("blend_score")
    print(rankings.head(30)[display_cols].to_string())

    return tier_model, value_model, cv_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NBA draft model")
    parser.add_argument("--predict", action="store_true",
                        help="Load saved model and predict prospect year")
    parser.add_argument("--holdout", action="store_true",
                        help="Re-run holdout evaluation only (no retraining)")
    parser.add_argument("--hybrid", action="store_true",
                        help="Train with performance-adjusted labels (VORP-based) instead of pick position")
    parser.add_argument("--blend", action="store_true",
                        help="Rank by blend_score = 0.75*norm(tier_score) + 0.25*norm(proj_vorp)")
    parser.add_argument("--peak", action="store_true",
                        help="Train value regressor on peak_vorp_3yr instead of career avg vorp_per_season")
    parser.add_argument("--year", type=int, default=None,
                        help="Draft year to predict (default: PROSPECT_YEAR in config)")
    args = parser.parse_args()

    model_dir = DATA_FEATURES / "models"

    if args.predict or args.holdout:
        suffix = "_hybrid" if args.hybrid else ""
        classifier_path = model_dir / f"tier_classifier{suffix}.pkl"
        with open(classifier_path, "rb") as f:
            tier_model = pickle.load(f)
        value_regressor_name = "value_regressor_peak.pkl" if args.peak else "value_regressor.pkl"
        with open(model_dir / value_regressor_name, "rb") as f:
            value_model = pickle.load(f)
        feature_names = pd.read_csv(model_dir / "feature_names.csv").iloc[:, 0].tolist()
        df = pd.read_csv(DATA_PROCESSED / "full_dataset.csv", low_memory=False)

        if args.holdout:
            evaluate_holdout(df, tier_model, value_model, feature_names, EVAL_YEARS)
        else:
            yr = args.year or PROSPECT_YEAR
            df_yr = df[df["draft_year_col"] == yr].copy()
            rankings = predict_draft_class(df_yr, tier_model, value_model, feature_names, blend=args.blend, peak=args.peak)
            print(rankings.head(50).to_string())
    else:
        run(predict_year=args.year, hybrid=args.hybrid, blend=args.blend, peak=args.peak)
