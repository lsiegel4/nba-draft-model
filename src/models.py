"""
NBA Draft model training, evaluation, and prediction.

Two models:
  1. Draft Tier Classifier — predicts pick_tier (0=undrafted through 3=lottery),
     trained on final-college-season rows, evaluated with forward-chaining CV.

  2. NBA Value Regressor — predicts vorp_per_season for drafted players.

Both use XGBoost. SHAP is used for interpretability.

Usage:
    python src/models.py              # CV + holdout (EVAL_YEARS), predict PROSPECT_YEAR
    python src/models.py --predict    # load saved model, predict 2025 class
    python src/models.py --holdout    # re-run holdout eval only (no retraining)
    python src/models.py --seeds 1    # single model instead of the 5-seed average (outputs suffixed _seeds1)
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
from src.features import MARKET_FEATURES, build_features, fit_size_models

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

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


# Models per fit, averaged over consecutive seeds (see SeedEnsemble)
DEFAULT_SEEDS = 5

# --blend: weight on min-max tier_score (rest on projected value). Forward CV,
# headline metric, 2012–22: 0.6–0.75 best with the career value target
BLEND_TIER_WEIGHT = 0.75

# NBA outcome columns used to grade boards (headline: career VORP per season)
OUTCOME_COLS = ["vorp_per_season", "peak_vorp_3yr", "peak_vorp_1yr", "value_z", "career_mp"]

# nba_order compares players with at least this many career minutes (the hurdle model's NBA bar)
NBA_ORDER_MIN_MINUTES = 500


class SeedEnsemble:
    """
    Average of XGBoost models that differ only in their random seed.

    subsample / colsample_bytree draw random rows and columns per tree, so each
    seed gives a slightly different model; averaging their predictions cuts that
    noise without changing what the model learns.
    """

    def __init__(self, models: list):
        self.models = models

    @property
    def feature_names_in_(self):
        return self.models[0].feature_names_in_

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


def _fit_seeds(model_cls, params: dict, X, y, sample_weight, n_seeds: int = 1):
    """Fit one model per seed (params seed, seed+1, …). n_seeds=1 returns the plain model."""
    models = []
    for i in range(n_seeds):
        model = model_cls(**{**params, "seed": params["seed"] + i})
        model.fit(X, y, sample_weight=sample_weight, verbose=False)
        models.append(model)
    return models[0] if n_seeds == 1 else SeedEnsemble(models)


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def build_training_pool(df: pd.DataFrame) -> pd.DataFrame:
    """
    Training pool = every player-season that was the player's final college
    season (is_final_season == 1), drafted or not, with no BPM cutoff.

    Final-season rows only, because a returning player's earlier seasons are not
    "undrafted" outcomes (he wasn't in that draft). No BPM cutoff, because
    sampling negatives on a feature leaves low-BPM regions with zero negatives
    and the model learns to call everyone there drafted.
    """
    return df[df["is_final_season"] == 1].reset_index(drop=True)


def final_season_mask(df: pd.DataFrame) -> pd.Series | None:
    """Boolean mask of final-season rows, or None if the flag is unknown for all rows."""
    if "is_final_season" not in df.columns:
        return None
    flag = pd.to_numeric(df["is_final_season"], errors="coerce")
    if flag.isna().all():
        return None
    return flag == 1


def nba_order(value: np.ndarray, score: np.ndarray) -> float:
    """
    How often `score` puts two NBA players from the same class in the right order,
    weighted by the gap in their value (ties in score count half). 0.5 = coin flip.
    """
    gap = value[:, None] - value[None, :]
    agree = (np.sign(gap * (score[:, None] - score[None, :])) + 1) / 2
    weight = np.abs(gap)
    return float((weight * agree).sum() / weight.sum()) if weight.sum() > 0 else float("nan")


def ranking_metrics(
    probs: np.ndarray | None,
    picks: np.ndarray,
    hybrid_tier: np.ndarray | None = None,
    score: np.ndarray | None = None,
    outcomes: pd.DataFrame | None = None,
) -> dict:
    """
    Metrics for one draft class, graded on `score`: the number the board is
    sorted by (board_score()). Defaults to tier_score.

    probs: (n, 4) tier probabilities, or None for boards without tiers (hurdle; then
           `score` is required and lottery_auc / n_prob50 are skipped).
    picks: actual pick number, NaN if undrafted.
      ndcg60_value  — NDCG@60, relevance = career VORP per season (≥ 0; 0 if no NBA
                      career). HEADLINE: undrafted NBA players count, market-blind.
      ndcg60_peak   — NDCG@60, relevance = peak 3-yr VORP (else 1-yr, else career)
      ndcg60_z      — NDCG@60, relevance = value_z composite (0 = replacement level; clipped at 0)
      nba_order     — share of NBA-player pairs in the right order, weighted by their gap in
                      career VORP (≥ 0). Uses every NBA player, so it is less noisy than NDCG,
                      which mostly depends on where 2–3 stars land. Use it to judge small
                      model changes. Says nothing about non-NBA players ranked too high.
      draft_auc     — AUC of score for drafted vs. undrafted
      lottery_auc   — AUC of p_lottery for pick ≤ 14
      spearman_pick — Spearman(score, pick) among drafted (sign flipped: higher = better)
      ndcg60        — NDCG@60, relevance = 61 − pick (0 if undrafted)
      prec30        — share of the board's top-30 that was drafted
      n_prob50      — number of players with draft_prob > 0.5
      ndcg60_hybrid — NDCG@60, relevance = 2^hybrid_tier − 1 (only if hybrid_tier given)
    The value metrics need `outcomes` (OUTCOME_COLS for the same rows).
    """
    picks = np.asarray(picks, dtype=float)
    tier_score = probs @ np.arange(4) if score is None else np.asarray(score, dtype=float)
    drafted = ~np.isnan(picks)
    out = {}
    try:
        out["draft_auc"] = roc_auc_score(drafted, tier_score)
        if probs is not None:
            out["lottery_auc"] = roc_auc_score(np.nan_to_num(picks, nan=99) <= 14, probs[:, 3])
    except ValueError:
        pass
    if drafted.sum() > 5:
        out["spearman_pick"] = spearmanr(-tier_score[drafted], picks[drafted]).statistic
    rel = np.where(drafted, 61 - np.nan_to_num(picks, nan=61), 0).clip(0)
    out["ndcg60"] = ndcg_score(rel[None, :], tier_score[None, :], k=60)
    order = np.argsort(-tier_score, kind="stable")
    out["prec30"] = drafted[order][:30].mean()
    if probs is not None:
        out["n_prob50"] = int(((1 - probs[:, 0]) > 0.5).sum())
    if hybrid_tier is not None:
        rel_h = 2.0 ** np.asarray(hybrid_tier, dtype=float) - 1
        out["ndcg60_hybrid"] = ndcg_score(rel_h[None, :], tier_score[None, :], k=60)
    if outcomes is not None:
        career = pd.to_numeric(outcomes["vorp_per_season"], errors="coerce")
        peak = (pd.to_numeric(outcomes["peak_vorp_3yr"], errors="coerce")
                .fillna(pd.to_numeric(outcomes["peak_vorp_1yr"], errors="coerce"))
                .fillna(career))
        composite = pd.to_numeric(outcomes["value_z"], errors="coerce")
        for key, val in (("ndcg60_value", career), ("ndcg60_peak", peak), ("ndcg60_z", composite)):
            rel_v = val.fillna(0).clip(lower=0).to_numpy()
            out[key] = ndcg_score(rel_v[None, :], tier_score[None, :], k=60)
        minutes = pd.to_numeric(outcomes["career_mp"], errors="coerce").fillna(0)
        nba = (minutes >= NBA_ORDER_MIN_MINUTES).to_numpy()
        out["nba_order"] = nba_order(career.fillna(0).clip(lower=0).to_numpy()[nba], tier_score[nba])
    return out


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
# Forward-chaining cross-validation
# ---------------------------------------------------------------------------

def forward_chain_cv(
    pool: pd.DataFrame,
    feature_names: list[str],
    years: list[int],
    label_col: str = "pick_tier",
    verbose: bool = True,
    n_seeds: int = 1,
    blend: bool = False,
    value_features: list[str] | None = None,
    value_target: str = "vorp_per_season",
) -> dict:
    """
    Forward-chaining CV: for each test year, train only on earlier years of the
    pool, predict the test year's pool (its final-season population), and grade
    the board's own sort column (board_score) with ranking_metrics(); metrics
    are averaged across test years. With blend=True a value regressor is also
    trained per fold, so the blended board is what gets graded.
    """
    all_probs, all_tiers, per_year = [], [], []
    hybrid = label_col == "hybrid_tier"

    for test_year in years:
        train_mask = pool["draft_year_col"] < test_year
        test_mask = pool["draft_year_col"] == test_year
        if not test_mask.any():
            continue

        X_train = pool.loc[train_mask, feature_names].values
        y_train = pool.loc[train_mask, label_col].values.astype(int)
        X_test = pool.loc[test_mask, feature_names].values
        y_test = pool.loc[test_mask, label_col].values.astype(int)

        # Class weights: inverse frequency
        class_counts = np.bincount(y_train, minlength=4)
        class_weights = np.where(class_counts > 0, len(y_train) / (4 * class_counts), 1.0)
        sample_weights = class_weights[y_train]

        model = _fit_seeds(xgb.XGBClassifier, CLASSIFIER_PARAMS, X_train, y_train, sample_weights, n_seeds)

        probs = model.predict_proba(X_test)  # shape (n, 4)
        proj = None
        if blend:
            value_model = train_value_regressor(pool[train_mask], value_features,
                                                target=value_target, n_seeds=n_seeds)
            proj = value_model.predict(pool.loc[test_mask, value_features])
        score = board_score(probs @ np.arange(4), proj, blend)
        picks = pd.to_numeric(pool.loc[test_mask, "pick_number"], errors="coerce").values
        m = ranking_metrics(probs, picks, y_test if hybrid else None, score=score,
                            outcomes=pool.loc[test_mask, OUTCOME_COLS])
        m.update({"year": test_year, "n_test": int(test_mask.sum()), "n_drafted": int((~np.isnan(picks)).sum())})
        per_year.append(m)
        all_probs.append(probs)
        all_tiers.append(y_test)

        if verbose:
            line = (f"  {test_year}: n={m['n_test']}, drafted={m['n_drafted']} | "
                    f"NDCG@60(value)={m['ndcg60_value']:.3f} draft AUC={m.get('draft_auc', float('nan')):.3f} "
                    f"ρ={m.get('spearman_pick', float('nan')):.3f} "
                    f"NDCG@60={m['ndcg60']:.3f} P@30={m['prec30']:.2f} "
                    f"#p>.5={m['n_prob50']}")
            if hybrid:
                line += f" NDCG@60(hybrid)={m['ndcg60_hybrid']:.3f}"
            print(line)

    per_year = pd.DataFrame(per_year)
    all_probs = np.vstack(all_probs)
    all_tiers = np.concatenate(all_tiers)
    results = {
        "per_year": per_year,
        "probs": all_probs,
        "true_tier": all_tiers,
        "pred_tier": all_probs.argmax(axis=1),
    }
    results.update(per_year.drop(columns=["year", "n_test", "n_drafted"]).mean().to_dict())
    return results


def print_metrics(m: dict, indent: str = "  ") -> None:
    """Print the averaged ranking metrics from forward_chain_cv / evaluate_holdout."""
    print(f"{indent}NDCG@60 (rel = career VORP):   {m.get('ndcg60_value', float('nan')):.3f}   ← headline")
    print(f"{indent}NDCG@60 (rel = peak VORP):     {m.get('ndcg60_peak', float('nan')):.3f}")
    print(f"{indent}NDCG@60 (rel = value_z):       {m.get('ndcg60_z', float('nan')):.3f}")
    print(f"{indent}NBA players in right order:    {m.get('nba_order', float('nan')):.3f}   ← steadier; judge small changes on this")
    print(f"{indent}Draft AUC (board score):       {m.get('draft_auc', float('nan')):.3f}")
    if "lottery_auc" in m:
        print(f"{indent}Lottery AUC (p_lottery):       {m['lottery_auc']:.3f}")
    print(f"{indent}Spearman ρ (board, pick):      {m.get('spearman_pick', float('nan')):.3f}")
    print(f"{indent}NDCG@60 (rel = 61 − pick):     {m.get('ndcg60', float('nan')):.3f}")
    if "ndcg60_hybrid" in m:
        print(f"{indent}NDCG@60 (rel = 2^hybrid − 1):  {m['ndcg60_hybrid']:.3f}")
    print(f"{indent}Precision@30 (drafted):        {m.get('prec30', float('nan')):.3f}")
    if "n_prob50" in m:
        print(f"{indent}# draft_prob > 0.5 per class:  {m['n_prob50']:.0f}")


# ---------------------------------------------------------------------------
# Final model training (on all years)
# ---------------------------------------------------------------------------

def train_tier_classifier(
    pool: pd.DataFrame,
    feature_names: list[str],
    label_col: str = "pick_tier",
    n_seeds: int = 1,
) -> xgb.XGBClassifier | SeedEnsemble:
    """Train the draft tier classifier on all available data."""
    X = pool[feature_names]
    y = pool[label_col].values
    class_counts = np.bincount(y, minlength=4)
    class_weights = np.where(class_counts > 0, len(y) / (4 * class_counts), 1.0)
    sample_weights = class_weights[y]

    return _fit_seeds(xgb.XGBClassifier, CLASSIFIER_PARAMS, X, y, sample_weights, n_seeds)


def train_value_regressor(
    pool: pd.DataFrame,
    feature_names: list[str],
    target: str = "vorp_per_season",
    n_seeds: int = 1,
) -> xgb.XGBRegressor | SeedEnsemble:
    """Train VORP regressor on drafted players with valid outcomes."""
    drafted = pool[
        (pool["drafted"] == 1) &
        pool[target].notna()
    ].copy()

    # Down-weight recent draft classes (less NBA data accumulated yet)
    max_year = drafted["draft_year_col"].max()
    weight = np.where(drafted["draft_year_col"] >= max_year - 1, 0.5, 1.0)

    X = drafted[feature_names]
    y = drafted[target].values

    return _fit_seeds(xgb.XGBRegressor, REGRESSOR_PARAMS, X, y, weight, n_seeds)


# ---------------------------------------------------------------------------
# Prediction and ranking
# ---------------------------------------------------------------------------

def _model_cols(model: xgb.XGBModel, X: pd.DataFrame) -> pd.DataFrame:
    """The columns of X the model was trained on, in training order."""
    return X[list(model.feature_names_in_)]


def _minmax(s: pd.Series) -> pd.Series:
    """Min-max normalize a Series to [0, 1]. Returns 0.5 if all values are equal."""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def board_score(tier_score, proj_value, blend: bool) -> np.ndarray:
    """
    The number a board is sorted by — the single definition shared by the
    rankings, the holdout sheets and CV, so evaluation grades the board you read.
      default: tier_score
      blend:   BLEND_TIER_WEIGHT × minmax(tier_score) + rest × minmax(proj_value),
               min-max within the class
    """
    tier_score = pd.Series(np.asarray(tier_score, dtype=float))
    if not blend:
        return tier_score.to_numpy()
    proj_value = pd.Series(np.asarray(proj_value, dtype=float))
    return (BLEND_TIER_WEIGHT * _minmax(tier_score)
            + (1 - BLEND_TIER_WEIGHT) * _minmax(proj_value)).to_numpy()


def value_target(peak: bool = False, z: bool = False) -> tuple[str, str, str]:
    """(training target, projected-value column, file suffix) for the value regressor."""
    if peak and z:
        raise ValueError("choose one value target: --peak or --z")
    if z:
        return "value_z", "proj_value_z", "_z"
    if peak:
        return "peak_vorp_3yr", "proj_peak_vorp", "_peak"
    return "vorp_per_season", "proj_vorp_per_season", ""


def predict_draft_class(
    df_year: pd.DataFrame,
    tier_model: xgb.XGBClassifier,
    value_model: xgb.XGBRegressor,
    feature_names: list[str],
    blend: bool = False,
    peak: bool = False,
    size_models: dict | None = None,
    z: bool = False,
) -> pd.DataFrame:
    """
    Apply both models to a draft class (one row per prospect).
    Returns a ranked DataFrame with probabilities and projected value.

    If blend=True, ranks by blend_score (board_score: BLEND_TIER_WEIGHT tier, rest value).
    If peak=True, the value column is proj_peak_vorp (trained on peak_vorp_3yr);
    if z=True, proj_value_z (trained on the value_z composite).

    Only final-season rows are ranked when is_final_season is known for the
    class; otherwise every row is ranked (board reads "if he declared").
    """
    df_year = df_year.reset_index(drop=True)
    X, _, _, _ = build_features(df_year, size_models=size_models)
    X = X.reindex(columns=feature_names, fill_value=np.nan)

    final = final_season_mask(df_year)
    if final is None:
        print("  WARNING: is_final_season unknown for this class (no next-season Torvik data) — "
              "ranking ALL players; read the board as 'if he declared'.")
    else:
        df_year, X = df_year[final.values].reset_index(drop=True), X[final.values]
        print(f"  Ranking {len(df_year)} final-season players.")

    tier_probs = tier_model.predict_proba(_model_cols(tier_model, X))
    proj_vorp = value_model.predict(_model_cols(value_model, X))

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

    vorp_col = value_target(peak, z)[1]
    results[vorp_col] = proj_vorp.round(3)

    if blend:
        results["blend_score"] = board_score(results["tier_score"], results[vorp_col], blend).round(4)
        results = results.sort_values("blend_score", ascending=False).reset_index(drop=True)
    else:
        results = results.sort_values("tier_score", ascending=False).reset_index(drop=True)

    results.index = results.index + 1
    results.index.name = "rank"

    return results


# ---------------------------------------------------------------------------
# Holdout evaluation (EVAL_YEARS)
# ---------------------------------------------------------------------------

def evaluate_holdout(
    df: pd.DataFrame,
    tier_model: xgb.XGBClassifier,
    value_model: xgb.XGBRegressor,
    feature_names: list[str],
    eval_years: list[int],
    hybrid: bool = False,
    size_models: dict | None = None,
    blend: bool = False,
) -> dict:
    """
    True out-of-sample evaluation on years held out from training.

    Metrics (ranking_metrics on the board's sort column, board_score) are computed on each year's
    final-season population — the same population the model trains on and the
    CV evaluates — and averaged across years. Also saves a ranked sheet of the
    final-season rows for each year with actual pick outcomes.
    If hybrid=True, also reports NDCG@60 against hybrid tiers (immature for
    recent classes: few NBA seasons, so mostly equal to pick tier).
    """
    per_year, all_probs, all_tiers = [], [], []

    for year in eval_years:
        df_year = df[df["draft_year_col"] == year].copy()
        if df_year.empty:
            print(f"  No data for {year} — skipping.")
            continue

        # ── Feature matrix (built on the whole class, then restricted) ───────
        df_year = df_year.reset_index(drop=True)
        X_year, y_tier, _, _ = build_features(df_year, size_models=size_models)
        X_year = X_year.reindex(columns=feature_names, fill_value=np.nan)
        df_year["pick_tier"] = y_tier.values

        final = final_season_mask(df_year)
        if final is None:
            print(f"  WARNING: is_final_season unknown for {year} — evaluating on all rows.")
        else:
            df_year, X_year = df_year[final.values].reset_index(drop=True), X_year[final.values]

        probs = tier_model.predict_proba(_model_cols(tier_model, X_year))
        proj_vorp = value_model.predict(_model_cols(value_model, X_year))
        picks = pd.to_numeric(df_year["pick_number"], errors="coerce").values
        hybrid_tier = build_hybrid_labels(df_year)[0]["hybrid_tier"].values if hybrid else None
        score = board_score(probs @ np.arange(4), proj_vorp, blend)
        m = ranking_metrics(probs, picks, hybrid_tier, score=score, outcomes=df_year[OUTCOME_COLS])
        m.update({"year": year, "n_test": len(df_year), "n_drafted": int((~np.isnan(picks)).sum())})
        per_year.append(m)
        all_probs.append(probs)
        all_tiers.append(df_year["pick_tier"].values)

        # ── Ranked sheet (final-season prospects) ─────────────────────────────
        ranked = df_year[
            ["player_name", "team", "conference", "role", "bpm", "pts_per_game",
             "ts_pct", "pick_number", "pick_tier"]
        ].copy()
        ranked["p_lottery"]   = probs[:, 3].round(3)
        ranked["p_late_1st"]  = probs[:, 2].round(3)
        ranked["p_2nd_round"] = probs[:, 1].round(3)
        ranked["draft_prob"]  = (1 - probs[:, 0]).round(3)
        ranked["tier_score"]  = (probs @ np.arange(4)).round(3)
        ranked["proj_vorp"]   = proj_vorp.round(3)
        sort_col = "tier_score"
        if blend:
            ranked["blend_score"] = score.round(4)
            sort_col = "blend_score"
        ranked = ranked.sort_values(sort_col, ascending=False).reset_index(drop=True)
        ranked.index = ranked.index + 1
        ranked.index.name = "model_rank"

        out_path = DATA_FEATURES / f"holdout_{year}.csv"
        ranked.to_csv(out_path)

        # ── Per-year console output ───────────────────────────────────────────
        print(f"\n── Holdout {year} (n={m['n_test']} final-season, {m['n_drafted']} drafted) ──")
        print_metrics(m)

        print(f"\n  Classification Report ({year}):")
        print(classification_report(
            df_year["pick_tier"].values,
            probs.argmax(axis=1),
            labels=[0, 1, 2, 3],
            target_names=["Undrafted", "2nd Round", "Late 1st", "Lottery"],
            zero_division=0,
        ))

        # Model top-30 vs actual
        print(f"  Top 30 by model (vs actual outcome):")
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

        print(f"\n  Ranked sheet saved → {out_path}")

    # ── Aggregate across all eval years ──────────────────────────────────────
    if not per_year:
        return {}

    per_year = pd.DataFrame(per_year)
    all_probs = np.vstack(all_probs)
    all_tiers = np.concatenate(all_tiers)
    results = {"per_year": per_year, "true_tier": all_tiers, "pred_tier": all_probs.argmax(axis=1)}
    results.update(per_year.drop(columns=["year", "n_test", "n_drafted"]).mean().to_dict())

    years_str = " + ".join(str(y) for y in per_year["year"])
    print(f"\n── Holdout Summary ({years_str}, mean of per-year metrics) ──")
    print_metrics(results)
    print("\n  Classification Report (combined):")
    print(classification_report(
        all_tiers, results["pred_tier"],
        labels=[0, 1, 2, 3],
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

    if isinstance(model, SeedEnsemble):
        model = model.models[0]  # same seed as the single-model run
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

def _prepare(df_part: pd.DataFrame, size_models: dict) -> tuple[pd.DataFrame, list[str]]:
    """Build features for a slice of full_dataset and attach them (plus labels) as columns."""
    X_full, y_tier, y_vorp, feature_names = build_features(df_part, size_models=size_models)
    out = df_part.reset_index(drop=True)
    out["pick_tier"] = y_tier.values
    out["vorp_per_season"] = y_vorp.values
    for col in feature_names:
        out[col] = X_full[col].values
    return out, feature_names


def run(predict_year: int | None = None, hybrid: bool = False, blend: bool = False, peak: bool = False,
        n_seeds: int = DEFAULT_SEEDS, z: bool = False):
    DATA_FEATURES.mkdir(parents=True, exist_ok=True)

    label_col = "hybrid_tier" if hybrid else "pick_tier"
    seeds_suffix = f"_seeds{n_seeds}" if n_seeds != DEFAULT_SEEDS else ""
    vorp_target, vorp_col, value_suffix = value_target(peak, z)
    rankings_suffix = ("_hybrid" if hybrid else "") + ("_blend" if blend else "") + value_suffix + seeds_suffix
    if n_seeds > 1:
        base = CLASSIFIER_PARAMS["seed"]
        print(f"── SEED AVERAGING: {n_seeds} models per fit (seeds {base}–{base + n_seeds - 1}) ──\n")
    if hybrid:
        print("── HYBRID LABEL MODE ──")
        print(f"  Drafted players with ≥{HYBRID_MIN_SEASONS} NBA seasons relabeled by VORP/season")
        print(f"  Thresholds: ≥{VORP_TIER3} → tier 3, ≥{VORP_TIER2} → tier 2, "
              f"≥{VORP_TIER1} → tier 1, <{VORP_TIER1} → tier 0\n")

    print("Loading full dataset …")
    df = pd.read_csv(DATA_PROCESSED / "full_dataset.csv", low_memory=False)
    pred_yr = predict_year or PROSPECT_YEAR

    # Size models fitted once on every combine attendee, so single-class feature
    # builds (holdout, prediction) fill size the same way as training does
    size_models = fit_size_models(df)
    print(f"Size fill models: {', '.join(c.replace('combine_', '') for c in size_models)}")

    # Only use training years (where enough NBA data exists for outcome labels)
    print("\nBuilding feature matrix …")
    train_df, feature_names = _prepare(df[df["draft_year_col"].isin(TRAIN_YEARS)], size_models)
    print(f"Training rows: {len(train_df):,}")

    # has_combine is market signal: the regular model predicts the market and
    # keeps it; hybrid and value models estimate value and drop it
    value_features = [f for f in feature_names if f not in MARKET_FEATURES]
    tier_features = value_features if hybrid else feature_names
    print(f"Features: {len(tier_features)} tier model, {len(value_features)} value model")

    print("\nBuilding training pool (final college season rows, no BPM cutoff) …")
    pool = build_training_pool(train_df)
    print(f"Pool size: {len(pool):,} ({pool['drafted'].sum()} drafted, {(1-pool['drafted']).sum()} undrafted)")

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

    # ── Forward-chaining CV ───────────────────────────────────────────────────
    cv_years = [y for y in TRAIN_YEARS if y >= 2012]  # ≥4 earlier years to train on
    print(f"\n── Forward-chaining CV ({cv_years[0]}–{cv_years[-1]}, train on earlier years only) ──")
    print(f"  Grading each board by its sort column: {'blend_score' if blend else 'tier_score'}")
    cv_results = forward_chain_cv(pool, tier_features, cv_years,
                                  label_col=label_col, verbose=True, n_seeds=n_seeds,
                                  blend=blend, value_features=value_features, value_target=vorp_target)

    print("\n── CV Summary (final-season population, mean of per-year metrics) ──")
    print_metrics(cv_results, indent="")

    # Breakdown by tier
    true_t = cv_results["true_tier"]
    pred_t = cv_results["pred_tier"]
    tier_label = "Hybrid Tier" if hybrid else "Pick Tier"
    print(f"\nClassification Report (CV, {tier_label}):")
    print(classification_report(
        true_t, pred_t,
        labels=[0, 1, 2, 3],
        target_names=["Undrafted", "2nd Round", "Late 1st", "Lottery"],
        zero_division=0,
    ))

    # ── Models on TRAIN_YEARS: holdout evaluation (final model in hybrid mode) ─
    print(f"\n── Training on {TRAIN_YEARS[0]}–{TRAIN_YEARS[-1]} ──")
    holdout_model = train_tier_classifier(pool, tier_features, label_col=label_col, n_seeds=n_seeds)
    value_model = train_value_regressor(pool, value_features, target=vorp_target, n_seeds=n_seeds)

    print(f"\n── Holdout Evaluation on {EVAL_YEARS} ──")
    holdout_results = evaluate_holdout(df, holdout_model, value_model, feature_names, EVAL_YEARS,
                                       hybrid=hybrid, size_models=size_models, blend=blend)

    # ── Final tier model for the prediction year ─────────────────────────────
    # Hybrid: NBA-outcome labels are immature after TRAIN_YEARS, keep that model.
    # Regular: draft labels are final once the draft happens, so use every
    # labeled final-season row from years before the prediction year.
    if hybrid:
        tier_model, final_pool = holdout_model, pool
    else:
        final_df, final_features = _prepare(df[df["draft_year_col"] < pred_yr], size_models)
        assert final_features == feature_names
        final_pool = build_training_pool(final_df)
        print(f"\n── Training final tier model on {final_pool['draft_year_col'].min()}–"
              f"{final_pool['draft_year_col'].max()} ({len(final_pool):,} final-season rows, "
              f"{final_pool['drafted'].sum()} drafted) ──")
        tier_model = train_tier_classifier(final_pool, tier_features, label_col=label_col, n_seeds=n_seeds)

    # Save models
    model_dir = DATA_FEATURES / "models"
    model_dir.mkdir(exist_ok=True)
    classifier_path = model_dir / f"tier_classifier{rankings_suffix}.pkl"
    with open(classifier_path, "wb") as f:
        pickle.dump(tier_model, f)
    value_regressor_name = f"value_regressor{value_suffix}{seeds_suffix}.pkl"
    with open(model_dir / value_regressor_name, "wb") as f:
        pickle.dump(value_model, f)
    pd.Series(feature_names).to_csv(model_dir / "feature_names.csv", index=False)
    print(f"Models saved → {model_dir}/")

    # ── SHAP importance ───────────────────────────────────────────────────────
    print("\nGenerating SHAP feature importance …")
    X_sample = final_pool[tier_features].head(500)
    try:
        explain_predictions(
            tier_model, X_sample, tier_features,
            save_path=DATA_FEATURES / "shap_tier_classifier.png",
        )
    except Exception as e:
        print(f"  SHAP plot failed: {e}")

    # ── Apply to current prospect year ───────────────────────────────────────
    print(f"\n── Predicting {pred_yr} draft class ──")
    df_prospect = df[df["draft_year_col"] == pred_yr].copy()

    if df_prospect.empty:
        print(f"  No data for {pred_yr} — run pipeline with that year first.")
        return tier_model, value_model, cv_results

    rankings = predict_draft_class(df_prospect, tier_model, value_model, feature_names, blend=blend, peak=peak,
                                   size_models=size_models, z=z)
    out_path = DATA_FEATURES / f"rankings_{pred_yr}{rankings_suffix}.csv"
    rankings.to_csv(out_path)
    print(f"Saved {len(rankings)} player rankings → {out_path}")
    rank_col = "blend_score" if blend else "tier_score"
    print(f"\nTop 30 (sorted by {rank_col}):")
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
                        help="Rank by blend_score = BLEND_TIER_WEIGHT*norm(tier_score) + rest*norm(proj_vorp)")
    parser.add_argument("--peak", action="store_true",
                        help="Train value regressor on peak_vorp_3yr instead of career avg vorp_per_season")
    parser.add_argument("--z", action="store_true",
                        help="Train value regressor on the value_z composite (z-scored VORP, WS/48, BPM, minutes)")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                        help=f"Average this many XGBoost seeds per model (default {DEFAULT_SEEDS}; 1 = single model)")
    parser.add_argument("--year", type=int, default=None,
                        help="Draft year to predict (default: PROSPECT_YEAR in config)")
    args = parser.parse_args()

    model_dir = DATA_FEATURES / "models"

    if args.predict or args.holdout:
        suffix = "_hybrid" if args.hybrid else ""
        classifier_path = model_dir / f"tier_classifier{suffix}.pkl"
        with open(classifier_path, "rb") as f:
            tier_model = pickle.load(f)
        value_regressor_name = f"value_regressor{value_target(args.peak, args.z)[2]}.pkl"
        with open(model_dir / value_regressor_name, "rb") as f:
            value_model = pickle.load(f)
        feature_names = pd.read_csv(model_dir / "feature_names.csv").iloc[:, 0].tolist()
        df = pd.read_csv(DATA_PROCESSED / "full_dataset.csv", low_memory=False)
        size_models = fit_size_models(df)

        if args.holdout:
            if not args.hybrid:
                print("Note: the saved regular-mode classifier is trained on all years before the "
                      "prediction year, so EVAL_YEARS may be in-sample here.")
            evaluate_holdout(df, tier_model, value_model, feature_names, EVAL_YEARS, hybrid=args.hybrid,
                             size_models=size_models, blend=args.blend)
        else:
            yr = args.year or PROSPECT_YEAR
            df_yr = df[df["draft_year_col"] == yr].copy()
            rankings = predict_draft_class(df_yr, tier_model, value_model, feature_names, blend=args.blend,
                                           peak=args.peak, size_models=size_models, z=args.z)
            print(rankings.head(50).to_string())
    else:
        run(predict_year=args.year, hybrid=args.hybrid, blend=args.blend, peak=args.peak, n_seeds=args.seeds,
            z=args.z)
