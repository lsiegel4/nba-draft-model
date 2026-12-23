"""
Hurdle model: expected NBA value of every final-season college player.

  P(made NBA)    — binary XGBoost classifier on all final-season players;
                   "made NBA" = at least HURDLE_MIN_MINUTES career NBA minutes
  value if made  — XGBoost regressor of career VORP per season clipped at 0, trained
                   on the players who cleared the hurdle (drafted AND undrafted)
  exp_vorp       — P(made NBA) × value if made; players who never make it count
                   as 0 (short careers average ~0 VORP anyway). Boards sort by it.

VORP's zero is replacement level, and a team can always bench or cut a player, so
a below-replacement career is worth no less than none: the target is clipped at 0.
That also makes exp_vorp the expected relevance of the headline metric, which
scores career VORP clipped at 0.

With --z the value-if-made target is value_z (a composite of VORP, shrunk WS/48,
shrunk BPM and minutes per season, zeroed at replacement level; see nba_metrics.py),
also clipped at 0. P(made NBA) is unchanged. The headline metric still scores
career VORP; NDCG@60 vs value_z is printed alongside it.

Market-blind: no draft-position labels and no market features (has_combine).
Graded with the same forward CV, ranking_metrics and headline metric (NDCG@60
vs career VORP) as the modes in models.py, so the numbers compare directly.

Usage:
    python src/hurdle.py              # CV + holdout (EVAL_YEARS), predict PROSPECT_YEAR
    python src/hurdle.py --year 2025
    python src/hurdle.py --seeds 1    # single model instead of the 5-seed average
    python src/hurdle.py --z          # value if made = value_z (outputs suffixed _z)
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DATA_FEATURES, DATA_PROCESSED, EVAL_YEARS, PROSPECT_YEAR, TRAIN_YEARS
from src.features import MARKET_FEATURES, build_features, fit_size_models
from src.models import (
    CLASSIFIER_PARAMS,
    DEFAULT_SEEDS,
    OUTCOME_COLS,
    REGRESSOR_PARAMS,
    SeedEnsemble,
    _fit_seeds,
    _model_cols,
    _prepare,
    build_hybrid_labels,
    build_training_pool,
    final_season_mask,
    print_metrics,
    ranking_metrics,
    value_target,
)

# Career NBA minutes needed to count as "made the NBA" (a real role, not a cameo)
HURDLE_MIN_MINUTES = 500

# Default value-if-made target (--z swaps in value_z), clipped at 0 in train_hurdle
# (matches the headline metric's relevance)
VALUE_TARGET = "vorp_per_season"

# Lowest value-if-made a player can be given. The regressor can predict slightly
# below 0, and P × a negative number ranks likely NBA players under everyone else.
MIN_VALUE_IF_NBA = 0.05

# Same trees as the tier classifier, but one yes/no output. No class weights:
# exp_vorp multiplies P by a value, so P must stay a calibrated probability.
NBA_CLASSIFIER_PARAMS = {k: v for k, v in CLASSIFIER_PARAMS.items() if k != "num_class"}
NBA_CLASSIFIER_PARAMS.update({"objective": "binary:logistic", "eval_metric": "logloss"})


def made_nba(df: pd.DataFrame) -> np.ndarray:
    """1 if the player logged at least HURDLE_MIN_MINUTES career NBA minutes, else 0."""
    minutes = pd.to_numeric(df["career_mp"], errors="coerce").fillna(0)
    return (minutes >= HURDLE_MIN_MINUTES).astype(int).to_numpy()


def value_cols(z: bool = False) -> tuple[str, str]:
    """Board column names for (value if made, expected value): VORP units, or value_z units with --z."""
    return ("proj_value_z_if_nba", "exp_value_z") if z else ("proj_vorp_if_nba", "exp_vorp")


def train_hurdle(pool: pd.DataFrame, features: list[str], n_seeds: int = DEFAULT_SEEDS,
                 target: str = VALUE_TARGET):
    """Fit both parts on the pool's final-season rows: (P(made NBA) classifier, value regressor)."""
    y = made_nba(pool)
    classifier = _fit_seeds(xgb.XGBClassifier, NBA_CLASSIFIER_PARAMS, pool[features], y, None, n_seeds)

    made = pool[y == 1]
    # Down-weight the two most recent classes (careers still short), as train_value_regressor does
    weight = np.where(made["draft_year_col"] >= made["draft_year_col"].max() - 1, 0.5, 1.0)
    regressor = _fit_seeds(xgb.XGBRegressor, REGRESSOR_PARAMS, made[features],
                           made[target].clip(lower=0).to_numpy(), weight, n_seeds)
    return classifier, regressor


def hurdle_score(p_nba, proj_value) -> np.ndarray:
    """The number a hurdle board is sorted by: P(made NBA) × value if made."""
    return np.asarray(p_nba, dtype=float) * np.asarray(proj_value, dtype=float)


def predict_hurdle(classifier, regressor, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p_nba, value if made, exp_vorp) for each row of X."""
    p_nba = classifier.predict_proba(_model_cols(classifier, X))[:, 1]
    proj = np.maximum(regressor.predict(_model_cols(regressor, X)), MIN_VALUE_IF_NBA)
    return p_nba, proj, hurdle_score(p_nba, proj)


def calibration_metrics(p_nba: np.ndarray, made: np.ndarray) -> dict:
    """How good P(made NBA) is as a probability, not just as a ranking."""
    out = {"brier": float(np.mean((p_nba - made) ** 2)),
           "mean_p_nba": float(p_nba.mean()), "made_rate": float(made.mean())}
    if 0 < made.sum() < len(made):
        out["nba_auc"] = roc_auc_score(made, p_nba)
    return out


def _class_metrics(df_rows: pd.DataFrame, p_nba, score) -> dict:
    picks = pd.to_numeric(df_rows["pick_number"], errors="coerce").values
    m = ranking_metrics(None, picks, df_rows["hybrid_tier"].values, score=score,
                        outcomes=df_rows[OUTCOME_COLS])
    m.update(calibration_metrics(p_nba, made_nba(df_rows)))
    m.update({"n_test": len(df_rows), "n_drafted": int((~np.isnan(picks)).sum()),
              "n_made": int(made_nba(df_rows).sum())})
    return m


def print_calibration(m: dict, indent: str = "  ") -> None:
    print(f"{indent}P(made NBA) AUC:               {m.get('nba_auc', float('nan')):.3f}")
    print(f"{indent}Brier score:                   {m.get('brier', float('nan')):.4f}")
    print(f"{indent}Mean P(made NBA) vs actual:    {m.get('mean_p_nba', float('nan')):.3f} vs "
          f"{m.get('made_rate', float('nan')):.3f}")


def shap_plot(model, X: pd.DataFrame, save_path: Path, max_display: int = 20) -> None:
    """
    SHAP summary for P(made NBA), from XGBoost's built-in TreeSHAP (pred_contribs):
    shap's TreeExplainer can't parse the base_score of xgboost 3.x binary models.
    Ensembles are explained by their first member (same seed as a single-model run).
    """
    import matplotlib.pyplot as plt
    import shap

    member = model.models[0] if isinstance(model, SeedEnsemble) else model
    contribs = member.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]  # drop bias
    plt.figure(figsize=(10, 8))
    shap.summary_plot(contribs, X, max_display=max_display, show=False)
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"SHAP plot saved → {save_path}")


def hurdle_cv(pool: pd.DataFrame, features: list[str], years: list[int],
              n_seeds: int = DEFAULT_SEEDS, verbose: bool = True,
              target: str = VALUE_TARGET) -> dict:
    """
    Forward-chaining CV, as forward_chain_cv: for each test year, fit both parts
    on earlier years only and grade the test year's expected-value board.
    results["boards"] holds every test year's scored players.
    """
    per_year, boards = [], []
    for test_year in years:
        train = pool[pool["draft_year_col"] < test_year]
        test = pool[pool["draft_year_col"] == test_year]
        if test.empty:
            continue
        classifier, regressor = train_hurdle(train, features, n_seeds, target)
        p_nba, _, score = predict_hurdle(classifier, regressor, test[features])
        m = _class_metrics(test, p_nba, score)
        m["year"] = test_year
        per_year.append(m)
        boards.append(test[["player_name", "team", "draft_year_col"]].assign(p_nba=p_nba, exp_value=score))
        if verbose:
            print(f"  {test_year}: n={m['n_test']}, made={m['n_made']} | "
                  f"NDCG@60(value)={m['ndcg60_value']:.3f} (z)={m['ndcg60_z']:.3f} NBA AUC={m.get('nba_auc', float('nan')):.3f} "
                  f"mean P={m['mean_p_nba']:.3f} vs {m['made_rate']:.3f} | "
                  f"draft AUC={m.get('draft_auc', float('nan')):.3f} NDCG@60(pick)={m['ndcg60']:.3f}")
    per_year = pd.DataFrame(per_year)
    results = {"per_year": per_year, "boards": pd.concat(boards, ignore_index=True)}
    results.update(per_year.drop(columns=["year", "n_test", "n_drafted", "n_made"]).mean().to_dict())
    return results


def _score_class(df_year: pd.DataFrame, classifier, regressor, feature_names: list[str],
                 size_models: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Features for one class (built on the whole class), restricted to final-season rows, then scored."""
    df_year = df_year.reset_index(drop=True)
    X, y_tier, _, _ = build_features(df_year, size_models=size_models)
    X = X.reindex(columns=feature_names, fill_value=np.nan)
    df_year["pick_tier"] = y_tier.values  # build_hybrid_labels starts from it
    final = final_season_mask(df_year)
    if final is None:
        print("  WARNING: is_final_season unknown for this class — scoring ALL players; "
              "read the board as 'if he declared'.")
    else:
        df_year, X = df_year[final.values].reset_index(drop=True), X[final.values]
    p_nba, proj, score = predict_hurdle(classifier, regressor, X)
    return df_year, p_nba, proj, score


def hurdle_holdout(df: pd.DataFrame, classifier, regressor, feature_names: list[str],
                   eval_years: list[int], size_models: dict, z: bool = False) -> dict:
    """Out-of-sample check on EVAL_YEARS (careers still short: value metrics are immature)."""
    per_year = []
    for year in eval_years:
        df_year = df[df["draft_year_col"] == year]
        if df_year.empty:
            print(f"  No data for {year} — skipping.")
            continue
        df_year, p_nba, proj, score = _score_class(df_year, classifier, regressor, feature_names, size_models)
        df_year["hybrid_tier"] = build_hybrid_labels(df_year)[0]["hybrid_tier"].values
        m = _class_metrics(df_year, p_nba, score)
        m["year"] = year
        per_year.append(m)

        sheet = df_year[["player_name", "team", "conference", "role", "bpm", "pts_per_game",
                         "ts_pct", "pick_number", "career_mp", "vorp_per_season", "value_z"]].copy()
        proj_col, exp_col = value_cols(z)
        sheet["p_nba"], sheet[proj_col], sheet[exp_col] = p_nba, proj, score
        sheet = sheet.sort_values(exp_col, ascending=False).reset_index(drop=True).round(3)
        sheet.index = sheet.index + 1
        sheet.index.name = "model_rank"
        sheet.to_csv(DATA_FEATURES / f"holdout_{year}_hurdle{'_z' if z else ''}.csv")
        print(f"  {year}: n={m['n_test']}, made={m['n_made']} | NDCG@60(value)={m['ndcg60_value']:.3f} "
              f"NBA AUC={m.get('nba_auc', float('nan')):.3f} draft AUC={m.get('draft_auc', float('nan')):.3f}")
    per_year = pd.DataFrame(per_year)
    results = {"per_year": per_year}
    results.update(per_year.drop(columns=["year", "n_test", "n_drafted", "n_made"]).mean().to_dict())
    return results


def predict_hurdle_class(df_year: pd.DataFrame, classifier, regressor, feature_names: list[str],
                         size_models: dict, z: bool = False) -> pd.DataFrame:
    """Ranked hurdle board for one draft class (sorted by expected value)."""
    df_year, p_nba, proj, score = _score_class(df_year, classifier, regressor, feature_names, size_models)
    board = df_year[["player_name", "team", "conference", "role", "pts_per_game", "reb_per_game",
                     "ast_per_game", "bpm", "ts_pct", "usg_pct"]].copy()
    proj_col, exp_col = value_cols(z)
    board["p_nba"], board[proj_col], board[exp_col] = p_nba, proj, score
    board = board.sort_values(exp_col, ascending=False).reset_index(drop=True).round(3)
    board.index = board.index + 1
    board.index.name = "rank"
    return board


def run(predict_year: int | None = None, n_seeds: int = DEFAULT_SEEDS, z: bool = False):
    DATA_FEATURES.mkdir(parents=True, exist_ok=True)
    pred_yr = predict_year or PROSPECT_YEAR
    suffix = f"_seeds{n_seeds}" if n_seeds != DEFAULT_SEEDS else ""
    target, _, value_suffix = value_target(z=z)  # ("vorp_per_season", …, "") or ("value_z", …, "_z")
    proj_col, exp_col = value_cols(z)
    print(f"── HURDLE MODEL: P(≥{HURDLE_MIN_MINUTES} NBA minutes) × "
          f"{'value_z' if z else 'career VORP/season'} if made "
          f"({n_seeds} seed{'s' if n_seeds > 1 else ''} per fit) ──\n")

    print("Loading full dataset …")
    df = pd.read_csv(DATA_PROCESSED / "full_dataset.csv", low_memory=False)
    if "career_mp" not in df.columns:
        raise KeyError("full_dataset.csv has no career_mp — rerun src/pipeline.py")
    size_models = fit_size_models(df)

    train_df, feature_names = _prepare(df[df["draft_year_col"].isin(TRAIN_YEARS)], size_models)
    features = [f for f in feature_names if f not in MARKET_FEATURES]
    pool = build_training_pool(train_df)
    pool["hybrid_tier"] = build_hybrid_labels(pool)[0]["hybrid_tier"].values  # secondary metric only
    made = made_nba(pool)
    print(f"Pool: {len(pool):,} final-season players {TRAIN_YEARS[0]}–{TRAIN_YEARS[-1]} | "
          f"made NBA: {made.sum()} ({made.mean():.1%}; {int(made[pool['drafted'].values == 1].sum())} drafted, "
          f"{int(made[pool['drafted'].values == 0].sum())} undrafted) | {len(features)} features")

    cv_years = [y for y in TRAIN_YEARS if y >= 2012]  # same years as models.py
    print(f"\n── Forward-chaining CV ({cv_years[0]}–{cv_years[-1]}, train on earlier years only) ──")
    cv_results = hurdle_cv(pool, features, cv_years, n_seeds, target=target)
    print("\n── CV Summary (final-season population, mean of per-year metrics) ──")
    print_metrics(cv_results, indent="")
    print_calibration(cv_results, indent="")
    # Out-of-sample boards for past classes, read by steals_reaches.py
    cv_results["boards"].rename(columns={"exp_value": exp_col}).to_csv(
        DATA_FEATURES / f"cv_hurdle{value_suffix}{suffix}.csv", index=False)

    # NBA outcomes are immature after TRAIN_YEARS, so (as in hybrid mode) the
    # TRAIN_YEARS model is used for both the holdout and the prediction year
    print(f"\n── Training on {TRAIN_YEARS[0]}–{TRAIN_YEARS[-1]} ──")
    classifier, regressor = train_hurdle(pool, features, n_seeds, target)

    print(f"\n── Holdout Evaluation on {EVAL_YEARS} ──")
    holdout = hurdle_holdout(df, classifier, regressor, feature_names, EVAL_YEARS, size_models, z)
    print("\nHoldout Summary:")
    print_metrics(holdout)
    print_calibration(holdout)

    model_dir = DATA_FEATURES / "models"
    model_dir.mkdir(exist_ok=True)
    with open(model_dir / f"nba_classifier{suffix}.pkl", "wb") as f:
        pickle.dump(classifier, f)
    with open(model_dir / f"value_regressor_hurdle{value_suffix}{suffix}.pkl", "wb") as f:
        pickle.dump(regressor, f)
    print(f"Models saved → {model_dir}/")

    print("\nGenerating SHAP feature importance (P(made NBA)) …")
    try:
        shap_plot(classifier, pool[features].head(500), DATA_FEATURES / "shap_nba_classifier.png")
    except Exception as e:
        print(f"  SHAP plot failed: {e}")

    print(f"\n── Predicting {pred_yr} draft class ──")
    df_prospect = df[df["draft_year_col"] == pred_yr]
    if df_prospect.empty:
        print(f"  No data for {pred_yr} — run pipeline with that year first.")
        return cv_results
    board = predict_hurdle_class(df_prospect, classifier, regressor, feature_names, size_models, z)
    out_path = DATA_FEATURES / f"rankings_{pred_yr}_hurdle{value_suffix}{suffix}.csv"
    board.to_csv(out_path)
    print(f"Saved {len(board)} player rankings → {out_path}")
    print(f"\nTop 30 (sorted by {exp_col}):")
    print(board.head(30)[["player_name", "team", "role", "bpm", "ts_pct",
                          "p_nba", proj_col, exp_col]].to_string())
    return cv_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hurdle model: P(made NBA) × value if made")
    parser.add_argument("--year", type=int, default=None,
                        help="Draft year to predict (default: PROSPECT_YEAR in config)")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS,
                        help=f"Average this many XGBoost seeds per model (default {DEFAULT_SEEDS}; 1 = single model)")
    parser.add_argument("--z", action="store_true",
                        help="Value if made = value_z composite instead of career VORP/season")
    args = parser.parse_args()
    run(predict_year=args.year, n_seeds=args.seeds, z=args.z)
