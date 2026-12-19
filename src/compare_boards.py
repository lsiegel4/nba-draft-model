"""
Side-by-side view of three boards for one draft class, to show where they disagree:

  regular       — where the market will draft him (src/models.py)
  hybrid_blend  — expected NBA value: hybrid tiers + value regressor (src/models.py --hybrid --blend)
  hurdle        — expected NBA value: P(made NBA) × value if made (src/hurdle.py)

hybrid_blend and hurdle are co-equal value boards. On forward CV (2012–22) all three
tie on the headline metric (NDCG@60 vs career VORP ≈ 0.65), so no board overrules the
others: the disagreements are the information.
  value pick  — top-60 on a value board, outside the regular top 60
  market pick — top-60 on the regular board, outside both value boards' top 60

The average rank orders the table; it is a view, not a graded board.

Usage:
    python src/compare_boards.py --year 2026      # needs the three rankings files for that year
Output:
    data/features/board_compare_{year}.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DATA_FEATURES, PROSPECT_YEAR

# board name → (rankings file suffix, extra columns to carry over)
BOARDS = {
    "regular": ("", ["role", "draft_prob"]),
    "hybrid_blend": ("_hybrid_blend", ["blend_score"]),
    "hurdle": ("_hurdle", ["p_nba", "exp_vorp"]),
}
TOP = 60  # picks in a draft


def compare(year: int) -> pd.DataFrame:
    merged = None
    for name, (suffix, extra) in BOARDS.items():
        path = DATA_FEATURES / f"rankings_{year}{suffix}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run the {name} board for {year} first")
        board = pd.read_csv(path).rename(columns={"rank": f"rank_{name}"})
        board = board[["player_name", "team", f"rank_{name}"] + extra]
        merged = board if merged is None else merged.merge(board, on=["player_name", "team"], how="outer")

    ranks = merged[[f"rank_{name}" for name in BOARDS]]
    merged["avg_rank"] = ranks.mean(axis=1).round(1)
    merged["spread"] = ranks.max(axis=1) - ranks.min(axis=1)
    best_value = merged[["rank_hybrid_blend", "rank_hurdle"]].min(axis=1)
    worst_value = merged[["rank_hybrid_blend", "rank_hurdle"]].max(axis=1)
    # > 0: a value board ranks him higher than the market does
    merged["value_vs_market"] = merged["rank_regular"] - best_value
    merged["flag"] = ""
    merged.loc[(best_value <= TOP) & (merged["rank_regular"] > TOP), "flag"] = "value pick"
    merged.loc[(merged["rank_regular"] <= TOP) & (worst_value > TOP), "flag"] = "market pick"
    return merged.sort_values("avg_rank").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare regular, hybrid blend and hurdle boards")
    parser.add_argument("--year", type=int, default=PROSPECT_YEAR)
    args = parser.parse_args()

    table = compare(args.year)
    out_path = DATA_FEATURES / f"board_compare_{args.year}.csv"
    table.to_csv(out_path, index=False)
    print(f"Saved {len(table)} players → {out_path}")

    cols = ["player_name", "team", "rank_regular", "rank_hybrid_blend", "rank_hurdle", "avg_rank", "flag"]
    print(f"\nTop 30 by average rank:\n{table.head(30)[cols].to_string()}")
    for flag in ("value pick", "market pick"):
        sub = table[table["flag"] == flag]
        print(f"\n{flag}s ({len(sub)}):\n{sub[cols].to_string() if len(sub) else '  none'}")
