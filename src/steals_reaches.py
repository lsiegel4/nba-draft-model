"""
Steals and reaches: where the hurdle board disagrees with the actual draft.

  gap   — college pick order − hurdle rank. +14 = he went 14 spots later than the
          hurdle board had him. The boards only cover college players, so picks are
          re-counted among them (the 20th pick may be the 17th college player taken).
  steal — picked at least 2x later than his hurdle rank, and at least 5 spots later
  reach — picked at least 2x earlier than his hurdle rank, and at least 5 spots earlier

This is a report, not a model: picks are only compared with finished boards and never
feed back into them. The track record applies the same rule to past classes, using
boards made without seeing those classes (forward CV 2012–2022, holdout 2023–2025).

Usage:
    python src/steals_reaches.py                  # PROSPECT_YEAR
    python src/steals_reaches.py --year 2024
Needs:
    data/features/ boards from src/hurdle.py, and for PROSPECT_YEAR the hybrid blend
    board (src/models.py --hybrid --blend), shown beside the hurdle rank
Output:
    data/features/steals_reaches_{year}.csv       # every drafted player + undrafted top 60
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DATA_FEATURES, DATA_PROCESSED, EVAL_YEARS, PROSPECT_YEAR

KEY = ["player_name", "team", "draft_year_col"]
TOP = 60        # undrafted players are listed down to this hurdle rank
MIN_RATIO = 2   # steal/reach: pick order and hurdle rank differ by this factor …
MIN_GAP = 5     # … and by this many spots (2nd vs 1st is not a disagreement)


def load_boards() -> pd.DataFrame:
    """Every class with an out-of-sample hurdle board: CV years, holdout years, PROSPECT_YEAR."""
    paths = {year: DATA_FEATURES / f"holdout_{year}_hurdle.csv" for year in EVAL_YEARS}
    paths[PROSPECT_YEAR] = DATA_FEATURES / f"rankings_{PROSPECT_YEAR}_hurdle.csv"
    boards = [pd.read_csv(DATA_FEATURES / "cv_hurdle.csv")]
    boards += [pd.read_csv(path).assign(draft_year_col=year) for year, path in paths.items()]
    return pd.concat(boards)[KEY + ["p_nba", "exp_vorp"]]


def add_gaps(boards: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Add actual picks, NBA outcomes, hurdle_rank, college_pick, gap and call."""
    actual = dataset.loc[dataset["is_final_season"] == 1,
                         KEY + ["class_year", "pick_number", "vorp_per_season", "career_mp"]]
    df = boards.merge(actual, on=KEY, how="left", validate="1:1", indicator=True)
    if (df["_merge"] != "both").any():
        raise ValueError("Boards and full_dataset.csv disagree on who is in a class — rerun src/hurdle.py")
    df = df.drop(columns="_merge")

    by_year = df.groupby("draft_year_col")
    df["hurdle_rank"] = by_year["exp_vorp"].rank(ascending=False, method="first").astype(int)
    df["college_pick"] = by_year["pick_number"].rank()
    df["gap"] = df["college_pick"] - df["hurdle_rank"]

    ratio = df["college_pick"] / df["hurdle_rank"]
    df["call"] = np.where(df["pick_number"].isna(), "undrafted", "agree")
    df.loc[(ratio >= MIN_RATIO) & (df["gap"] >= MIN_GAP), "call"] = "steal"
    df.loc[(ratio <= 1 / MIN_RATIO) & (df["gap"] <= -MIN_GAP), "call"] = "reach"
    return df


def track_record(df: pd.DataFrame) -> pd.DataFrame:
    """
    How past calls turned out. vs_slot = career VORP/season minus what that draft slot
    usually returns (quadratic in log pick order, fitted on these same classes).
    """
    d = df[(df["draft_year_col"] < PROSPECT_YEAR) & df["college_pick"].notna()].copy()
    vorp, log_pick = d["vorp_per_season"].fillna(0), np.log(d["college_pick"])
    d["vs_slot"] = vorp - np.polyval(np.polyfit(log_pick, vorp, 2), log_pick)
    out = d.groupby("call")["vs_slot"].agg(players="size", vs_slot="mean", std_error="sem")
    out["beat_slot"] = d["vs_slot"].gt(0).groupby(d["call"]).mean()
    return out.loc[["steal", "agree", "reach"]].round(2)


def report(year: int) -> pd.DataFrame:
    dataset = pd.read_csv(DATA_PROCESSED / "full_dataset.csv", low_memory=False)
    df = add_gaps(load_boards(), dataset)
    table = df[df["draft_year_col"] == year]
    if table.empty:
        raise SystemExit(f"No out-of-sample hurdle board for {year}")

    shown = ["player_name", "team", "pick_number", "college_pick", "hurdle_rank", "gap", "p_nba", "exp_vorp"]
    if year == PROSPECT_YEAR:
        blend = pd.read_csv(DATA_FEATURES / f"rankings_{year}_hybrid_blend.csv")
        blend = blend[["player_name", "team", "rank"]].rename(columns={"rank": "blend_rank"})
        table = table.merge(blend, on=["player_name", "team"], how="left", validate="1:1")
        shown.insert(5, "blend_rank")
        # Only one, unfinished, later season exists: a hurt returner looks like he left college
        table["note"] = np.where((table["call"] == "undrafted") & (table["class_year"] != "Sr"),
                                 "may still be in college", "")
        shown.append("note")
    else:
        shown.append("vorp_per_season")

    table = table[table["pick_number"].notna() | (table["hurdle_rank"] <= TOP)]
    table = table.astype({"pick_number": "Int64", "college_pick": "Int64", "gap": "Int64"})
    table = table.sort_values("hurdle_rank")[["call"] + shown].round(3)
    out_path = DATA_FEATURES / f"steals_reaches_{year}.csv"
    table.to_csv(out_path, index=False)

    lists = [("steal", "STEALS", "hurdle_rank"), ("reach", "REACHES", "pick_number"),
             ("undrafted", f"UNDRAFTED, hurdle top {TOP}", "hurdle_rank")]
    for call, title, order in lists:
        rows = table[table["call"] == call].sort_values(order)
        print(f"\n── {year} {title} ({len(rows)}) ──")
        print(rows[shown].to_string(index=False, na_rep="-") if len(rows) else "  none")
    print("\n── Track record, 2012–2025 drafts (VORP per season vs what the draft slot usually returns) ──")
    print(track_record(df).to_string())
    print(f"\nSaved {len(table)} players → {out_path}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Steals and reaches: hurdle rank vs actual draft order")
    parser.add_argument("--year", type=int, default=PROSPECT_YEAR)
    report(parser.parse_args().year)
