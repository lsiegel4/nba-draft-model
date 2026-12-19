"""
Box-score value metrics computed from NBA.com game logs (scrapers/nba_stats.py)
for every NBA player-season from 2008-09 on, drafted or undrafted:

  Win Shares   OWS, DWS, WS, WS/48 — Dean Oliver's individual offensive and
               defensive ratings turned into wins (Basketball-Reference method).
  BPM 2.0      OBPM, DBPM, BPM — Daniel Myers' published coefficient table,
               interpolated by estimated position and offensive role, then
               team-adjusted.
  VORP         (BPM + 2.0) x share of team minutes x team games / 82.

The formulas are public, but the numbers will not match Basketball-Reference
exactly: BBRef uses schedule-adjusted team ratings and exact minutes, NBA.com
game logs round minutes to whole numbers, and BPM's small position/role
constants are left out.

Traded players are computed per team stint against that team's season totals,
then combined (counting stats summed, rates weighted by minutes).

Output: data/processed/nba_player_seasons.csv  one row per player-season
        data/processed/nba_careers.csv         one row per player: career + peak labels

Usage:
    python src/nba_metrics.py                  # every season found in data/raw
    python src/nba_metrics.py --seasons 2024 2025
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DATA_PROCESSED, DATA_RAW

STATS = ["min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
         "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts", "plus_minus"]

# ── BPM 2.0 published coefficients: (value at 1, value at 5) ────────────────
# Position-varying stats interpolate on position (1 = PG … 5 = C);
# fga/fta interpolate on offensive role (1 = creator … 5 = receiver).
BPM_COEF = {
    "pts_adj": (0.860, 0.860), "fg3m": (0.389, 0.389), "ast": (0.580, 1.034),
    "tov": (-0.964, -0.964), "oreb": (0.613, 0.181), "dreb": (0.116, 0.181),
    "stl": (1.369, 1.008), "blk": (1.327, 0.703), "pf": (-0.367, -0.367),
    "fga": (-0.560, -0.780), "fta": (-0.246, -0.343),
}
OBPM_COEF = {
    "pts_adj": (0.605, 0.605), "fg3m": (0.477, 0.477), "ast": (0.476, 0.476),
    "tov": (-0.579, -0.882), "oreb": (0.606, 0.422), "dreb": (-0.112, 0.103),
    "stl": (0.177, 0.294), "blk": (0.725, 0.097), "pf": (-0.439, -0.439),
    "fga": (-0.330, -0.472), "fta": (-0.145, -0.208),
}
ROLE_STATS = {"fga", "fta"}
# Constants: position constant applies below position 3 (full value at 1, zero at 3);
# role constant is its value at role 1 and its negative at role 5.
BPM_CONST = {"position": -0.818, "role": -2.774}
OBPM_CONST = {"position": -1.698, "role": -0.860}
POSITION_REG = {"const": 2.130, "trb": 8.668, "stl": -2.486, "pf": 0.992, "ast": -3.536, "blk": 1.667}
ROLE_REG = {"const": 6.00, "ast": -6.642, "thresh_pts": -8.544}
THRESHOLD_MARGIN = 0.33    # threshold points: points above (team pts/TSA − 0.33) per TSA
PRIOR_MINUTES = 50.0       # listed position / role prior each count as 50 minutes of evidence
ROLE_PRIOR = 4.0
LEAD_EFFECT = 0.35         # team target adds LEAD_EFFECT/2 x average lead (OBPM: /4)
VORP_REPLACEMENT = -2.0

# NBA.com PlayerIndex positions → 1–5 scale
LISTED_POSITION = {"G": 1.5, "G-F": 2.5, "F-G": 2.5, "F": 3.5, "F-C": 4.5, "C-F": 4.5, "C": 5.0}

# Peak metrics use only seasons with at least this many games (filters injury-shortened stubs)
MIN_GAMES_SEASON = 20

# Composite value label (value_z): equal-weight average of four z-scored career
# measures, shifted so a replacement-level player scores 0. Rate stats are shrunk
# toward replacement level by career minutes, so short careers can't post extreme rates.
SHRINK_MINUTES = 1500.0                      # prior strength (minutes) for WS/48 and BPM
REPLACEMENT = {"ws48": 0.04, "bpm": -2.0}    # replacement-level priors
Z_REFERENCE_MIN_MP = 500                     # z-scale reference: players with ≥ this many career minutes
REPLACEMENT_MP_PER_SEASON = 500.0            # minutes/season of the replacement-level anchor


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_logs(kind: str, season_end: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW / f"nba_{kind}_games_{season_end}.csv")
    df.columns = df.columns.str.lower()
    for c in STATS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df


def _listed_positions() -> pd.Series:
    path = DATA_RAW / "nba_player_index.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    idx = pd.read_csv(path)
    return idx.set_index("PERSON_ID")["POSITION"].map(LISTED_POSITION)


# ─────────────────────────────────────────────────────────────────────────────
# Team and league context
# ─────────────────────────────────────────────────────────────────────────────

def team_seasons(team_games: pd.DataFrame) -> pd.DataFrame:
    """One row per team: season totals, opponent totals, possessions, pace, ratings."""
    tg = team_games[["game_id", "team_id"] + STATS]
    opp = tg.rename(columns={c: f"opp_{c}" for c in STATS}).rename(columns={"team_id": "opp_team_id"})
    paired = tg.merge(opp, on="game_id")
    paired = paired[paired["team_id"] != paired["opp_team_id"]]

    t = paired.groupby("team_id")[STATS + [f"opp_{c}" for c in STATS]].sum()
    t["g"] = paired.groupby("team_id").size()

    # Basketball-Reference possession estimate: average of team and opponent
    tm = (t["fga"] + 0.4 * t["fta"]
          - 1.07 * (t["oreb"] / (t["oreb"] + t["opp_dreb"])) * (t["fga"] - t["fgm"]) + t["tov"])
    op = (t["opp_fga"] + 0.4 * t["opp_fta"]
          - 1.07 * (t["opp_oreb"] / (t["opp_oreb"] + t["dreb"])) * (t["opp_fga"] - t["opp_fgm"])
          + t["opp_tov"])
    t["poss"] = 0.5 * (tm + op)
    t["pace"] = 48 * t["poss"] / (t["min"] / 5)
    t["ortg"] = 100 * t["pts"] / t["poss"]
    t["drtg"] = 100 * t["opp_pts"] / t["poss"]
    return t.reset_index()


def league_context(teams: pd.DataFrame) -> dict:
    pts, poss = teams["pts"].sum(), teams["poss"].sum()
    return {
        "ppp": pts / poss,
        "ppg": pts / teams["g"].sum(),
        "pace": 48 * poss / (teams["min"].sum() / 5),
        "ortg": 100 * pts / poss,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Win Shares (Oliver offensive / defensive ratings)
# ─────────────────────────────────────────────────────────────────────────────

def _safe_div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return np.where(np.isfinite(out), out, 0.0)


def win_shares(s: pd.DataFrame, lg: dict) -> pd.DataFrame:
    """OWS / DWS for player-team stints. `s` has player stats plus team columns
    prefixed `tm_` (team totals, opponent totals as `tm_opp_*`, poss, pace)."""
    mp = s["min"]
    tm_mp = s["tm_min"]
    min_share = _safe_div(mp, tm_mp / 5)

    # ── Offense: points produced and possessions ────────────────────────────
    q_ast = (min_share * (1.14 * _safe_div(s["tm_ast"] - s["ast"], s["tm_fgm"]))
             + _safe_div((s["tm_ast"] / tm_mp) * mp * 5 - s["ast"],
                         (s["tm_fgm"] / tm_mp) * mp * 5 - s["fgm"]) * (1 - min_share))
    q_ast = np.clip(q_ast, 0, 1)  # guards tiny-minute stints where the formula blows up

    fg_share = _safe_div(s["pts"] - s["ftm"], 2 * s["fga"])
    fg_part = s["fgm"] * (1 - 0.5 * fg_share * q_ast)
    ast_part = 0.5 * _safe_div((s["tm_pts"] - s["tm_ftm"]) - (s["pts"] - s["ftm"]),
                               2 * (s["tm_fga"] - s["fga"])) * s["ast"]
    ft_miss_sq = (1 - _safe_div(s["ftm"], s["fta"])) ** 2
    ft_part = np.where(s["fta"] > 0, (1 - ft_miss_sq) * 0.4 * s["fta"], 0.0)

    tm_ft_miss_sq = (1 - s["tm_ftm"] / s["tm_fta"]) ** 2
    tm_scoring_poss = s["tm_fgm"] + (1 - tm_ft_miss_sq) * s["tm_fta"] * 0.4
    tm_orb_pct = s["tm_oreb"] / (s["tm_oreb"] + (s["tm_opp_reb"] - s["tm_opp_oreb"]))
    tm_play_pct = tm_scoring_poss / (s["tm_fga"] + s["tm_fta"] * 0.4 + s["tm_tov"])
    tm_orb_weight = (((1 - tm_orb_pct) * tm_play_pct)
                     / ((1 - tm_orb_pct) * tm_play_pct + tm_orb_pct * (1 - tm_play_pct)))
    orb_factor = 1 - (s["tm_oreb"] / tm_scoring_poss) * tm_orb_weight * tm_play_pct
    orb_part = s["oreb"] * tm_orb_weight * tm_play_pct

    sc_poss = (fg_part + ast_part + ft_part) * orb_factor + orb_part
    fgx_poss = (s["fga"] - s["fgm"]) * (1 - 1.07 * tm_orb_pct)
    ftx_poss = np.where(s["fta"] > 0, ft_miss_sq * 0.4 * s["fta"], 0.0)
    tot_poss = sc_poss + fgx_poss + ftx_poss + s["tov"]

    pprod_fg = 2 * (s["fgm"] + 0.5 * s["fg3m"]) * (1 - 0.5 * fg_share * q_ast)
    pprod_ast = (2 * _safe_div(s["tm_fgm"] - s["fgm"] + 0.5 * (s["tm_fg3m"] - s["fg3m"]),
                               s["tm_fgm"] - s["fgm"])
                 * ast_part)
    pprod_orb = orb_part * (s["tm_pts"] / tm_scoring_poss)
    pprod = (pprod_fg + pprod_ast + s["ftm"]) * orb_factor + pprod_orb

    marginal_pts_per_win = 0.32 * lg["ppg"] * (s["tm_pace"] / lg["pace"])
    ows = (pprod - 0.92 * lg["ppp"] * tot_poss) / marginal_pts_per_win

    # ── Defense: stops → individual defensive rating ────────────────────────
    dor_pct = s["tm_opp_oreb"] / (s["tm_opp_oreb"] + s["tm_dreb"])
    dfg_pct = s["tm_opp_fgm"] / s["tm_opp_fga"]
    fm_wt = (dfg_pct * (1 - dor_pct)) / (dfg_pct * (1 - dor_pct) + (1 - dfg_pct) * dor_pct)
    stops1 = s["stl"] + s["blk"] * fm_wt * (1 - 1.07 * dor_pct) + s["dreb"] * (1 - fm_wt)
    opp_ft_miss_sq = (1 - s["tm_opp_ftm"] / s["tm_opp_fta"]) ** 2
    stops2 = ((((s["tm_opp_fga"] - s["tm_opp_fgm"] - s["tm_blk"]) / tm_mp) * fm_wt * (1 - 1.07 * dor_pct)
               + ((s["tm_opp_tov"] - s["tm_stl"]) / tm_mp)) * mp
              + _safe_div(s["pf"], s["tm_pf"]) * 0.4 * s["tm_opp_fta"] * opp_ft_miss_sq)
    stop_pct = _safe_div((stops1 + stops2) * s["tm_opp_min"], s["tm_poss"] * mp)

    tm_drtg = 100 * s["tm_opp_pts"] / s["tm_poss"]
    d_pts_per_scposs = s["tm_opp_pts"] / (s["tm_opp_fgm"] + (1 - opp_ft_miss_sq) * s["tm_opp_fta"] * 0.4)
    drtg = tm_drtg + 0.2 * (100 * d_pts_per_scposs * (1 - stop_pct) - tm_drtg)
    marginal_def = (mp / tm_mp) * s["tm_poss"] * (1.08 * lg["ppp"] - drtg / 100)
    dws = marginal_def / marginal_pts_per_win

    return pd.DataFrame({"ows": ows, "dws": dws}, index=s.index)


# ─────────────────────────────────────────────────────────────────────────────
# BPM 2.0
# ─────────────────────────────────────────────────────────────────────────────

def _interp(pair: tuple[float, float], scale: pd.Series) -> pd.Series:
    lo, hi = pair
    return lo + (hi - lo) * (scale - 1.0) / 4.0


def _center_on_team(s: pd.DataFrame, col: str, iters: int = 100) -> pd.Series:
    """Shift each team's values so their minute-weighted mean is 3, clamping to
    [1, 5] each pass (clamping moves the mean, hence the loop)."""
    v = s[col].clip(1, 5)
    for _ in range(iters):
        mean = (v * s["min"]).groupby(s["team_id"]).transform("sum") / s["tm_player_min"]
        if (mean - 3).abs().max() < 1e-9:
            break
        v = (v + (3 - mean)).clip(1, 5)
    return v


def box_plus_minus(s: pd.DataFrame, lg: dict, listed: pd.Series) -> pd.DataFrame:
    """OBPM / DBPM / BPM for player-team stints (stints with minutes > 0)."""
    on_court = _safe_div(s["tm_min"] / 5, s["min"])  # scales a season share to an on-court share

    def share(col, team_col=None):
        return _safe_div(s[col], s[team_col or f"tm_{col}"]) * on_court

    tsa = s["fga"] + 0.44 * s["fta"]
    tm_tsa = s["tm_fga"] + 0.44 * s["tm_fta"]
    tm_pts_per_tsa = s["tm_pts"] / tm_tsa

    # Position: regression on on-court shares, blended with listed position, team-centred
    reg_pos = (POSITION_REG["const"] + POSITION_REG["trb"] * share("reb")
               + POSITION_REG["stl"] * share("stl") + POSITION_REG["pf"] * share("pf")
               + POSITION_REG["ast"] * share("ast") + POSITION_REG["blk"] * share("blk"))
    listed_pos = s["player_id"].map(listed).fillna(3.0)
    s = s.assign(pos=(reg_pos * s["min"] + listed_pos * PRIOR_MINUTES) / (s["min"] + PRIOR_MINUTES))
    pos = _center_on_team(s, "pos")

    # Offensive role: assists and points above a team-relative efficiency threshold
    thresh = s["pts"] - (tm_pts_per_tsa - THRESHOLD_MARGIN) * tsa
    tm_thresh = s["tm_pts"] - (tm_pts_per_tsa - THRESHOLD_MARGIN) * tm_tsa
    reg_role = (ROLE_REG["const"] + ROLE_REG["ast"] * share("ast")
                + ROLE_REG["thresh_pts"] * _safe_div(thresh, tm_thresh) * on_court)
    role = (reg_role * s["min"] + ROLE_PRIOR * PRIOR_MINUTES) / (s["min"] + PRIOR_MINUTES)
    role = _center_on_team(s.assign(role=role), "role")

    # Per-100-possession stats; points adjusted for team shooting context
    per100 = _safe_div(100.0, s["tm_poss"] * s["min"] / (s["tm_min"] / 5))
    rates = {c: s[c] * per100 for c in ["fg3m", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf", "fga", "fta"]}
    rates["pts_adj"] = (s["pts"] + (1.0 - tm_pts_per_tsa) * tsa) * per100

    def raw(coef, const):
        stats = sum(_interp(coef[c], role if c in ROLE_STATS else pos) * rates[c] for c in coef)
        pos_const = (3 - pos).clip(lower=0) * const["position"] / 2
        role_const = (3 - role) * const["role"] / 2
        return stats + pos_const + role_const

    raw_bpm, raw_obpm = raw(BPM_COEF, BPM_CONST), raw(OBPM_COEF, OBPM_CONST)

    # Team adjustment: minute-weighted team mean equals scale x team rating / 5
    def team_mean(v):
        return (v * s["min"]).groupby(s["team_id"]).transform("sum") / s["tm_player_min"]

    avg_lead = (s["tm_pts"] - s["tm_opp_pts"]) / s["tm_g"] / 2
    net = s["tm_ortg"] - s["tm_drtg"] + LEAD_EFFECT / 2 * avg_lead
    off = s["tm_ortg"] - lg["ortg"] + LEAD_EFFECT / 4 * avg_lead
    bpm = raw_bpm + (net / 5 - team_mean(raw_bpm))
    obpm = raw_obpm + (off / 5 - team_mean(raw_obpm))
    return pd.DataFrame({"obpm": obpm, "dbpm": bpm - obpm, "bpm": bpm,
                         "pos_est": pos, "role_est": role}, index=s.index)


# ─────────────────────────────────────────────────────────────────────────────
# Season and career tables
# ─────────────────────────────────────────────────────────────────────────────

def season_metrics(season_end: int, listed: pd.Series) -> pd.DataFrame:
    """One row per player for one season (traded players' stints combined)."""
    pg = _load_logs("player", season_end)
    teams = team_seasons(_load_logs("team", season_end))
    lg = league_context(teams)

    stints = pg.groupby(["player_id", "team_id"])[STATS].sum()
    stints["g"] = pg.groupby(["player_id", "team_id"]).size()
    stints = stints.reset_index()
    stints = stints[stints["min"] > 0]

    tm = teams.rename(columns={c: f"tm_{c}" for c in teams.columns if c != "team_id"})
    s = stints.merge(tm, on="team_id", how="inner")
    s["tm_opp_min"] = s["tm_min"]
    # Team-centering weights use the minutes of players in this table (≈ tm_min)
    s["tm_player_min"] = s.groupby("team_id")["min"].transform("sum")

    s = s.join(win_shares(s, lg)).join(box_plus_minus(s, lg, listed))
    s["ws"] = s["ows"] + s["dws"]
    s["vorp"] = (s["bpm"] - VORP_REPLACEMENT) * (s["min"] / (s["tm_min"] / 5)) * (s["tm_g"] / 82)

    # Combine stints: counting stats summed, rates weighted by minutes
    for c in ["obpm", "dbpm", "bpm"]:
        s[f"_{c}_x_min"] = s[c] * s["min"]
    sums = ["g", "min", "pts", "reb", "ast", "ows", "dws", "ws", "vorp",
            "_obpm_x_min", "_dbpm_x_min", "_bpm_x_min"]
    out = s.groupby("player_id")[sums].sum()
    for c in ["obpm", "dbpm", "bpm"]:
        out[c] = out.pop(f"_{c}_x_min") / out["min"]
    out["n_teams"] = s.groupby("player_id").size()
    out["ws_per_48"] = 48 * out["ws"] / out["min"]

    names = pg.drop_duplicates("player_id").set_index("player_id")["player_name"]
    out.insert(0, "player_name", names.reindex(out.index))
    out.insert(1, "season_end", season_end)
    return out.reset_index().rename(columns={"player_id": "nba_player_id", "min": "mp"})


def career_metrics(seasons: pd.DataFrame) -> pd.DataFrame:
    """Career and peak labels per player: career sums, VORP per season, best season and
    best rolling 3-season VORP (seasons with ≥ MIN_GAMES_SEASON games)."""
    seasons = seasons.sort_values(["nba_player_id", "season_end"])
    g = seasons.groupby("nba_player_id")

    out = pd.DataFrame({
        "player_name": g["player_name"].last(),
        "first_season": g["season_end"].min(),
        "last_season": g["season_end"].max(),
        "nba_seasons": g.size(),
        "nba_games": g["g"].sum(),
        "career_mp": g["mp"].sum(),
        "career_ws": g["ws"].sum(),
        "career_vorp": g["vorp"].sum(),
        "vorp_per_season": g["vorp"].mean(),
    })
    out["career_ws48"] = 48 * out["career_ws"] / out["career_mp"]
    out["career_bpm"] = (seasons["bpm"] * seasons["mp"]).groupby(seasons["nba_player_id"]).sum() / out["career_mp"]

    q = seasons[seasons["g"] >= MIN_GAMES_SEASON]
    qg = q.groupby("nba_player_id")
    out["peak_vorp_1yr"] = qg["vorp"].max()
    out["peak_bpm_1yr"] = qg["bpm"].max()
    out["peak_ws_1yr"] = qg["ws"].max()
    out["peak_vorp_3yr"] = qg["vorp"].apply(
        lambda v: v.rolling(3).mean().max() if len(v) >= 3 else np.nan)
    return out.reset_index()


def value_components(careers: pd.DataFrame) -> pd.DataFrame:
    """The four career measures behind value_z."""
    mp, k = careers["career_mp"], SHRINK_MINUTES
    return pd.DataFrame({
        "vorp_per_season": careers["vorp_per_season"],
        "ws48_shrunk": (48 * careers["career_ws"] + REPLACEMENT["ws48"] * k) / (mp + k),
        "bpm_shrunk": (careers["career_bpm"] * mp + REPLACEMENT["bpm"] * k) / (mp + k),
        "mp_per_season": mp / careers["nba_seasons"],
    }, index=careers.index)


def add_value_z(careers: pd.DataFrame) -> pd.DataFrame:
    """
    value_z = mean of the four components' z-scores, minus the same score for a
    replacement-level player (VORP 0, WS/48 0.04, BPM −2, 500 min/season), so
    0 = replacement level and negative = below it. The z-scale (each component's
    mean and SD) comes from every NBA player with ≥ Z_REFERENCE_MIN_MP career
    minutes, of any origin, so it describes the league rather than one sample.
    """
    comp = value_components(careers)
    ref = comp[careers["career_mp"] >= Z_REFERENCE_MIN_MP]
    mu, sd = ref.mean(), ref.std()
    anchor = pd.DataFrame([{"vorp_per_season": 0.0, "ws48_shrunk": REPLACEMENT["ws48"],
                            "bpm_shrunk": REPLACEMENT["bpm"], "mp_per_season": REPLACEMENT_MP_PER_SEASON}])
    z_anchor = ((anchor - mu) / sd).mean(axis=1).iloc[0]
    careers["value_z"] = ((comp - mu) / sd).mean(axis=1) - z_anchor
    return careers


def _attach_bio(careers: pd.DataFrame) -> pd.DataFrame:
    """College / draft info from NBA.com PlayerIndex and DraftHistory."""
    idx_path, draft_path = DATA_RAW / "nba_player_index.csv", DATA_RAW / "nba_draft_history.csv"
    if idx_path.exists():
        idx = pd.read_csv(idx_path).rename(columns={
            "PERSON_ID": "nba_player_id", "COLLEGE": "college", "COUNTRY": "country",
            "POSITION": "position", "DRAFT_YEAR": "draft_year",
            "DRAFT_ROUND": "draft_round", "DRAFT_NUMBER": "draft_pick", "FROM_YEAR": "debut_year",
        })
        # FROM_YEAR is the start year of the debut season; store the season-end year
        idx["debut_season"] = pd.to_numeric(idx["debut_year"], errors="coerce") + 1
        cols = ["nba_player_id", "college", "country", "position", "draft_year", "draft_round", "draft_pick",
                "debut_season"]
        careers = careers.merge(idx[cols], on="nba_player_id", how="left")
    if draft_path.exists():
        draft = pd.read_csv(draft_path).rename(columns={
            "PERSON_ID": "nba_player_id", "SEASON": "dh_draft_year", "OVERALL_PICK": "dh_pick",
            "ORGANIZATION": "dh_organization", "ORGANIZATION_TYPE": "dh_organization_type",
        })
        cols = ["nba_player_id", "dh_draft_year", "dh_pick", "dh_organization", "dh_organization_type"]
        careers = careers.merge(draft[cols].drop_duplicates("nba_player_id"), on="nba_player_id", how="left")
    return careers


def run(seasons: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if seasons is None:
        seasons = sorted(int(p.stem.rsplit("_", 1)[1]) for p in DATA_RAW.glob("nba_player_games_*.csv"))
    if not seasons:
        raise FileNotFoundError("No data/raw/nba_player_games_*.csv — run scrapers/nba_stats.py first")

    listed = _listed_positions()
    frames = []
    for season_end in seasons:
        df = season_metrics(season_end, listed)
        frames.append(df)
        print(f"  {season_end}: {len(df):,} players")
    player_seasons = pd.concat(frames, ignore_index=True)
    careers = _attach_bio(add_value_z(career_metrics(player_seasons)))

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    player_seasons.round(4).to_csv(DATA_PROCESSED / "nba_player_seasons.csv", index=False)
    careers.round(4).to_csv(DATA_PROCESSED / "nba_careers.csv", index=False)
    print(f"Saved {len(player_seasons):,} player-seasons and {len(careers):,} careers → {DATA_PROCESSED}")
    return player_seasons, careers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute WS / BPM / VORP from NBA.com game logs")
    parser.add_argument("--seasons", nargs="+", type=int, help="Season-end years (default: all on disk)")
    args = parser.parse_args()
    run(args.seasons)
