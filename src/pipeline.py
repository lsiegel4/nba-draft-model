"""
Data pipeline: merges NBA.com draft picks and career outcomes, Barttorvik college
stats, and NBA combine measurables into a single model-ready dataset.

Output: data/processed/full_dataset.csv
  - One row per player per draft year (both drafted and undrafted)
  - All college production features from final college season
  - Year-over-year trend features (delta from prior season)
  - Combine measurables where available (NaN otherwise)
  - NBA career outcome labels from NBA.com box scores (src/nba_metrics.py), for
    drafted players and for undrafted players who reached the NBA; NaN otherwise

Usage:
    python src/pipeline.py
    python src/pipeline.py --years 2015 2016 2017
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    DATA_FEATURES,
    DATA_PROCESSED,
    DATA_RAW,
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
FUZZY_THRESHOLD = 82   # name-match threshold (0–100), name+college fallback
PICK_NAME_THRESHOLD = 70  # looser name check when Torvik's own pick number agrees

# College abbreviations → Torvik team name (both after normalize_college)
COLLEGE_ALIASES = {
    "unc": "north carolina",
    "uconn": "connecticut",
    "ole miss": "mississippi",
    "pitt": "pittsburgh",
    "umass": "massachusetts",
    "central florida": "ucf",
    "texas el paso": "utep",
    "iupui": "iu indy",
}
# NBA.com college spellings → Torvik (both after normalize_college)
NBA_COLLEGE_ALIASES = {
    "louisiana st": "lsu", "southern california": "usc", "north carolina st": "nc st",
    "brigham young": "byu", "southern methodist": "smu", "texas christian": "tcu",
    "st marys": "saint marys", "st marys college": "saint marys", "st marys ca": "saint marys",
    "st josephs pa": "saint josephs", "st louis": "saint louis",
    "st johns ny": "st johns", "st johns n y": "st johns",
    "california santa barbara": "uc santa barbara", "cal santa barbara": "uc santa barbara",
    "california san diego": "uc san diego", "cal davis": "uc davis",
    "california st fullerton": "cal st fullerton",
    "se missouri": "southeast missouri st", "south carolina upstate": "usc upstate",
    "loyola il": "loyola chicago", "tennessee chattanooga": "chattanooga",
    "texas san antonio": "utsa", "indiana purdue fort wayne": "purdue fort wayne",
    "cal poly obispo": "cal poly", "arkansas little rock": "little rock",
    "alabama birmingham": "uab", "virginia military institute": "vmi",
    "va commonwealth": "vcu", "virginia commonwealth": "vcu",
    "louisiana lafayette": "louisiana", "wisc green bay": "green bay", "miami": "miami fl",
    "california los angeles": "ucla", "nevada las vegas": "unlv", "nevada reno": "nevada",
    "loyola maryland": "loyola md", "texas arlington": "ut arlington",
    "wisconsin green bay": "green bay", "wisconsin milwaukee": "milwaukee",
}
# NBA.com draft-history organization errors, by PERSON_ID → college as Torvik has it
NBA_DRAFT_COLLEGE_FIXES = {
    1627770: "Oakland",      # Kay Felder (2016 #54): ORGANIZATION_TYPE listed as "High School"
    1642284: "Connecticut",  # Alex Karaban (2026 #29): ORGANIZATION listed as "Houston"
}
# Tokens ignored when comparing college token sets ("Cal State Long Beach", "UW-Milwaukee")
COLLEGE_NOISE_TOKENS = {"cal", "uw", "at", "of", "the"}

# Nickname → full name mappings for combine matching.
# Keys are Barttorvik names (normalized lowercase), values are NBA.com combine names.
COMBINE_ALIASES = {
    "aj dybantsa": "anicet dybantsa",
    "mikel brown jr": "christopher brown jr",
    "chris cenac jr": "christopher cenac jr",
    "nick boyd": "nicholas boyd",
    "nate ament": "nathaniel ament",
}

# NBA career outcome labels, from data/processed/nba_careers.csv (src/nba_metrics.py)
NBA_LABEL_COLS = [
    "career_vorp", "vorp_per_season", "peak_vorp_1yr", "peak_vorp_3yr",
    "career_ws", "career_ws48", "career_bpm", "nba_seasons", "nba_games", "career_mp", "value_z",
]
# Undrafted players are linked if their first NBA season starts within this many
# seasons of their final college season (G League / overseas detours: Javonte Green 5,
# Kaiser Gates 6)
UNDRAFTED_DEBUT_WINDOW = 6

# Trend features: stats for which we compute YoY deltas
TREND_STATS = [
    "bpm", "ts_pct", "usg_pct", "three_pct", "pts_per_game",
    "reb_per_game", "ast_per_game", "ortg", "adj_drtg",
]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _fold_name(name):
    """Fold accents to ASCII ("Jokić" → "Jokic"), repairing UTF-8-read-as-Latin-1 mojibake first."""
    if not isinstance(name, str):
        return name
    try:
        name = name.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    name = unicodedata.normalize("NFKD", name)
    return "".join(c for c in name if not unicodedata.combining(c)).strip()


def load_nba_draft() -> pd.DataFrame:
    """NBA.com draft history (scrapers/nba_stats.py), one row per pick. `college` is
    NaN for picks that didn't come from a college (international clubs, high school)."""
    path = DATA_RAW / "nba_draft_history.csv"
    if not path.exists():
        raise FileNotFoundError(f"NBA.com draft history not found: {path} (run scrapers/nba_stats.py)")
    df = pd.read_csv(path).rename(columns={
        "PERSON_ID": "nba_player_id", "PLAYER_NAME": "player_name", "SEASON": "draft_year",
        "OVERALL_PICK": "pick_number", "ROUND_NUMBER": "round", "ORGANIZATION": "college",
    })
    df["player_name"] = df["player_name"].map(_fold_name)
    fix = df["nba_player_id"].isin(NBA_DRAFT_COLLEGE_FIXES.keys())
    df.loc[fix, "college"] = df.loc[fix, "nba_player_id"].map(NBA_DRAFT_COLLEGE_FIXES)
    df.loc[fix, "ORGANIZATION_TYPE"] = "College/University"
    df.loc[df["ORGANIZATION_TYPE"] != "College/University", "college"] = np.nan
    return df[["draft_year", "pick_number", "round", "player_name", "college", "nba_player_id"]]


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


def load_nba_careers() -> pd.DataFrame:
    """NBA.com careers and labels for every player with an NBA game (src/nba_metrics.py)."""
    path = DATA_PROCESSED / "nba_careers.csv"
    if not path.exists():
        raise FileNotFoundError(f"NBA careers not found: {path} (run src/nba_metrics.py)")
    df = pd.read_csv(path)
    df["player_name"] = df["player_name"].map(_fold_name)
    return df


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


def _name_tokens(normed: str) -> set[str]:
    """Name tokens of ≥3 letters, minus generational suffixes."""
    return {t for t in normed.split() if len(t) >= 3 and t not in {"jr", "sr", "ii", "iii", "iv"}}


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

def normalize_college(name: str) -> str:
    """Normalize an NBA.com college / Torvik team string for comparison."""
    if not isinstance(name, str):
        return ""
    s = name.lower()
    s = re.sub(r"^university of |^college of | university$", "", s.strip())
    s = re.sub(r"[.'`()]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"\btechnological\b", "tech", s)
    s = re.sub(r"\s+", " ", s).strip()
    return COLLEGE_ALIASES.get(s, s)


def college_match(nba_college: str, torvik_team: str) -> bool:
    """
    True if an NBA.com college string and a Torvik team name are the same school.
    Exact match after normalization/aliases, a near-identical string (typos), or
    identical token sets once noise tokens are dropped ("Cal State Long Beach" vs
    "Long Beach St.", "UW-Milwaukee" vs "Milwaukee"). Deliberately strict so that
    "Michigan" ≠ "Michigan St." and "Texas" ≠ "Texas Tech".
    """
    a, b = normalize_college(nba_college), normalize_college(torvik_team)
    if not a or not b:
        return False
    if a == b or fuzz.token_sort_ratio(a, b) >= 92:
        return True
    return (set(a.split()) - COLLEGE_NOISE_TOKENS) == (set(b.split()) - COLLEGE_NOISE_TOKENS)


def attach_draft_outcomes(
    prospects: pd.DataFrame,
    nba_draft: pd.DataFrame,
    draft_year: int,
    torvik_teams: dict,
    review: list | None = None,
) -> pd.DataFrame:
    """
    Match NBA.com college draft picks to Torvik prospects (season == draft_year).

    Logic (each Torvik row can be matched at most once):
      1. Torvik pick: Torvik's own torvik_draft_pick (keyed to the player) equals
         the NBA.com pick number AND (name similarity ≥ PICK_NAME_THRESHOLD or the
         names share a first/last-name token — nicknames like "Bam"/"Edrice").
      2. Fallback for picks still unmatched: name similarity ≥ FUZZY_THRESHOLD
         AND the NBA.com college matches a team the player had on Torvik (any
         season, so transfers count).
      3. Torvik players with no match are labelled undrafted (pick_number=NaN).
    International / no-college picks are skipped. Picks that fail both steps stay
    unmatched (e.g. gap-year players whose last college season was draft_year-1).

    If `review` is a list, one dict per fallback match and per unmatched college
    pick is appended to it for human review.

    Returns the prospects DataFrame with added columns pick_number, round,
    nba_player_id. Career labels are attached later by nba_player_id.
    """
    outcome_cols = ["pick_number", "round", "nba_player_id"]
    for col in outcome_cols:
        prospects[col] = np.nan

    year_draft = nba_draft[nba_draft["draft_year"] == draft_year].copy()
    # Only try to match players who have a college listed (skip international/G-League)
    year_draft_college = year_draft[year_draft["college"].notna() & (year_draft["college"] != "")].copy()

    if year_draft_college.empty:
        return prospects

    p_names = prospects["player_name"].map(normalize_name)
    p_picks = pd.to_numeric(prospects.get("torvik_draft_pick"), errors="coerce")
    matched_prospect_indices = set()
    match_for = {}  # draft row index → (prospect index, method, name score)

    def _assign(didx, drow, pidx, method, score):
        matched_prospect_indices.add(pidx)
        match_for[didx] = (pidx, method, score)
        for col in outcome_cols:
            if col in drow.index and not pd.isna(drow[col]):
                prospects.at[pidx, col] = drow[col]

    # ── Step 1: Torvik's own pick number + loose name check ──────────────────
    for didx, drow in year_draft_college.iterrows():
        normed = normalize_name(drow["player_name"])
        cands = [i for i in prospects.index[p_picks == drow["pick_number"]]
                 if i not in matched_prospect_indices]
        scored = [(fuzz.token_sort_ratio(normed, p_names[i]), i) for i in cands]
        # Pick already agrees, so a shared first/last name token is also enough
        # (nicknames: "Bam" vs "Edrice" Adebayo, "Bub" vs "Carlton" Carrington)
        scored = [s for s in scored
                  if s[0] >= PICK_NAME_THRESHOLD or _name_tokens(normed) & _name_tokens(p_names[s[1]])]
        if scored:
            score, pidx = max(scored)
            _assign(didx, drow, pidx, "torvik_pick", score)

    # ── Step 2: name + college fallback ──────────────────────────────────────
    for didx, drow in year_draft_college.iterrows():
        if didx in match_for:
            continue
        normed = normalize_name(drow["player_name"])
        scored = [
            (fuzz.token_sort_ratio(normed, p_names[i]), i)
            for i in prospects.index if i not in matched_prospect_indices
        ]
        college = _nba_college(drow["college"])
        scored = [
            s for s in scored
            if s[0] >= FUZZY_THRESHOLD and any(
                college_match(college, t)
                for t in torvik_teams.get(prospects.at[s[1], "torvik_id"], {prospects.at[s[1], "team"]}))
        ]
        if scored:
            score, pidx = max(scored)
            _assign(didx, drow, pidx, "fallback", score)

    if review is not None:
        for didx, drow in year_draft_college.iterrows():
            pidx, method, score = match_for.get(didx, (None, "unmatched", np.nan))
            if method == "torvik_pick":
                continue
            review.append({
                "draft_year": draft_year,
                "pick_number": drow["pick_number"],
                "nba_player": drow["player_name"],
                "nba_college": drow["college"],
                "status": method,
                "torvik_player": prospects.at[pidx, "player_name"] if pidx is not None else None,
                "torvik_team": prospects.at[pidx, "team"] if pidx is not None else None,
                "name_score": round(score, 1) if pidx is not None else np.nan,
            })

    return prospects


def _nba_college(name) -> str:
    """NBA.com college string → the Torvik spelling (normalized)."""
    n = normalize_college(name)
    return NBA_COLLEGE_ALIASES.get(n, n)


def _join_initials(normed: str) -> str:
    """'m j walker' → 'mj walker', so Torvik's "M.J. Walker" scores higher against
    NBA.com's "MJ Walker" than "CJ Walker" does."""
    return re.sub(r"\b([a-z]) (?=[a-z]\b)", r"\1", normed)


def _nba_name_ok(nba_normed: str, torvik_normed: str, score: float) -> bool:
    """Name rule for NBA.com ↔ Torvik links that already agree on college.
    A fuzzy score ≥ FUZZY_THRESHOLD, or a looser score when first initials agree
    and a last name is shared ("Ish"/"Ishmael Smith", "Nigel Hayes-Davis"/"Nigel Hayes")."""
    if score >= FUZZY_THRESHOLD:
        return True
    a, b = _name_tokens(nba_normed), _name_tokens(torvik_normed)
    a_last, b_last = nba_normed.split()[-1:], torvik_normed.split()[-1:]
    return (score >= PICK_NAME_THRESHOLD and nba_normed[:1] == torvik_normed[:1]
            and bool(a & b & set(a_last + b_last)))


def _best_name_college(df, names, crow, colleges, rows_ok, torvik_teams):
    """Best (score, index) among rows_ok whose name passes _nba_name_ok and whose
    player's Torvik teams (any season, so transfers count) include an NBA.com college.
    `names` is df's player_name through normalize_name + _join_initials."""
    nba_normed = _join_initials(normalize_name(crow["player_name"]))
    hits = process.extract(nba_normed, names[rows_ok].to_dict(), scorer=fuzz.token_sort_ratio,
                           score_cutoff=PICK_NAME_THRESHOLD, limit=None)
    colleges = [_nba_college(c) for c in colleges if isinstance(c, str)]
    best = None
    for torvik_normed, score, i in hits:
        if not _nba_name_ok(nba_normed, torvik_normed, score):
            continue
        teams = torvik_teams.get(df.at[i, "torvik_id"], {df.at[i, "team"]})
        if any(college_match(c, t) for c in colleges for t in teams):
            key = (score, df.at[i, "season_year"])
            if best is None or key > best[0]:
                best = (key, i)
    return (best[0][0], best[1]) if best else None


def link_nba_undrafted(
    combined: pd.DataFrame,
    nba_careers: pd.DataFrame,
    torvik_teams: dict,
    review: list | None = None,
) -> pd.DataFrame:
    """
    Set nba_player_id for undrafted players who reached the NBA (no NBA.com draft
    record), on their final college season: name + college (any Torvik team the
    player had), with the NBA debut 1 … UNDRAFTED_DEBUT_WINDOW seasons after that
    college season. Runs over all draft years at once so the best-scoring row wins
    (MJ vs CJ Walker, same school, different years).
    """
    used = set(combined["nba_player_id"].dropna())
    undrafted = nba_careers[nba_careers["dh_pick"].isna() & nba_careers["draft_pick"].isna()
                            & ~nba_careers["nba_player_id"].isin(used)]
    final = combined["is_final_season"] != 0  # 1, or NaN when next season's data is missing
    names = combined["player_name"].map(normalize_name).map(_join_initials)
    for _, crow in undrafted.iterrows():
        # True debut (PlayerIndex), not first season in our logs: they start in 2008-09
        debut = crow["debut_season"] if pd.notna(crow.get("debut_season")) else crow["first_season"]
        window = combined["draft_year_col"].between(debut - UNDRAFTED_DEBUT_WINDOW, debut - 1)
        rows_ok = final & window & combined["nba_player_id"].isna()
        hit = _best_name_college(combined, names, crow, [crow["college"]], rows_ok, torvik_teams)
        if hit:
            score, pidx = hit
            combined.at[pidx, "nba_player_id"] = crow["nba_player_id"]
            if review is not None:
                review.append({
                    "draft_year": combined.at[pidx, "season_year"],
                    "nba_player": crow["player_name"], "nba_college": crow["college"],
                    "nba_debut": debut, "torvik_player": combined.at[pidx, "player_name"],
                    "torvik_team": combined.at[pidx, "team"], "name_score": round(score, 1),
                })
    return combined


def attach_nba_labels(combined: pd.DataFrame, nba_careers: pd.DataFrame) -> pd.DataFrame:
    """NBA career labels by nba_player_id. NaN for players who never played an NBA
    game (undrafted, or drafted and never appeared)."""
    labels = nba_careers[["nba_player_id"] + NBA_LABEL_COLS]
    out = combined.merge(labels, on="nba_player_id", how="left")
    assert len(out) == len(combined)
    return out


# ---------------------------------------------------------------------------
# Final-season flag
# ---------------------------------------------------------------------------

# Longest break between two IDs that can still be the same college player
MAX_YEARS_AWAY = 4


def last_seasons(torvik_all: pd.DataFrame) -> pd.Series:
    """
    torvik_id → last season the player appears in (any team, any minutes).

    Some returners get a different torvik_id. Another ID counts as the same
    player if the name and height match, the two IDs never share a season, and
    the class moved up by 1 … the number of seasons away (MAX_YEARS_AWAY at most).
    """
    cols = ["torvik_id", "season_year", "height_str"]
    rows = torvik_all[cols].assign(name=torvik_all["player_name"].map(normalize_name),
                                   cls=torvik_all["class_year"].map(encode_class_year))
    rows = rows[(rows["cls"] > 0) & rows["height_str"].notna()]
    last = torvik_all.groupby("torvik_id")["season_year"].max()

    ends = rows[rows["season_year"] == rows["torvik_id"].map(last)]
    pairs = ends.merge(rows, on=["name", "height_str"], suffixes=("", "_later"))
    pairs["gap"] = pairs["season_year_later"] - pairs["season_year"]
    # Judge each other ID by its first season after this one ended
    pairs = pairs[pairs["gap"] > 0].sort_values("gap").drop_duplicates(["torvik_id", "torvik_id_later"])
    pairs = pairs[(pairs["gap"] <= MAX_YEARS_AWAY)
                  & (pairs["cls_later"] - pairs["cls"]).between(1, pairs["gap"])]

    seasons = torvik_all.groupby("torvik_id")["season_year"].agg(set)
    for old, new in pairs[["torvik_id", "torvik_id_later"]].itertuples(index=False):
        if not seasons[old] & seasons[new]:
            last[old] = max(last[old], last[new])
    return last


def add_final_season_flag(
    prospects: pd.DataFrame,
    torvik_all: pd.DataFrame,
    season_year: int,
    last_season: pd.Series,
) -> pd.DataFrame:
    """
    is_final_season = 1 if the player never appears again after season_year
    (last_seasons), 0 if he does (including after a year off), NaN if
    season_year + 1 data doesn't exist yet.

    For the newest class only one, possibly unfinished, later season exists, so
    a returner who hasn't played yet (injury, redshirt) still counts as final.
    """
    if not (torvik_all["season_year"] == season_year + 1).any():
        prospects["is_final_season"] = np.nan
    else:
        prospects["is_final_season"] = (prospects["torvik_id"].map(last_season) <= season_year).astype(int)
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
    nba_draft = load_nba_draft()
    nba_careers = load_nba_careers()
    torvik_all = load_barttorvik()
    combine_all = load_combine()
    team_ratings = load_team_ratings()

    all_years = []
    match_review = []
    nba_review = []
    # Every team each Torvik player appeared for, so NBA.com colleges match transfers
    torvik_teams = torvik_all.groupby("torvik_id")["team"].agg(lambda t: set(t.dropna())).to_dict()
    last_season = last_seasons(torvik_all)
    for year in sorted(years):
        print(f"\n── {year} ──")
        prospects = build_prospect_pool(torvik_all, year)
        print(f"  Torvik prospects (≥{MIN_GAMES}G, ≥{MIN_USAGE}% USG, ≥{MIN_MINS} MPG): {len(prospects)}")
        if prospects.empty:
            print(f"  No Torvik data for {year} — skipping.")
            continue

        prospects = add_final_season_flag(prospects, torvik_all, year, last_season)
        if prospects["is_final_season"].notna().any():
            print(f"  Final college season (no later Torvik row): "
                  f"{int(prospects['is_final_season'].sum())}")
        else:
            print(f"  Final-season flag unknown (no Torvik data for {year + 1})")

        prospects = attach_draft_outcomes(prospects, nba_draft, year, torvik_teams, review=match_review)
        n_drafted = int(prospects["pick_number"].notna().sum())
        n_review = [r for r in match_review if r["draft_year"] == year]
        print(f"  Matched college draft picks: {n_drafted} "
              f"({sum(r['status'] == 'fallback' for r in n_review)} via name+college fallback, "
              f"{sum(r['status'] == 'unmatched' for r in n_review)} college picks unmatched)")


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

        # Rim attempts per game (volume context for rim_pct)
        if "rim_attempts" in prospects.columns and "games" in prospects.columns:
            rim_att = pd.to_numeric(prospects["rim_attempts"], errors="coerce")
            games = pd.to_numeric(prospects["games"], errors="coerce").replace(0, np.nan)
            prospects["rim_attempts_per_game"] = (rim_att / games).round(2)

        all_years.append(prospects)

    combined = pd.concat(all_years, ignore_index=True)

    # NBA outcome labels: drafted players via their draft record, undrafted players
    # who reached the NBA via name + college (see link_nba_undrafted)
    combined["nba_player_id"] = pd.to_numeric(combined["nba_player_id"], errors="coerce")
    combined = link_nba_undrafted(combined, nba_careers, torvik_teams, review=nba_review)
    combined = attach_nba_labels(combined, nba_careers)
    played = combined["nba_games"].notna()
    print(f"\nNBA careers linked: {int((played & (combined['drafted'] == 1)).sum())} drafted, "
          f"{int((played & (combined['drafted'] == 0)).sum())} undrafted")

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

    print("\nComputing teammate BPM …")
    combined = compute_teammate_bpm(combined, torvik_all)

    print("\nComputing year-over-year trends …")
    combined = compute_trends(combined, torvik_all)

    out_path = DATA_PROCESSED / "full_dataset.csv"
    combined.to_csv(out_path, index=False)
    print(f"\nFull dataset: {len(combined):,} rows × {len(combined.columns)} cols → {out_path}")

    # Draft-match review: fallback matches + unmatched college picks
    review_df = pd.DataFrame(match_review)
    review_path = DATA_PROCESSED / "draft_match_review.csv"
    review_df.to_csv(review_path, index=False)
    if not review_df.empty:
        print(f"\nDraft-match review ({len(review_df)} rows) → {review_path}")
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(review_df.to_string(index=False))
    nba_review_path = DATA_PROCESSED / "nba_undrafted_review.csv"
    pd.DataFrame(nba_review).to_csv(nba_review_path, index=False)
    print(f"Undrafted NBA links ({len(nba_review)} rows) → {nba_review_path}")
    drafted_returning = combined[(combined["drafted"] == 1) & (combined["is_final_season"] == 0)]
    if not drafted_returning.empty:
        print(f"\nWARNING: {len(drafted_returning)} drafted rows have a later Torvik row:")
        print(drafted_returning[["player_name", "team", "draft_year_col", "pick_number"]].to_string(index=False))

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
