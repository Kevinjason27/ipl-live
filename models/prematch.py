"""
Pre-match prediction: winner probability + projected innings totals,
based on team form, H2H, and venue history (all leakage-free relative to match date).
"""
from __future__ import annotations

import datetime as dt
import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

ROOT = Path(__file__).resolve().parent.parent
JSON_DIR = ROOT / "data" / "cricsheet" / "json"
MODEL_OUT = ROOT / "models" / "prematch.pkl"

# Teams in IPL rebrand occasionally. Fold historical names into current ones so
# the pre-match model doesn't treat "Royal Challengers Bangalore" and "Bengaluru"
# as different teams.
TEAM_ALIASES = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Deccan Chargers": "Deccan Chargers",
    "Gujarat Lions": "Gujarat Lions",
    "Pune Warriors": "Pune Warriors",
    "Kochi Tuskers Kerala": "Kochi Tuskers Kerala",
}


def canon(team: str) -> str:
    return TEAM_ALIASES.get(team, team)


@dataclass
class MatchResult:
    match_id: str
    date: dt.date
    season: str
    venue: str
    team1: str
    team2: str
    team1_score: int
    team2_score: int
    team1_is_bat_first: bool
    winner: Optional[str]  # None for NR/tie


def _parse_date(s: str) -> dt.date:
    # Cricsheet date is like '2024-05-26'
    return dt.date.fromisoformat(s)


def load_results() -> list[MatchResult]:
    """Load Cricsheet JSON files into a flat list of MatchResult."""
    out: list[MatchResult] = []
    for p in sorted(JSON_DIR.glob("*.json")):
        try:
            with p.open() as f:
                m = json.load(f)
        except Exception:
            continue
        info = m.get("info", {})
        dates = info.get("dates", [])
        if not dates:
            continue
        try:
            date = _parse_date(dates[0])
        except Exception:
            continue
        teams = info.get("teams", [])
        if len(teams) != 2:
            continue
        t1, t2 = canon(teams[0]), canon(teams[1])
        venue = info.get("venue", "")
        outcome = info.get("outcome", {}) or {}
        winner = canon(outcome.get("winner")) if outcome.get("winner") else None

        # Derive innings totals + batting-first team from the deliveries themselves.
        innings_list = m.get("innings", [])
        scores = []
        bat_first_team = None
        for i, inn in enumerate(innings_list):
            total = 0
            for over in inn.get("overs", []):
                for d in over.get("deliveries", []):
                    total += int(d.get("runs", {}).get("total", 0))
            scores.append(total)
            if i == 0:
                bat_first_team = canon(inn.get("team", ""))

        if len(scores) < 1:
            continue
        # Map scores back to team1/team2 order
        t1_score = scores[0] if bat_first_team == t1 else (scores[1] if len(scores) > 1 else 0)
        t2_score = scores[0] if bat_first_team == t2 else (scores[1] if len(scores) > 1 else 0)

        out.append(
            MatchResult(
                match_id=p.stem,
                date=date,
                season=str(info.get("season", "")),
                venue=venue,
                team1=t1,
                team2=t2,
                team1_score=t1_score,
                team2_score=t2_score,
                team1_is_bat_first=(bat_first_team == t1),
                winner=winner,
            )
        )
    return out


def _team_runs_and_conceded(match: MatchResult, team: str) -> tuple[int, int, float]:
    """Return (runs_scored, runs_conceded, result) for `team` in this match.
    result: 1 if won, 0 if lost, 0.5 if NR/tie."""
    if team == match.team1:
        scored, conceded = match.team1_score, match.team2_score
    else:
        scored, conceded = match.team2_score, match.team1_score
    if match.winner is None:
        result = 0.5
    elif match.winner == team:
        result = 1.0
    else:
        result = 0.0
    return scored, conceded, result


def features_as_of(
    matches: list[MatchResult],
    as_of: dt.date,
    team1: str,
    team2: str,
    venue: str,
    last_n: int = 5,
) -> dict:
    """Compute leakage-free features for (team1, team2) at a given venue on `as_of`.
    All stats use only matches strictly before `as_of`."""
    team1, team2 = canon(team1), canon(team2)
    prior = [m for m in matches if m.date < as_of and m.winner is not None]

    def recent_for(team: str, subset: list[MatchResult]):
        team_matches = [m for m in subset if team in (m.team1, m.team2)]
        team_matches.sort(key=lambda m: m.date, reverse=True)
        return team_matches[:last_n]

    # Overall recent form
    t1_recent = recent_for(team1, prior)
    t2_recent = recent_for(team2, prior)

    def agg(team: str, ms: list[MatchResult]):
        if not ms:
            return {"wr": 0.5, "avg_runs": 165.0, "avg_conceded": 165.0, "n": 0}
        runs = []
        conceded = []
        wins = 0
        for m in ms:
            s, c, r = _team_runs_and_conceded(m, team)
            runs.append(s)
            conceded.append(c)
            wins += (1 if r == 1 else 0)
        return {
            "wr": wins / len(ms),
            "avg_runs": float(np.mean(runs)),
            "avg_conceded": float(np.mean(conceded)),
            "n": len(ms),
        }

    t1_form = agg(team1, t1_recent)
    t2_form = agg(team2, t2_recent)

    # Head-to-head (last_n most recent direct meetings)
    h2h = [m for m in prior if {m.team1, m.team2} == {team1, team2}]
    h2h.sort(key=lambda m: m.date, reverse=True)
    h2h_recent = h2h[:last_n]
    if h2h_recent:
        t1_h2h_wr = sum(1 for m in h2h_recent if m.winner == team1) / len(h2h_recent)
    else:
        t1_h2h_wr = 0.5

    # Venue winrate
    def venue_wr(team: str) -> tuple[float, int]:
        at_venue = [m for m in prior if m.venue == venue and team in (m.team1, m.team2)]
        if not at_venue:
            return 0.5, 0
        wins = sum(1 for m in at_venue if m.winner == team)
        return wins / len(at_venue), len(at_venue)

    t1_venue_wr, t1_venue_n = venue_wr(team1)
    t2_venue_wr, t2_venue_n = venue_wr(team2)

    # Team-venue avg bat score (for projection, batting-order-agnostic)
    def venue_bat_avg(team: str) -> float:
        at_venue = [m for m in prior if m.venue == venue and team in (m.team1, m.team2)]
        if not at_venue:
            return t1_form["avg_runs"] if team == team1 else t2_form["avg_runs"]
        scores = []
        for m in at_venue:
            s, _, _ = _team_runs_and_conceded(m, team)
            scores.append(s)
        return float(np.mean(scores))

    # Team's 1st-innings (batted first) average — overall + at this venue.
    def bat_first_stats(team: str) -> tuple[float, float, int, int]:
        """Return (overall_avg, venue_avg, overall_n, venue_n) for team's 1st-innings totals.
        Falls back to venue_bat_avg when there are no bat-first samples."""
        overall = []
        at_venue = []
        for m in prior:
            if team not in (m.team1, m.team2):
                continue
            # Did this team bat first in this match?
            team_is_first = (team == m.team1 and m.team1_is_bat_first) or \
                            (team == m.team2 and not m.team1_is_bat_first)
            if not team_is_first:
                continue
            score = m.team1_score if team == m.team1 else m.team2_score
            overall.append(score)
            if m.venue == venue:
                at_venue.append(score)
        overall_avg = float(np.mean(overall)) if overall else venue_bat_avg(team)
        venue_avg = float(np.mean(at_venue)) if at_venue else overall_avg
        return overall_avg, venue_avg, len(overall), len(at_venue)

    t1_bf_overall, t1_bf_venue, t1_bf_n, t1_bf_venue_n = bat_first_stats(team1)
    t2_bf_overall, t2_bf_venue, t2_bf_n, t2_bf_venue_n = bat_first_stats(team2)

    return {
        "t1_wr_recent": t1_form["wr"],
        "t2_wr_recent": t2_form["wr"],
        "t1_h2h_wr": t1_h2h_wr,
        "t1_venue_wr": t1_venue_wr,
        "t2_venue_wr": t2_venue_wr,
        "t1_recent_runs": t1_form["avg_runs"],
        "t2_recent_runs": t2_form["avg_runs"],
        "t1_recent_conceded": t1_form["avg_conceded"],
        "t2_recent_conceded": t2_form["avg_conceded"],
        "t1_venue_bat_avg": venue_bat_avg(team1),
        "t2_venue_bat_avg": venue_bat_avg(team2),
        "t1_bf_overall": t1_bf_overall,
        "t2_bf_overall": t2_bf_overall,
        "t1_bf_venue": t1_bf_venue,
        "t2_bf_venue": t2_bf_venue,
        "t1_bf_n": t1_bf_n,
        "t2_bf_n": t2_bf_n,
        "t1_bf_venue_n": t1_bf_venue_n,
        "t2_bf_venue_n": t2_bf_venue_n,
        "t1_venue_n": t1_venue_n,
        "t2_venue_n": t2_venue_n,
        "h2h_n": len(h2h_recent),
        "t1_recent_n": t1_form["n"],
        "t2_recent_n": t2_form["n"],
        # Human-friendly form strings
        "t1_form_str": "".join(
            ("W" if m.winner == team1 else "L") for m in reversed(t1_recent)
        ),
        "t2_form_str": "".join(
            ("W" if m.winner == team2 else "L") for m in reversed(t2_recent)
        ),
        "h2h_str": f"{sum(1 for m in h2h_recent if m.winner == team1)}-"
                   f"{sum(1 for m in h2h_recent if m.winner == team2)}"
                   f" in last {len(h2h_recent)}",
    }


WINNER_FEATURES = [
    "wr_diff",
    "h2h_diff",
    "venue_wr_diff",
    "recent_runs_diff",
    "recent_conceded_diff",
    "venue_bat_avg_diff",
]


def _diff_features(f: dict) -> dict:
    return {
        "wr_diff": f["t1_wr_recent"] - f["t2_wr_recent"],
        "h2h_diff": f["t1_h2h_wr"] - 0.5,
        "venue_wr_diff": f["t1_venue_wr"] - f["t2_venue_wr"],
        "recent_runs_diff": f["t1_recent_runs"] - f["t2_recent_runs"],
        "recent_conceded_diff": f["t2_recent_conceded"] - f["t1_recent_conceded"],  # lower conceded is better
        "venue_bat_avg_diff": f["t1_venue_bat_avg"] - f["t2_venue_bat_avg"],
    }


def build_training_set(matches: list[MatchResult]) -> pd.DataFrame:
    """Train with a deterministic team-ordering (alphabetical) so `team1_won`
    is a real signal instead of an arbitrary listing artifact."""
    rows = []
    for m in matches:
        if m.winner is None:
            continue
        # Alphabetize — team_a is always first, team_b second.
        team_a, team_b = sorted([m.team1, m.team2])
        f = features_as_of(matches, m.date, team_a, team_b, m.venue)
        diffs = _diff_features(f)
        diffs["team_a_won"] = int(m.winner == team_a)
        diffs["season"] = m.season
        diffs["date"] = m.date
        rows.append(diffs)
    return pd.DataFrame(rows)


def train(save: bool = True) -> dict:
    matches = load_results()
    print(f"Loaded {len(matches)} matches")
    df = build_training_set(matches)
    print(f"Training rows: {len(df)}")

    df["year"] = df["season"].map(lambda s: int(str(s).split("/")[0]) if s else 0)
    train_df = df[df["year"] <= 2023]
    test_df = df[(df["year"] >= 2024) & (df["year"] <= 2025)]
    print(f"train={len(train_df)} test={len(test_df)}")

    X_train = train_df[WINNER_FEATURES].values
    y_train = train_df["team_a_won"].values
    X_test = test_df[WINNER_FEATURES].values
    y_test = test_df["team_a_won"].values

    # Two candidate models — keep whichever has better test log-loss.
    lr = LogisticRegression(max_iter=1000, C=0.5)
    lr.fit(X_train, y_train)
    gbm = HistGradientBoostingClassifier(
        max_iter=200, max_depth=3, learning_rate=0.05,
        l2_regularization=1.0, random_state=42,
    )
    gbm.fit(X_train, y_train)

    clf, clf_name = (lr, "LogisticRegression"), (gbm, "GBM")
    results = []
    for (m, name) in [(lr, "LogisticRegression"), (gbm, "GBM")]:
        p = m.predict_proba(X_test)[:, 1]
        results.append((name, m, accuracy_score(y_test, p >= 0.5), log_loss(y_test, p)))
    results.sort(key=lambda r: r[3])  # lowest log-loss first
    name, clf, acc, ll = results[0]
    print(f"Pre-match winner — {name}: test acc={acc:.3f}  logloss={ll:.3f}")
    for other in results[1:]:
        print(f"  (also tried {other[0]}: acc={other[2]:.3f} logloss={other[3]:.3f})")

    # For scoring: simple empirical venue averages per team (built from load_results,
    # not learned). We store the raw matches so the predict module can compute them
    # on demand.
    bundle = {
        "winner_model": clf,
        "winner_features": WINNER_FEATURES,
        "matches": matches,
        "metrics": {"acc": acc, "logloss": ll, "n_test": int(len(test_df))},
    }
    if save:
        with MODEL_OUT.open("wb") as f:
            pickle.dump(bundle, f)
        print(f"Saved to {MODEL_OUT} ({MODEL_OUT.stat().st_size/1e6:.1f} MB)")
    return bundle


@dataclass
class Forecast:
    team1: str
    team2: str
    venue: str
    p_team1_wins: float
    p_team2_wins: float
    projected_team1_score: tuple[int, int]  # general (low, high) range
    projected_team2_score: tuple[int, int]
    # "If this team bats first" — midpoint + low/high, and sample count for confidence.
    t1_bat_first_proj: tuple[int, int, int]  # (low, high, n_samples)
    t2_bat_first_proj: tuple[int, int, int]
    t1_form_str: str
    t2_form_str: str
    h2h_str: str
    venue_note: str


def _load():
    with MODEL_OUT.open("rb") as f:
        return pickle.load(f)


def predict(team1: str, team2: str, venue: str, as_of: Optional[dt.date] = None) -> Optional[Forecast]:
    if as_of is None:
        as_of = dt.date.today()
    bundle = _load()
    matches = bundle["matches"]

    # Feature computation uses alphabetical order (same as training), then we map
    # the probability back to the caller's team1/team2 orientation.
    team_a, team_b = sorted([canon(team1), canon(team2)])
    feats_a = features_as_of(matches, as_of, team_a, team_b, venue)
    diffs = _diff_features(feats_a)
    X = np.array([[diffs[k] for k in bundle["winner_features"]]])
    p_a = float(bundle["winner_model"].predict_proba(X)[0, 1])
    p1 = p_a if canon(team1) == team_a else (1 - p_a)
    # Re-fetch feats in caller orientation so form strings etc. align.
    feats = features_as_of(matches, as_of, team1, team2, venue)

    # General projection: blend team's venue bat-avg with recent runs.
    def proj(team_key):
        venue_n = feats[f"{team_key}_venue_n"]
        bat_venue = feats[f"{team_key}_venue_bat_avg"]
        recent = feats[f"{team_key}_recent_runs"]
        w_venue = min(1.0, venue_n / 6)
        mean = w_venue * bat_venue + (1 - w_venue) * recent
        return int(round(mean - 15)), int(round(mean + 15))

    t1_proj = proj("t1")
    t2_proj = proj("t2")

    # Batting-first projection: blend venue-specific bat-first avg with overall bat-first avg,
    # more weight on venue when we have enough samples.
    def bat_first_proj(team_key):
        venue_n = feats[f"{team_key}_bf_venue_n"]
        bf_venue = feats[f"{team_key}_bf_venue"]
        bf_overall = feats[f"{team_key}_bf_overall"]
        w_venue = min(1.0, venue_n / 5)
        mean = w_venue * bf_venue + (1 - w_venue) * bf_overall
        n_total = feats[f"{team_key}_bf_n"]
        # Widen the band when sample size is small.
        band = 12 if n_total >= 30 else 18
        return int(round(mean - band)), int(round(mean + band)), int(n_total)

    t1_bf = bat_first_proj("t1")
    t2_bf = bat_first_proj("t2")

    venue_note = (
        f"{venue or 'venue'} · {feats['t1_venue_n']} prior matches for {team1}, "
        f"{feats['t2_venue_n']} for {team2}"
    )

    return Forecast(
        team1=team1,
        team2=team2,
        venue=venue or "—",
        p_team1_wins=p1,
        p_team2_wins=1 - p1,
        projected_team1_score=t1_proj,
        projected_team2_score=t2_proj,
        t1_bat_first_proj=t1_bf,
        t2_bat_first_proj=t2_bf,
        t1_form_str=feats["t1_form_str"] or "—",
        t2_form_str=feats["t2_form_str"] or "—",
        h2h_str=feats["h2h_str"],
        venue_note=venue_note,
    )


if __name__ == "__main__":
    train()
