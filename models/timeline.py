"""
Match timeline analytics: win-probability curve, biggest moments, player WPA.

For *completed* matches we find the match in our local Cricsheet dataset and
replay every delivery through the in-match model. For *live* matches we could
log snapshots to SQLite and chart those — TODO.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import pickle
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from models.prematch import canon

ROOT = Path(__file__).resolve().parent.parent
CRICSHEET_DIR = ROOT / "data" / "cricsheet" / "json"
WIN_MODEL_PATH = ROOT / "models" / "win_prob.pkl"
CRICSHEET_URL = "https://cricsheet.org/downloads/ipl_male_json.zip"


def _ensure_cricsheet() -> bool:
    """Download + extract Cricsheet IPL data if not present. Return success."""
    if CRICSHEET_DIR.exists() and any(CRICSHEET_DIR.glob("*.json")):
        return True
    try:
        CRICSHEET_DIR.mkdir(parents=True, exist_ok=True)
        r = requests.get(CRICSHEET_URL, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(CRICSHEET_DIR)
        return True
    except Exception:
        return False


@dataclass
class Ball:
    ball_idx: int          # global across both innings
    innings: int
    bat_team: str
    bowl_team: str
    over: float            # decimal (18.5 = 18 overs + 5 balls)
    runs: int              # cumulative bat-team runs
    wickets: int           # cumulative bat-team wickets
    balls_bowled: int
    runs_this_ball: int
    is_wicket: bool
    batter: str
    non_striker: str
    bowler: str
    target: int            # 0 for 1st innings
    win_prob_bat: float    # P(bat team wins) at end of this delivery


@lru_cache(maxsize=1)
def _load_model():
    with WIN_MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def find_cricsheet_match(
    team1: str, team2: str, date: Optional[dt.date] = None
) -> tuple[Optional[dict], Optional[dt.date], bool]:
    """Find a Cricsheet match where the two teams match.
    Returns (match_json, match_date, is_exact_date). If `date` is supplied and
    not found, falls back to the most recent prior match between these teams
    with is_exact_date=False."""
    if not _ensure_cricsheet():
        return None, None, False
    t1c, t2c = canon(team1), canon(team2)
    target = {t1c, t2c}

    exact: Optional[dict] = None
    exact_date: Optional[dt.date] = None
    best: Optional[dict] = None
    best_date: Optional[dt.date] = None

    for p in CRICSHEET_DIR.glob("*.json"):
        try:
            with p.open() as f:
                m = json.load(f)
        except Exception:
            continue
        info = m.get("info", {})
        teams = {canon(t) for t in info.get("teams", [])}
        if teams != target:
            continue
        try:
            md = dt.date.fromisoformat(info.get("dates", [""])[0])
        except Exception:
            continue
        if date is not None and md == date:
            exact, exact_date = m, md
            break
        if best_date is None or md > best_date:
            best, best_date = m, md

    if exact is not None:
        return exact, exact_date, True
    return best, best_date, False


def match_to_balls(match: dict) -> list[dict]:
    """Walk every delivery in the match, return a list of state dicts.
    These match the feature schema the win-prob model expects."""
    info = match.get("info", {})
    teams = info.get("teams", [])
    if len(teams) != 2:
        return []

    rows: list[dict] = []
    innings_totals: list[int] = []
    global_idx = 0

    for inn_idx, innings in enumerate(match.get("innings", [])):
        bat_team = canon(innings.get("team", ""))
        bowl_team = next((canon(t) for t in teams if canon(t) != bat_team), None)
        target = (innings_totals[0] + 1) if inn_idx == 1 and innings_totals else 0

        runs = 0
        wickets = 0
        legal_balls = 0
        ball_in_over = 0
        last_over_num = -1

        for over in innings.get("overs", []):
            over_num = over.get("over", 0)
            if over_num != last_over_num:
                ball_in_over = 0
                last_over_num = over_num

            for d in over.get("deliveries", []):
                prev_runs = runs
                prev_wkts = wickets
                runs += int(d.get("runs", {}).get("total", 0))
                is_wicket = bool(d.get("wickets"))
                if is_wicket:
                    wickets += len(d["wickets"])
                extras = d.get("extras", {}) or {}
                is_legal = not ("wides" in extras or "noballs" in extras)
                if is_legal:
                    legal_balls += 1
                    ball_in_over += 1

                balls_remaining = max(0, 120 - legal_balls)
                runs_needed = max(0, target - runs) if target else 0
                crr = (runs / legal_balls * 6) if legal_balls else 0.0
                rrr = (runs_needed / balls_remaining * 6) if balls_remaining and target else 0.0

                rows.append({
                    "ball_idx": global_idx,
                    "innings": inn_idx + 1,
                    "bat_team": bat_team,
                    "bowl_team": bowl_team,
                    "over_display": round(over_num + ball_in_over / 10, 1),
                    "runs": runs,
                    "wickets": wickets,
                    "balls_bowled": legal_balls,
                    "balls_remaining": balls_remaining,
                    "wickets_in_hand": max(0, 10 - wickets),
                    "runs_this_ball": runs - prev_runs,
                    "is_wicket": is_wicket,
                    "batter": d.get("batter", ""),
                    "non_striker": d.get("non_striker", ""),
                    "bowler": d.get("bowler", ""),
                    "target": target,
                    "runs_needed": runs_needed,
                    "crr": round(crr, 4),
                    "rrr": round(rrr, 4),
                })
                global_idx += 1

        innings_totals.append(runs)

    return rows


def compute_timeline(match: dict) -> list[Ball]:
    """Return a list of Ball objects with per-ball win probability attached."""
    rows = match_to_balls(match)
    if not rows:
        return []

    bundle = _load_model()
    model = bundle["model"]
    features = bundle["features"]

    df = pd.DataFrame(rows)
    df["win_prob_bat"] = model.predict_proba(df[features])[:, 1]

    out: list[Ball] = []
    for r in df.to_dict(orient="records"):
        out.append(
            Ball(
                ball_idx=r["ball_idx"],
                innings=r["innings"],
                bat_team=r["bat_team"],
                bowl_team=r["bowl_team"],
                over=r["over_display"],
                runs=r["runs"],
                wickets=r["wickets"],
                balls_bowled=r["balls_bowled"],
                runs_this_ball=r["runs_this_ball"],
                is_wicket=r["is_wicket"],
                batter=r["batter"],
                non_striker=r["non_striker"],
                bowler=r["bowler"],
                target=r["target"],
                win_prob_bat=float(r["win_prob_bat"]),
            )
        )
    return out


@dataclass
class Moment:
    over: float
    swing: float           # signed: + means bat team gained
    runs: int
    is_wicket: bool
    batter: str
    bowler: str
    bat_team: str
    win_prob_bat_before: float
    win_prob_bat_after: float


def biggest_moments(timeline: list[Ball], top_n: int = 3) -> list[Moment]:
    """Top-N balls by absolute win-probability swing."""
    moments: list[Moment] = []
    for i, b in enumerate(timeline):
        if i == 0:
            prev_p = 0.5
        else:
            prev = timeline[i - 1]
            # On innings switch: compare against the chasing team's *starting* win prob
            # (= 1 - bat team's win prob at end of innings 1), so the first ball of
            # innings 2 doesn't register as a massive swing artifact.
            if prev.innings != b.innings:
                prev_p = 1 - prev.win_prob_bat  # orient to new bat team
            else:
                prev_p = prev.win_prob_bat
        swing = b.win_prob_bat - prev_p
        moments.append(
            Moment(
                over=b.over,
                swing=swing,
                runs=b.runs_this_ball,
                is_wicket=b.is_wicket,
                batter=b.batter,
                bowler=b.bowler,
                bat_team=b.bat_team,
                win_prob_bat_before=prev_p,
                win_prob_bat_after=b.win_prob_bat,
            )
        )
    moments.sort(key=lambda m: abs(m.swing), reverse=True)
    return moments[:top_n]


def player_wpa(timeline: list[Ball]) -> dict:
    """Per-player cumulative Win Probability Added.
    Batter gets credit for swings on balls they face; bowler gets the negative."""
    batters: dict[str, float] = {}
    bowlers: dict[str, float] = {}
    prev_p_by_innings = {}

    for b in timeline:
        key = (b.innings, b.bat_team)
        prev_p = prev_p_by_innings.get(key, 0.5)
        swing = b.win_prob_bat - prev_p
        batters[b.batter] = batters.get(b.batter, 0.0) + swing
        # Bowler's perspective: they lose when bat team gains.
        bowlers[b.bowler] = bowlers.get(b.bowler, 0.0) - swing
        prev_p_by_innings[key] = b.win_prob_bat

    top_batters = sorted(batters.items(), key=lambda x: x[1], reverse=True)
    top_bowlers = sorted(bowlers.items(), key=lambda x: x[1], reverse=True)
    return {
        "batters": top_batters,
        "bowlers": top_bowlers,
    }


if __name__ == "__main__":
    m, md, exact = find_cricsheet_match("Royal Challengers Bengaluru", "Gujarat Titans")
    if not m:
        raise SystemExit("No match found")
    print(f"Found: {m['info']['teams']} · {md}  (exact date match: {exact})")
    tl = compute_timeline(m)
    print(f"Timeline: {len(tl)} balls")
    print(f"Final win_prob (bat team {tl[-1].bat_team}): {tl[-1].win_prob_bat:.3f}")

    print("\nBiggest moments:")
    for mom in biggest_moments(tl, top_n=5):
        direction = mom.bat_team if mom.swing > 0 else ("bowl team")
        evt = "W" if mom.is_wicket else f"{mom.runs}r"
        print(f"  Over {mom.over:5.1f}  {evt}  "
              f"{mom.win_prob_bat_before:.2f} → {mom.win_prob_bat_after:.2f}  "
              f"swing {mom.swing:+.2f}  · {mom.batter} vs {mom.bowler}")

    wpa = player_wpa(tl)
    print("\nTop 5 batters by WPA:")
    for name, v in wpa["batters"][:5]:
        print(f"  {name:30s}  {v:+.3f}")
    print("Top 5 bowlers by WPA:")
    for name, v in wpa["bowlers"][:5]:
        print(f"  {name:30s}  {v:+.3f}")
