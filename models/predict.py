"""
Load the trained win-probability model and apply it to a live Cricbuzz snapshot.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from scraper.cricbuzz import LiveSnapshot
from scraper.stats import overs_to_balls

MODEL_PATH = Path(__file__).resolve().parent / "win_prob.pkl"


@lru_cache(maxsize=1)
def _load():
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def snapshot_to_features(snap: LiveSnapshot, overs_per_innings: int = 20) -> Optional[dict]:
    if snap.current_innings_id is None or snap.runs is None or snap.overs is None:
        return None
    balls_bowled = overs_to_balls(snap.overs)
    balls_remaining = max(0, overs_per_innings * 6 - balls_bowled)
    wickets = snap.wickets or 0
    target = snap.target or 0
    runs_needed = max(0, target - snap.runs) if target else 0
    crr = snap.current_run_rate or 0.0
    rrr = snap.required_run_rate or 0.0

    return {
        "innings": snap.current_innings_id,
        "balls_bowled": balls_bowled,
        "balls_remaining": balls_remaining,
        "wickets": wickets,
        "wickets_in_hand": max(0, 10 - wickets),
        "runs": snap.runs,
        "target": target,
        "runs_needed": runs_needed,
        "crr": float(crr),
        "rrr": float(rrr),
    }


def predict_win_prob(snap: LiveSnapshot) -> Optional[float]:
    """Return P(batting team wins the match) in [0, 1], or None if not enough state."""
    feats = snapshot_to_features(snap)
    if feats is None:
        return None
    bundle = _load()
    model = bundle["model"]
    cols = bundle["features"]
    X = pd.DataFrame([feats])[cols]
    try:
        return float(model.predict_proba(X)[0, 1])
    except Exception:
        return None
