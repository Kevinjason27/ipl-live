"""Derived live stats from a LiveSnapshot."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .cricbuzz import LiveSnapshot


def overs_to_balls(overs: float) -> int:
    """Cricket 'overs' are shown as OVR.BALL, e.g. 18.5 = 18 overs + 5 balls = 113 balls."""
    if overs is None:
        return 0
    whole = int(overs)
    balls = round((overs - whole) * 10)
    return whole * 6 + balls


def balls_to_overs(balls: int) -> float:
    return balls // 6 + (balls % 6) / 10


@dataclass
class DerivedStats:
    balls_bowled: int
    balls_remaining: int
    runs_needed: Optional[int]
    projected_innings_runs: Optional[int]
    current_run_rate: Optional[float]
    required_run_rate: Optional[float]
    net_run_rate_match: Optional[float]  # bat_team CRR - bowl_team CRR (match-level only)
    win_prob: Optional[float]  # placeholder until ML layer lands


def compute(snap: LiveSnapshot, overs_per_innings: int = 20) -> DerivedStats:
    balls_bowled = overs_to_balls(snap.overs or 0)
    balls_remaining = max(0, overs_per_innings * 6 - balls_bowled)

    # Projected innings total: extrapolate at current run rate for balls remaining.
    projected: Optional[int] = None
    if snap.runs is not None and balls_bowled > 0 and snap.current_run_rate is not None:
        projected = int(round(snap.runs + balls_remaining * snap.current_run_rate / 6))

    # Runs still needed (2nd innings only)
    runs_needed: Optional[int] = None
    if snap.target and snap.runs is not None:
        runs_needed = max(0, snap.target - snap.runs)

    # Match-level "net run rate" — differential between batting CRR and bowling team's
    # earlier innings RR. Not the same as tournament NRR, but it's the in-match signal
    # most viewers look at.
    nrr: Optional[float] = None
    if snap.innings_scores:
        bowl_inn = next(
            (i for i in snap.innings_scores if i.get("batTeamId") == snap.bowl_team_id),
            None,
        )
        if bowl_inn and bowl_inn.get("overs") and snap.current_run_rate is not None:
            bowl_rr = bowl_inn["score"] / bowl_inn["overs"]
            nrr = round(snap.current_run_rate - bowl_rr, 3)

    return DerivedStats(
        balls_bowled=balls_bowled,
        balls_remaining=balls_remaining,
        runs_needed=runs_needed,
        projected_innings_runs=projected,
        current_run_rate=snap.current_run_rate,
        required_run_rate=snap.required_run_rate,
        net_run_rate_match=nrr,
        win_prob=None,
    )
