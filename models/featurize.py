"""
Convert Cricsheet IPL JSONs into a flat ball-by-ball training table.

Each row is the state AFTER a single legal delivery, labelled with whether the
batting team went on to win the match. Meant for training an in-match
win-probability classifier.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
JSON_DIR = ROOT / "data" / "cricsheet" / "json"
OUT_PARQUET = ROOT / "data" / "cricsheet" / "ball_states.parquet"


def featurize_match(match: dict) -> list[dict]:
    info = match["info"]
    outcome = info.get("outcome", {}) or {}
    winner = outcome.get("winner")
    if not winner:
        return []  # Tie / No Result — no binary label.

    overs_per_innings = int(info.get("overs", 20))
    season = str(info.get("season", ""))
    venue = info.get("venue", "")
    teams = info.get("teams", [])
    if len(teams) != 2:
        return []

    rows: list[dict] = []
    innings_totals: list[int] = []

    for inn_idx, innings in enumerate(match.get("innings", [])):
        bat_team = innings.get("team")
        bowl_team = next((t for t in teams if t != bat_team), None)
        target = (innings_totals[0] + 1) if inn_idx == 1 and innings_totals else 0

        runs = 0
        wickets = 0
        legal_balls = 0

        for over in innings.get("overs", []):
            for d in over.get("deliveries", []):
                runs += int(d.get("runs", {}).get("total", 0))
                if d.get("wickets"):
                    wickets += len(d["wickets"])
                extras = d.get("extras", {}) or {}
                # Only wides + noballs do not count as a legal ball.
                if not ("wides" in extras or "noballs" in extras):
                    legal_balls += 1

                balls_remaining = max(0, overs_per_innings * 6 - legal_balls)
                runs_needed = max(0, target - runs) if target else 0
                # Avoid divide-by-zero in RRR/CRR.
                crr = (runs / legal_balls * 6) if legal_balls else 0.0
                rrr = (runs_needed / balls_remaining * 6) if balls_remaining and target else 0.0

                rows.append(
                    {
                        "season": season,
                        "venue": venue,
                        "bat_team": bat_team,
                        "bowl_team": bowl_team,
                        "innings": inn_idx + 1,
                        "balls_bowled": legal_balls,
                        "balls_remaining": balls_remaining,
                        "wickets": wickets,
                        "wickets_in_hand": max(0, 10 - wickets),
                        "runs": runs,
                        "target": target,
                        "runs_needed": runs_needed,
                        "crr": round(crr, 4),
                        "rrr": round(rrr, 4),
                        "did_bat_team_win": int(bat_team == winner),
                    }
                )

        innings_totals.append(runs)

    return rows


def build_dataset() -> pd.DataFrame:
    files = sorted(JSON_DIR.glob("*.json"))
    all_rows: list[dict] = []
    skipped = 0
    for i, p in enumerate(files):
        try:
            with p.open() as f:
                match = json.load(f)
        except Exception:
            skipped += 1
            continue
        rows = featurize_match(match)
        if not rows:
            skipped += 1
            continue
        # Use filename (match id) for traceability
        for r in rows:
            r["match_id"] = p.stem
        all_rows.extend(rows)
        if (i + 1) % 200 == 0:
            print(f"  processed {i + 1}/{len(files)} matches")

    df = pd.DataFrame(all_rows)
    print(f"Done. matches={len(files)} skipped={skipped} rows={len(df):,}")
    return df


if __name__ == "__main__":
    df = build_dataset()
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved to {OUT_PARQUET}  ({OUT_PARQUET.stat().st_size / 1e6:.1f} MB)")
    print("\nSeason coverage:")
    print(df.groupby("season").size().tail(10))
