"""
Train an in-match win-probability classifier on the featurized ball-by-ball data.
Uses a gradient-boosted tree (HistGradientBoostingClassifier) — ~10x faster than
LogisticRegression to fit on this scale, and captures non-linear interactions.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
PARQUET = ROOT / "data" / "cricsheet" / "ball_states.parquet"
MODEL_OUT = ROOT / "models" / "win_prob.pkl"

FEATURES = [
    "innings",
    "balls_bowled",
    "balls_remaining",
    "wickets",
    "wickets_in_hand",
    "runs",
    "target",
    "runs_needed",
    "crr",
    "rrr",
]


def season_year(s: str) -> int:
    """'2020/21' -> 2020, '2024' -> 2024, '' -> 0."""
    s = str(s)
    if not s:
        return 0
    return int(s.split("/")[0])


def main():
    df = pd.read_parquet(PARQUET)
    df["year"] = df["season"].map(season_year)

    train = df[df["year"] <= 2023].copy()
    test = df[(df["year"] >= 2024) & (df["year"] <= 2025)].copy()
    print(f"train rows={len(train):,}  test rows={len(test):,}")
    print(f"train seasons: {sorted(train['year'].unique())}")
    print(f"test  seasons: {sorted(test['year'].unique())}")

    X_train, y_train = train[FEATURES], train["did_bat_team_win"]
    X_test, y_test = test[FEATURES], test["did_bat_team_win"]

    t0 = time.time()
    clf = HistGradientBoostingClassifier(
        max_iter=400,
        max_depth=6,
        learning_rate=0.05,
        l2_regularization=0.5,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    print(f"fit in {time.time() - t0:.1f}s")

    p_train = clf.predict_proba(X_train)[:, 1]
    p_test = clf.predict_proba(X_test)[:, 1]

    print("\n--- Overall metrics ---")
    print(f"train  acc={accuracy_score(y_train, p_train >= 0.5):.3f}  "
          f"logloss={log_loss(y_train, p_train):.3f}  brier={brier_score_loss(y_train, p_train):.3f}")
    print(f"test   acc={accuracy_score(y_test, p_test >= 0.5):.3f}  "
          f"logloss={log_loss(y_test, p_test):.3f}  brier={brier_score_loss(y_test, p_test):.3f}")

    # Split metrics by innings and by match phase, so we know where the model is weakest.
    print("\n--- Test metrics by innings and phase ---")
    test = test.assign(pred=p_test)
    test["phase"] = pd.cut(
        test["balls_bowled"],
        bins=[-1, 36, 72, 108, 130],
        labels=["1-6ov", "7-12ov", "13-18ov", "19-20ov"],
    )
    grp = test.groupby(["innings", "phase"], observed=True)
    summary = grp.apply(
        lambda g: pd.Series(
            {
                "n": len(g),
                "acc": accuracy_score(g["did_bat_team_win"], g["pred"] >= 0.5),
                "logloss": log_loss(g["did_bat_team_win"], g["pred"]),
            }
        )
    )
    print(summary.round(3))

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_OUT.open("wb") as f:
        pickle.dump({"model": clf, "features": FEATURES}, f)
    print(f"\nSaved model to {MODEL_OUT}  ({MODEL_OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
