"""
Cricbuzz scraper — discover IPL matches and fetch their live state.

Everything is done with plain `requests` + HTML parsing. The real match state
lives inside a React Flight payload (see flight.py).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional

import requests
from bs4 import BeautifulSoup

from .flight import extract_miniscore, extract_match_header

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

BASE = "https://www.cricbuzz.com"


@dataclass
class MatchLink:
    match_id: str
    url: str
    title: str
    status_hint: str  # "Live", "Preview", "Complete", "won" etc. parsed from link text


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def discover_ipl_matches(session: Optional[requests.Session] = None) -> list[MatchLink]:
    """Scrape the live-scores page for IPL 2026 match links (live + upcoming + recent)."""
    s = session or _session()
    r = s.get(f"{BASE}/cricket-match/live-scores", timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    seen = set()
    matches: list[MatchLink] = []
    for a in soup.select('a[href*="/live-cricket-scores/"]'):
        href = a.get("href", "")
        if "/ipl-2026" not in href and "indian-premier-league-2026" not in href:
            continue
        # /live-cricket-scores/151889/gt-vs-rcb-34th-match-ipl-2026
        m = re.match(r"^/live-cricket-scores/(\d+)/", href)
        if not m:
            continue
        mid = m.group(1)
        if mid in seen:
            continue
        seen.add(mid)
        text = a.get_text(" ", strip=True)
        # status hint: text like "GTvsRCB-Preview" or "GTvsRCB-RCB won"
        hint = text.split("-", 1)[1] if "-" in text else text
        matches.append(
            MatchLink(
                match_id=mid,
                url=BASE + href,
                title=text,
                status_hint=hint.strip(),
            )
        )
    return matches


def pick_live_or_next(matches: Iterable[MatchLink]) -> Optional[MatchLink]:
    """Return the first Live match; else first Preview (upcoming); else first match."""
    matches = list(matches)
    for m in matches:
        if re.search(r"\blive\b", m.status_hint, re.IGNORECASE):
            return m
    for m in matches:
        if "preview" in m.status_hint.lower():
            return m
    return matches[0] if matches else None


@dataclass
class LiveSnapshot:
    fetched_at: str
    match_id: str
    status: str
    state: str  # e.g. "In Progress", "Complete", "Preview"
    format: str
    series_name: str
    team1: dict
    team2: dict
    innings_scores: list[dict]  # inningsScoreList entries
    bat_team_id: Optional[int]
    bowl_team_id: Optional[int]
    current_innings_id: Optional[int]
    overs: Optional[float]
    runs: Optional[int]
    wickets: Optional[int]
    target: Optional[int]
    current_run_rate: Optional[float]
    required_run_rate: Optional[float]
    partnership_runs: Optional[int]
    partnership_balls: Optional[int]
    striker: Optional[dict]
    non_striker: Optional[dict]
    bowler_striker: Optional[dict]
    bowler_non_striker: Optional[dict]
    recent_ovr_stats: Optional[str]
    raw_miniscore: dict
    raw_header: dict


def fetch_live(url: str, session: Optional[requests.Session] = None) -> Optional[LiveSnapshot]:
    s = session or _session()
    r = s.get(url, timeout=20)
    r.raise_for_status()

    miniscore = extract_miniscore(r.text) or {}
    header = extract_match_header(r.text) or {}

    bat_team = miniscore.get("batTeam") or {}
    innings_list = (
        miniscore.get("matchScoreDetails", {}).get("inningsScoreList")
        or []
    )
    # Current innings is the one whose ballNbr or runs match miniscore.inningsId
    inn_id = miniscore.get("inningsId")

    snap = LiveSnapshot(
        fetched_at=datetime.utcnow().isoformat() + "Z",
        match_id=str(header.get("matchId", "")),
        status=miniscore.get("status") or header.get("status", ""),
        state=header.get("state", ""),
        format=header.get("matchFormat", ""),
        series_name=header.get("seriesName", ""),
        team1=header.get("team1", {}),
        team2=header.get("team2", {}),
        innings_scores=innings_list,
        bat_team_id=bat_team.get("teamId"),
        bowl_team_id=None,
        current_innings_id=inn_id,
        overs=miniscore.get("overs"),
        runs=bat_team.get("teamScore"),
        wickets=bat_team.get("teamWkts"),
        target=miniscore.get("target"),
        current_run_rate=miniscore.get("currentRunRate"),
        required_run_rate=miniscore.get("requiredRunRate"),
        partnership_runs=(miniscore.get("partnerShip") or {}).get("runs"),
        partnership_balls=(miniscore.get("partnerShip") or {}).get("balls"),
        striker=miniscore.get("batsmanStriker"),
        non_striker=miniscore.get("batsmanNonStriker"),
        bowler_striker=miniscore.get("bowlerStriker"),
        bowler_non_striker=miniscore.get("bowlerNonStriker"),
        recent_ovr_stats=miniscore.get("recentOvsStats"),
        raw_miniscore=miniscore,
        raw_header=header,
    )

    # Derive bowling team (different Flight entries use `teamId` vs `id`)
    for t in (header.get("team1", {}), header.get("team2", {})):
        tid = t.get("teamId") or t.get("id")
        if tid and tid != snap.bat_team_id:
            snap.bowl_team_id = tid
            break

    return snap


if __name__ == "__main__":
    import json

    matches = discover_ipl_matches()
    print(f"Found {len(matches)} IPL matches on live-scores page:")
    for m in matches[:10]:
        print(f"  {m.match_id}  [{m.status_hint}]  {m.title}")

    target = pick_live_or_next(matches)
    if not target:
        raise SystemExit("No IPL matches discovered.")
    print(f"\nFetching: {target.title}  ({target.url})")
    snap = fetch_live(target.url)
    if snap is None:
        raise SystemExit("Failed to extract miniscore.")

    print(f"\n--- Snapshot @ {snap.fetched_at} ---")
    print(f"Status    : {snap.status}")
    print(f"Score     : {snap.runs}/{snap.wickets} in {snap.overs} overs  (innings {snap.current_innings_id})")
    print(f"Target    : {snap.target}")
    print(f"CRR       : {snap.current_run_rate}    RRR: {snap.required_run_rate}")
    print(f"Striker   : {snap.striker}")
    print(f"Bowler    : {snap.bowler_striker}")
    print(f"Innings list: {json.dumps(snap.innings_scores, indent=2)}")
