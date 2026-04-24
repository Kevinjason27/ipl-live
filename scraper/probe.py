"""Probe cricbuzz endpoints with plain requests + real UA, dump HTML for inspection."""
import requests
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "investigation"
OUT.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

TARGETS = [
    ("cb_home", "https://www.cricbuzz.com/"),
    ("cb_live", "https://www.cricbuzz.com/cricket-match/live-scores"),
    ("cb_schedule", "https://www.cricbuzz.com/cricket-schedule/upcoming-series/all"),
    ("ipl_home", "https://www.iplt20.com/"),
    ("ipl_matches", "https://www.iplt20.com/matches"),
]

for name, url in TARGETS:
    r = requests.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
    p = OUT / f"req_{name}.html"
    p.write_text(r.text)
    print(f"{name:15s} {r.status_code}  {len(r.text):>7}B  final={r.url}")
