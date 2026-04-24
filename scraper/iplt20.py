"""
Scrape iplt20.com for per-match highlight videos.

Their /videos page is a ~470KB HTML file that lists every clip ever posted. Each
clip URL follows the pattern:
    /video/<id>/ipl-<year>-m<match_num>-<slug>?tagNames=<year>
We fetch the page (cached in-memory), filter by match number, and return a
de-duplicated list of (title, absolute_url) tuples.

Note: works from residential IPs (tested). On datacenter IPs (Streamlit Cloud,
AWS, etc.) Akamai may block this — callers should handle empty results.
"""
from __future__ import annotations

import re
import time
from typing import Optional

import requests

BASE = "https://www.iplt20.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9",
    "Accept-Language": "en-US,en;q=0.9",
}

_CACHE: dict[str, tuple[float, str]] = {}
_CACHE_TTL = 600  # 10 minutes


def _get_videos_html() -> Optional[str]:
    """Fetch and cache the iplt20 videos page. Returns None on any failure."""
    now = time.time()
    cached = _CACHE.get("videos")
    if cached and (now - cached[0]) < _CACHE_TTL:
        return cached[1]
    try:
        r = requests.get(f"{BASE}/videos", headers=HEADERS, timeout=15)
        if r.status_code != 200 or "Access Denied" in r.text[:500]:
            return None
        _CACHE["videos"] = (now, r.text)
        return r.text
    except Exception:
        return None


def _slug_to_title(slug: str) -> str:
    """'ipl-2026-m34-rcb-vs-gt---amazing-moments' → 'RCB vs GT — Amazing Moments'"""
    # Strip the year and match prefix
    s = re.sub(r"^ipl-\d{4}-m\d+-", "", slug)
    s = s.replace("---", " — ").replace("--", " — ").replace("-", " ")
    return s.strip().title().replace(" Vs ", " vs ").replace(" Of ", " of ")


def fetch_match_videos(match_num: int, year: int = 2026, limit: int = 6) -> list[tuple[str, str]]:
    """Return list of (title, absolute_url) for this match's highlight clips."""
    html = _get_videos_html()
    if not html:
        return []

    # Pattern: /video/<id>/ipl-<year>-m<match_num>-<slug>  — capture id + slug.
    pattern = re.compile(
        rf'(/video/\d+/ipl-{year}-m{match_num}-[a-z0-9-]+)(?:\?[^"\s<>]*)?',
        re.IGNORECASE,
    )
    seen = set()
    results: list[tuple[str, str]] = []
    for m in pattern.finditer(html):
        path = m.group(1)
        if path in seen:
            continue
        seen.add(path)
        slug = path.rsplit("/", 1)[-1]
        results.append((_slug_to_title(slug), BASE + path))
        if len(results) >= limit:
            break
    return results


def parse_match_num(match_desc: str) -> Optional[int]:
    """'34th Match' → 34.  'Qualifier 1' → None."""
    m = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+Match", match_desc)
    return int(m.group(1)) if m else None


if __name__ == "__main__":
    for num in (34, 35, 36, 33):
        vids = fetch_match_videos(num)
        print(f"\nMatch #{num}: {len(vids)} videos")
        for title, url in vids:
            print(f"  {title:55s} {url}")
