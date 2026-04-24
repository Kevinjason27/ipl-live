"""
Parsers for the React Server Components (Flight) payload that Cricbuzz embeds
in its Next.js pages via `self.__next_f.push([1, "..."])`.

The Flight stream is a mix of component trees and data blobs; rather than try
to parse the whole protocol, we concatenate all chunks and extract the JSON
objects we care about by key name + brace balancing.
"""
from __future__ import annotations

import json
import re
from typing import Optional

_PUSH_RE = re.compile(r'self\.__next_f\.push\(\[1,"((?:\\.|[^"\\])*)"\]\)', re.DOTALL)


def concat_flight(html: str) -> str:
    """Concatenate and JSON-unescape every __next_f chunk in the page."""
    decoded = []
    for chunk in _PUSH_RE.findall(html):
        try:
            decoded.append(json.loads(f'"{chunk}"'))
        except Exception:
            pass
    return "".join(decoded)


def _balanced_object(blob: str, open_pos: int) -> Optional[str]:
    """Return substring starting at `open_pos` (must be '{') that is a balanced
    JSON object. Handles nested braces and quoted strings with escapes."""
    if open_pos >= len(blob) or blob[open_pos] != "{":
        return None
    depth = 0
    in_str = False
    esc = False
    i = open_pos
    while i < len(blob):
        c = blob[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return blob[open_pos : i + 1]
        i += 1
    return None


def extract_object(html_or_blob: str, key: str) -> Optional[dict]:
    """Find the first `"<key>":{...}` in the Flight blob and return it parsed."""
    blob = html_or_blob if "__next_f" not in html_or_blob else concat_flight(html_or_blob)
    needle = f'"{key}":'
    start = blob.find(needle)
    if start == -1:
        return None
    brace = blob.find("{", start + len(needle))
    if brace == -1 or brace - (start + len(needle)) > 3:
        return None
    raw = _balanced_object(blob, brace)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def extract_miniscore(html: str) -> Optional[dict]:
    """Return the Cricbuzz `miniscore` object — the live match state."""
    return extract_object(html, "miniscore")


def extract_match_header(html: str) -> Optional[dict]:
    """Return the `matchHeader` object (teams, venue, format, status)."""
    # Some pages use matchHeader, others use matchInfo. Try both.
    return extract_object(html, "matchHeader") or extract_object(html, "matchInfo")
