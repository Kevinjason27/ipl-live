"""
One-off investigation: load Cricbuzz live-matches pages, capture every
XHR/fetch that returns JSON so we can identify the real data endpoints.
"""
import json
import re
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).parent.parent / "data" / "investigation"
OUT.mkdir(parents=True, exist_ok=True)

api_calls: list[dict] = []


def on_response(response):
    url = response.url
    ct = response.headers.get("content-type", "")
    if "json" not in ct and not url.endswith(".json"):
        return
    try:
        body = response.json()
    except Exception:
        body = None
    entry = {
        "url": url,
        "status": response.status,
        "content_type": ct,
        "sample_keys": list(body.keys())[:25] if isinstance(body, dict) else None,
        "is_list": isinstance(body, list),
        "list_len": len(body) if isinstance(body, list) else None,
    }
    api_calls.append(entry)
    if body is not None:
        safe = re.sub(r"[^a-zA-Z0-9]+", "_", url)[-140:]
        (OUT / f"{safe}.json").write_text(json.dumps(body, indent=2)[:400_000])


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
            )
        )
        page = ctx.new_page()
        page.on("response", on_response)

        targets = [
            ("home", "https://www.cricbuzz.com/"),
            ("live", "https://www.cricbuzz.com/cricket-match/live-scores"),
            ("ipl_series", "https://www.cricbuzz.com/cricket-series/9237/indian-premier-league-2026"),
        ]
        for name, url in targets:
            print(f"[{name}] loading {url} ...")
            try:
                page.goto(url, wait_until="networkidle", timeout=60_000)
                page.wait_for_timeout(3000)
                (OUT / f"{name}.html").write_text(page.content())
            except Exception as e:
                print(f"  {name} load failed: {e}")

        # Find links that look like individual live matches
        match_links = page.eval_on_selector_all(
            "a",
            """els => {
                const seen = new Set();
                const out = [];
                for (const e of els) {
                    const href = e.href || '';
                    const text = (e.innerText || '').trim().slice(0, 100);
                    if (/\\/live-cricket-scores\\/|\\/cricket-scores\\/|\\/cricket-match\\/commentary\\//.test(href)) {
                        if (!seen.has(href)) {
                            seen.add(href);
                            out.push({text, href});
                        }
                    }
                }
                return out.slice(0, 40);
            }""",
        )
        (OUT / "candidate_links.json").write_text(json.dumps(match_links, indent=2))

        (OUT / "api_calls.json").write_text(json.dumps(api_calls, indent=2))
        browser.close()

    print(f"\nCaptured {len(api_calls)} JSON responses.")
    print(f"Candidate match links: {len(match_links)}")
    print(f"Output dir: {OUT}")


if __name__ == "__main__":
    main()
