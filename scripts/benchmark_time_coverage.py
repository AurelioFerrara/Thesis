import time
from datetime import datetime
import requests
from srgssr_articles.settings import Settings
from srgssr_articles.auth import OAuthClientCredentials

PAGES = 300
SLEEP = 0.2
PUBLISHER = "SWI" #None  # e.g. "SRF"

def parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))

def main():
    s = Settings()
    token = OAuthClientCredentials(s).get_token()
    url = s.base_url.rstrip("/") + "/articles"

    cursor = None
    oldest = None
    newest = None

    t_start = time.perf_counter()

    for i in range(1, PAGES + 1):
        params = {"limit": 10}
        if cursor:
            params["cursor"] = cursor
        if PUBLISHER:
            params["publisher"] = PUBLISHER

        r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, params=params, timeout=30)
        if r.status_code != 200:
            print("status", r.status_code, r.text[:120])
            time.sleep(2.0)
            continue

        data = r.json()
        cursor = data.get("cursor")
        results = data.get("results", [])

        pubs = {a.get("publisher") for a in results}
        if pubs != {"SWI"}:
            print("⚠️ Publisher mix detected:", pubs)
    # optional: show an example
            ex = next(a for a in results if a.get("publisher") != "SWI")
            print("Example non-SWI:", ex.get("publisher"), ex.get("id"))
            break

        if not results:
            print("No results, stopping.")
            break

        dates = [parse_dt(a["releaseDate"]) for a in results if "releaseDate" in a]
        page_min = min(dates); page_max = max(dates)

        oldest = page_min if oldest is None else min(oldest, page_min)
        newest = page_max if newest is None else max(newest, page_max)

        if i % 25 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"page={i} newest={newest.date()} oldest={oldest.date()} elapsed={elapsed:.1f}s")

        if not cursor:
            print("No cursor, end reached.")
            break

        time.sleep(SLEEP)

    elapsed = time.perf_counter() - t_start
    print("\n--- Summary ---")
    print("Newest seen:", newest)
    print("Oldest seen:", oldest)
    if newest and oldest:
        span_days = (newest - oldest).days
        print("Observed span days:", span_days)
        print("Pages:", i, "Elapsed seconds:", elapsed)

if __name__ == "__main__":
    main()