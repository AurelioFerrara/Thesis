import time
import requests
from datetime import datetime, timezone
from srgssr_articles.settings import Settings
from srgssr_articles.auth import OAuthClientCredentials

TARGET_YEAR = 2000
MAX_PAGES = 2000          # safety cap
STALL_PAGES = 30          # stop if no older min date for N pages
SLEEP_SECONDS = 0.05      # be polite but faster

def parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))

def fetch_page(url: str, token: str, cursor: str | None, publisher: str | None):
    params = {"limit": 10}
    if cursor:
        params["cursor"] = cursor
    if publisher:
        params["publisher"] = publisher

    r = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}"},
        params=params,
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    return data.get("results", []), data.get("cursor")

def scan(publisher: str | None = None):
    s = Settings()
    token = OAuthClientCredentials(s).get_token()
    url = s.base_url.rstrip("/") + "/articles"

    cursor = None
    oldest_seen = None
    newest_seen = None

    stall = 0
    last_oldest = None

    for page in range(1, MAX_PAGES + 1):
        results, cursor = fetch_page(url, token, cursor, publisher)

        if not results:
            print("No results; stopping.")
            break

        dates = [parse_date(a["releaseDate"]) for a in results if "releaseDate" in a]
        if not dates:
            print("No releaseDate fields found on page; stopping.")
            break

        page_min = min(dates)
        page_max = max(dates)

        # global min/max
        oldest_seen = page_min if oldest_seen is None else min(oldest_seen, page_min)
        newest_seen = page_max if newest_seen is None else max(newest_seen, page_max)

        # progress detection
        if last_oldest is not None and oldest_seen >= last_oldest:
            stall += 1
        else:
            stall = 0
            last_oldest = oldest_seen

        pub_label = publisher or "ALL"
        print(
            f"[{pub_label}] page={page} "
            f"page_min={page_min.date()} page_max={page_max.date()} "
            f"oldest_seen={oldest_seen.date()} stall={stall} cursor={'yes' if cursor else 'no'}"
        )

        # ✅ success condition: reached year 2000 or earlier
        if oldest_seen.year <= TARGET_YEAR:
            print("\n✅ Reached year", TARGET_YEAR, "or earlier!")
            print("Oldest seen:", oldest_seen)
            print("Newest seen:", newest_seen)
            return

        # ❌ no progress: likely not moving backwards / cursor not “older pages”
        if stall >= STALL_PAGES:
            print("\n⚠️ No progress in oldest date for", STALL_PAGES, "pages.")
            print("Oldest seen:", oldest_seen)
            print("Newest seen:", newest_seen)
            print("This suggests cursor paging is not moving to older content (or is constrained).")
            return

        if not cursor:
            print("\nReached end (no cursor).")
            print("Oldest seen:", oldest_seen)
            print("Newest seen:", newest_seen)
            return

        time.sleep(SLEEP_SECONDS)

    print("\nStopped due to MAX_PAGES cap.")
    print("Oldest seen:", oldest_seen)
    print("Newest seen:", newest_seen)

if __name__ == "__main__":
    # Try ALL publishers first
    scan(None)
