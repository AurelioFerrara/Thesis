"""
scripts/crawl.py
----------------
Cursor-based crawler for SRG SSR Articles v2.
Stores articles in DuckDB with deduplication.
Supports resume via per-publisher checkpoint files.

Usage:
    python scripts/crawl.py --publishers SRF RTS RSI RTR --limit 10
    python scripts/crawl.py --publishers SRF --resume
    python scripts/crawl.py --publishers SWI --swi-en-only
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

# ── Bootstrap path so src/ package is importable ──────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from srgssr_articles.settings import Settings
from srgssr_articles.auth import OAuthClientCredentials

# ── Constants ──────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = Path("data/checkpoints")
DB_PATH = Path("data/raw/articles.duckdb")
DEFAULT_SLEEP = 0.7          # seconds between requests (~1.4 req/s)
LIMIT = 10                   # API max
LOG_INTERVAL = 100           # pages between progress logs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("data/crawl.log")],
)
log = logging.getLogger(__name__)


# ── Database setup ─────────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS articles (
    id              TEXT PRIMARY KEY,
    publisher       TEXT,
    release_date    TEXT,
    modification_date TEXT,
    title_lang      TEXT,
    title_text      TEXT,
    lead_lang       TEXT,
    lead_text       TEXT,
    content_text    TEXT,
    genres          TEXT,
    keywords        TEXT,
    crawled_at      TEXT
);
"""


def get_db(path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA_SQL)
    return con


# ── Checkpoint helpers ─────────────────────────────────────────────────────────

def load_checkpoint(publisher: str) -> dict:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    p = CHECKPOINT_DIR / f"{publisher}.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"cursor": None, "pages": 0, "oldest_date": None, "newest_date": None}


def save_checkpoint(publisher: str, state: dict) -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    p = CHECKPOINT_DIR / f"{publisher}.json"
    p.write_text(json.dumps(state, indent=2))


# ── Auth + HTTP session ────────────────────────────────────────────────────────

class APISession:
    """Wraps requests.Session with auto token refresh and retry logic."""

    USER_AGENT = (
        "SRGSentimentCrawler/1.0 "
        "(Master Thesis, University of Amsterdam; academic research)"
    )

    def __init__(self, settings: Settings):
        self.settings = settings
        self._auth = OAuthClientCredentials(settings)
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": self.USER_AGENT})
        self._token_expiry = 0.0
        self._token: str | None = None

    def _ensure_token(self):
        if time.time() > self._token_expiry - 60:
            self._token = self._auth.get_token()
            # Tokens typically valid 1h; conservatively refresh every 55 min
            self._token_expiry = time.time() + 3300
        self._session.headers["Authorization"] = f"Bearer {self._token}"

    @retry(
        retry=retry_if_exception_type((requests.Timeout, requests.ConnectionError)),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        stop=stop_after_attempt(6),
        before_sleep=before_sleep_log(log, logging.WARNING),
        reraise=True,
    )
    def get(self, url: str, params: dict) -> requests.Response:
        self._ensure_token()
        resp = self._session.get(url, params=params, timeout=30)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 30))
            log.warning("429 Rate limited — sleeping %ds", retry_after)
            time.sleep(retry_after)
            resp = self._session.get(url, params=params, timeout=30)
        if resp.status_code == 401:
            log.warning("Auth error 401 — refreshing token")
            self._token_expiry = 0
            self._ensure_token()
            resp = self._session.get(url, params=params, timeout=30)
        # 403 handled in crawl loop — just return the response as-is
        if resp.status_code >= 500:
            resp.raise_for_status()  # triggers tenacity retry
        return resp


# ── Article parsing helpers ────────────────────────────────────────────────────

def _pick_lang_text(items: list[dict], preferred: list[str]) -> tuple[str, str]:
    """
    From a list of {language, content} dicts (real API schema), return (lang, text)
    prioritising preferred languages in order.
    Falls back to first non-empty item.
    """
    if not items:
        return "", ""
    # Real API schema: {"content": "...", "language": "de"}
    index = {item.get("language", ""): item.get("content", "") for item in items if isinstance(item, dict)}
    for lang in preferred:
        if lang in index and index[lang]:
            return lang, index[lang]
    for lang, text in index.items():
        if text:
            return lang, text
    return "", ""


def parse_article(raw: dict, preferred_langs: list[str]) -> dict | None:
    """Extract minimal fields from raw API article object."""
    art_id = raw.get("id")
    if not art_id:
        return None

    # publisher is a plain string e.g. "SRF"
    publisher = raw.get("publisher", "")
    if isinstance(publisher, dict):
        publisher = publisher.get("id", "")

    release_date = raw.get("releaseDate", "")
    mod_date = raw.get("modificationDate", "")

    title_list = raw.get("title", []) or []
    lead_list = raw.get("lead", []) or []
    content_obj = raw.get("content", {}) or {}
    # content.text is a list of plain strings
    content_texts = content_obj.get("text", []) if isinstance(content_obj, dict) else []

    title_lang, title_text = _pick_lang_text(title_list, preferred_langs)
    lead_lang, lead_text = _pick_lang_text(lead_list, preferred_langs)

    # content entries are plain strings
    content_joined = " ".join(t for t in content_texts if isinstance(t, str))

    # genres: list of {name: {content, language}, ...} — extract name text
    genres_raw = raw.get("genres", []) or []
    genres = "|".join(
        g.get("name", {}).get("content", "") for g in genres_raw
        if isinstance(g, dict) and g.get("name", {}).get("content")
    )

    # keywords: list of plain strings
    keywords_raw = raw.get("keywords", []) or []
    keywords = "|".join(k for k in keywords_raw if isinstance(k, str))

    return {
        "id": art_id,
        "publisher": publisher,
        "release_date": release_date,
        "modification_date": mod_date,
        "title_lang": title_lang,
        "title_text": title_text,
        "lead_lang": lead_lang,
        "lead_text": lead_text,
        "content_text": content_joined,  # full text — filter/truncate at sentiment stage
        "genres": genres,
        "keywords": keywords,
        "crawled_at": datetime.now(timezone.utc).isoformat(),
    }


# ── Core crawl loop ────────────────────────────────────────────────────────────

def crawl_publisher(
    publisher: str,
    session: APISession,
    con: duckdb.DuckDBPyConnection,
    base_url: str,
    sleep: float = DEFAULT_SLEEP,
    swi_en_only: bool = False,
    resume: bool = True,
    max_pages: int | None = None,
):
    preferred = {
        "SRF": ["de"],
        "RTS": ["fr"],
        "RSI": ["it"],
        "RTR": ["rm", "de"],
        "SWI": ["en"],
    }.get(publisher, ["de", "fr", "it", "en"])

    state = load_checkpoint(publisher) if resume else {
        "cursor": None, "pages": 0,
        "oldest_date": None, "newest_date": None
    }

    articles_url = base_url.rstrip("/") + "/articles"
    page = state["pages"]
    cursor = state["cursor"]
    inserted = 0
    skipped_dup = 0

    log.info("Starting %s | resume_page=%d cursor=%s", publisher, page, cursor)

    while True:
        params: dict = {"limit": LIMIT, "publisher": publisher}
        if cursor:
            params["cursor"] = cursor

        try:
            resp = session.get(articles_url, params=params)
        except Exception as e:
            log.error("Fatal request error on %s page %d: %s", publisher, page, e)
            save_checkpoint(publisher, state)
            break

        if resp.status_code == 403:
            log.warning("403 on %s page %d — waiting 5min and retrying", publisher, page)
            time.sleep(300)
            continue  # retry same page, don't advance cursor
        if resp.status_code != 200:
            log.error("Non-200 %d on %s — stopping", resp.status_code, publisher)
            save_checkpoint(publisher, state)
            break

        data = resp.json()
        results = data.get("results", data.get("data", []))
        next_cursor = data.get("cursor", data.get("next", None))

        if not results:
            log.info("%s: empty results page — archive exhausted.", publisher)
            break

        rows = []
        for raw in results:
            art = parse_article(raw, preferred)
            if art is None:
                continue
            # SWI English filter
            if swi_en_only and publisher == "SWI" and art["title_lang"] != "en":
                continue
            rows.append(art)

        if rows:
            # Batch upsert (INSERT OR IGNORE equivalent in DuckDB)
            try:
                existing_ids = set(
                    r[0] for r in con.execute(
                        "SELECT id FROM articles WHERE id IN (%s)"
                        % ",".join(["?"] * len(rows)),
                        [r["id"] for r in rows],
                    ).fetchall()
                )
            except Exception:
                existing_ids = set()

            new_rows = [r for r in rows if r["id"] not in existing_ids]
            skipped_dup += len(rows) - len(new_rows)

            if new_rows:
                con.executemany(
                    """INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT (id) DO NOTHING""",
                    [
                        (
                            r["id"], r["publisher"], r["release_date"],
                            r["modification_date"], r["title_lang"], r["title_text"],
                            r["lead_lang"], r["lead_text"], r["content_text"],
                            r["genres"], r["keywords"], r["crawled_at"],
                        )
                        for r in new_rows
                    ],
                )
                inserted += len(new_rows)

        # Track date range
        dates = [r["release_date"] for r in rows if r["release_date"]]
        if dates:
            oldest = min(dates)
            newest = max(dates)
            if state["oldest_date"] is None or oldest < state["oldest_date"]:
                state["oldest_date"] = oldest
            if state["newest_date"] is None or newest > state["newest_date"]:
                state["newest_date"] = newest

        page += 1
        state["pages"] = page
        state["cursor"] = next_cursor

        if page % LOG_INTERVAL == 0:
            log.info(
                "%s | page=%d inserted=%d dups=%d oldest=%s newest=%s",
                publisher, page, inserted, skipped_dup,
                state["oldest_date"], state["newest_date"],
            )
            save_checkpoint(publisher, state)

        if not next_cursor:
            log.info("%s: no next cursor — done.", publisher)
            break

        cursor = next_cursor

        if max_pages and page >= max_pages:
            log.info("%s: reached max_pages=%d — stopping.", publisher, max_pages)
            break

        time.sleep(sleep)

    save_checkpoint(publisher, state)
    log.info(
        "%s DONE | pages=%d total_inserted=%d oldest=%s newest=%s",
        publisher, page, inserted, state["oldest_date"], state["newest_date"],
    )


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Crawl SRG SSR Articles")
    parser.add_argument("--publishers", nargs="+", default=["SRF", "RTS", "RSI", "RTR"])
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--swi-en-only", action="store_true")
    parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP)
    parser.add_argument("--max-pages", type=int, default=None)
    args = parser.parse_args()

    settings = Settings()
    session = APISession(settings)
    con = get_db()

    for pub in args.publishers:
        crawl_publisher(
            publisher=pub,
            session=session,
            con=con,
            base_url=settings.base_url,
            sleep=args.sleep,
            swi_en_only=args.swi_en_only,
            resume=args.resume,
            max_pages=args.max_pages,
        )

    con.close()
    log.info("All publishers done.")


if __name__ == "__main__":
    main()