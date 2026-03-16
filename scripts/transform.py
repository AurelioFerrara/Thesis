"""
scripts/transform.py
--------------------
Reads raw articles from DuckDB and produces a cleaned, filtered table
ready for sentiment scoring.

Filters applied:
  1. Genre must match relevant categories (per publisher language)
  2. content_text must have >= 200 words
  3. release_date >= 2013-01-01 (common reliable coverage across all publishers)

Adds:
  - detected_lang     (from langdetect on title+lead)
  - text_for_sentiment (title + lead + content intro)
  - year_month        (YYYY-MM derived from release_date)
  - word_count        (word count of content_text)

Usage:
    python scripts/transform.py
    python scripts/transform.py --no-langdetect
    python scripts/transform.py --start-date 2010-01-01
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import duckdb

try:
    from langdetect import detect, LangDetectException
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False
    print("WARNING: langdetect not installed. pip install langdetect --break-system-packages")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH = Path("data/raw/articles.duckdb")

# ---------------------------------------------------------------------------
# Genre filter terms per publisher language
# Each term is checked as a case-insensitive substring of the genres field.
# ---------------------------------------------------------------------------
GENRE_TERMS = {
    "SRF": [                        # German
        "Wirtschaft", "News", "Nachrichten", "Schweiz", "Ausland",
        "Schwerpunkt", "Meinung", "International", "Region", "Analyse", "Politik",
    ],
    "RTS": [                        # French
        "Economie", "Actu", "Suisse", "Monde", "Focus", "Opinion",
        "International", "Régio", "Regio", "Analyse", "Politique",
    ],
    "RSI": [                        # Italian
        "Economia", "Notizie", "Svizzera", "Estero", "Focus", "Opinione",
        "Internazionale", "Regione", "Analisi", "Politica",
    ],
}

MIN_WORDS     = 200
DEFAULT_START = "2013-01-01"
DEFAULT_END   = "2025-12-31"

CREATE_CLEAN_TABLE = """
CREATE TABLE IF NOT EXISTS articles_clean (
    id                  TEXT PRIMARY KEY,
    publisher           TEXT,
    year_month          TEXT,
    release_date        TEXT,
    title_lang          TEXT,
    lead_lang           TEXT,
    detected_lang       TEXT,
    word_count          INTEGER,
    text_for_sentiment  TEXT
);
"""


def content_matches(genres: str, title: str, lead: str,
                    content: str, publisher: str) -> bool:
    """Return True if any genre term appears in genres, title, lead, or content."""
    terms = GENRE_TERMS.get(publisher, [])
    combined = " ".join([
        genres  or "",
        title   or "",
        lead    or "",
        content or "",
    ]).lower()
    return any(t.lower() in combined for t in terms)


def word_count(text: str) -> int:
    return len(text.split()) if text else 0


def extract_year_month(date_str: str) -> str:
    if not date_str:
        return "unknown"
    m = re.match(r"(\d{4}-\d{2})", date_str)
    return m.group(1) if m else "unknown"


def build_sentiment_text(title: str, lead: str, content: str,
                         max_chars: int = 2000) -> str:
    parts = [title or "", lead or "", content or ""]
    combined = " ".join(p.strip() for p in parts if p.strip())
    combined = re.sub(r"<[^>]+>", " ", combined)
    combined = re.sub(r"\s+", " ", combined)
    return combined[:max_chars]


def detect_lang(text: str) -> str:
    if not HAS_LANGDETECT or not text or len(text) < 20:
        return "?"
    try:
        return detect(text)
    except LangDetectException:
        return "?"


def transform(use_langdetect: bool = True,
              start_date: str = DEFAULT_START,
              end_date: str = DEFAULT_END):
    con = duckdb.connect(str(DB_PATH))
    con.execute(CREATE_CLEAN_TABLE)

    rows = con.execute("""
        SELECT a.id, a.publisher, a.release_date,
               a.title_lang, a.title_text,
               a.lead_lang,  a.lead_text,
               a.content_text, a.genres
        FROM articles a
        LEFT JOIN articles_clean ac ON a.id = ac.id
        WHERE ac.id IS NULL
          AND a.release_date >= ?
          AND a.release_date <= ?
        ORDER BY a.release_date
    """, [start_date, end_date + "T23:59:59Z"]).fetchall()

    log.info("Candidate articles: %d (%s to %s)", len(rows), start_date, end_date)

    inserted      = 0
    skipped_genre = 0
    skipped_words = 0
    batch         = []

    for i, row in enumerate(rows):
        (art_id, publisher, release_date,
         title_lang, title_text,
         lead_lang,  lead_text,
         content_text, genres) = row

        # Filter 1: topic match (genre field OR article text)
        if not content_matches(genres, title_text, lead_text, content_text, publisher):
            skipped_genre += 1
            continue

        # Filter 2: word count
        wc = word_count(content_text)
        if wc < MIN_WORDS:
            skipped_words += 1
            continue

        year_month = extract_year_month(release_date)
        text = build_sentiment_text(title_text, lead_text, content_text)

        detected = "?"
        if use_langdetect and HAS_LANGDETECT:
            detected = detect_lang(text)

        batch.append((
            art_id, publisher, year_month, release_date,
            title_lang or "?", lead_lang or "?",
            detected, wc, text,
        ))
        inserted += 1

        if len(batch) >= 5000:
            con.executemany(
                "INSERT INTO articles_clean VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT (id) DO NOTHING",
                batch,
            )
            log.info("  Flushed %d | kept=%d skipped_genre=%d skipped_words=%d",
                     i + 1, inserted, skipped_genre, skipped_words)
            batch.clear()

    if batch:
        con.executemany(
            "INSERT INTO articles_clean VALUES (?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT (id) DO NOTHING",
            batch,
        )

    con.close()
    log.info("Done. kept=%d | skipped_genre=%d | skipped_words=%d",
             inserted, skipped_genre, skipped_words)

    # Summary
    con = duckdb.connect(str(DB_PATH), read_only=True)

    print("\n=== Articles kept per publisher × year ===")
    print(con.execute("""
        PIVOT (
            SELECT publisher, LEFT(year_month, 4) AS year, COUNT(*) AS n
            FROM articles_clean GROUP BY 1, 2
        )
        ON publisher USING SUM(n)
        GROUP BY year ORDER BY year
    """).df().to_string(index=False))

    print("\n=== Word count stats (kept articles) ===")
    print(con.execute("""
        SELECT publisher,
               MIN(word_count)                                   AS min,
               CAST(AVG(word_count) AS INTEGER)                  AS avg,
               CAST(PERCENTILE_CONT(0.5) WITHIN GROUP
                   (ORDER BY word_count) AS INTEGER)             AS median,
               MAX(word_count)                                   AS max
        FROM articles_clean GROUP BY publisher ORDER BY publisher
    """).df().to_string(index=False))

    print("\n=== Language distribution ===")
    print(con.execute("""
        SELECT publisher, detected_lang, COUNT(*) AS n
        FROM articles_clean GROUP BY 1, 2 ORDER BY 1, 3 DESC
    """).df().to_string(index=False))

    con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-langdetect", dest="langdetect",
                        action="store_false", default=True)
    parser.add_argument("--start-date", default=DEFAULT_START,
                        help="Earliest release_date (default: 2013-01-01)")
    parser.add_argument("--end-date", default=DEFAULT_END,
                        help="Latest release_date (default: 2025-12-31)")
    args = parser.parse_args()
    transform(use_langdetect=args.langdetect,
              start_date=args.start_date,
              end_date=args.end_date)


if __name__ == "__main__":
    main()