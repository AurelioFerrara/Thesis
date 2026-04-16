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

DB_PATH       = Path("data/raw/articles.duckdb")
DEFAULT_START = "2013-01-01"
DEFAULT_END   = "2025-12-31"
OUTPUT_TABLE  = "articles_clean_new"


# Hard news genre whitelist per publisher

SRF_INCLUDE_PREFIXES = [
    "News",                        # all News/* → politics, Switzerland, international, economy
    "Wissen",                      # science & health
    "Kassensturz",                 # consumer affairs
    "Hallo SRF",                   # institutional/media news
]
SRF_EXCLUDE_PREFIXES = [
    "Sport",                       # all sport
    "Kultur|Film",                 # film/series entertainment
    "Kultur|Musik",                # music entertainment
    "Kultur|Kunst",                # visual arts (soft)
    "Glanz & Gloria",              # celebrity
    "Meteo",                       # weather
    "Radio SRF",                   # radio programme listings
]

# RTS: hierarchical e.g. "RTS Info|Monde|...", "RTS Sport|Football|..."
RTS_INCLUDE_PREFIXES = [
    "RTS Info|Monde",              # international news
    "RTS Info|Suisse",             # Swiss news
    "RTS Info|Economie",           # economics
    "RTS Info|Régions",            # regional news
    "RTS Info|Sciences",           # science & tech
    "RTS Info|Environnement",      # environment
    "RTS Info|Santé",              # health
    "RTS Info|Société",            # society
    "RTS Info|Dossiers",           # editorial dossiers (politics, elections etc.)
    "RTS Info|Dialogue",           # in-depth dialogue
    "Économie et finances",        # economy taxonomy
    "Politique",                   # politics taxonomy
    "Conflit",                     # conflict/war
    "Criminalité",                 # crime/justice
    "Santé",                       # health taxonomy
    "Environnement",               # environment taxonomy
    "Social",                      # social affairs
    "Société",                     # society taxonomy
    "Science et technologie",      # science taxonomy
    "Désastres",                   # disasters
]
RTS_EXCLUDE_PREFIXES = [
    "RTS Sport",                   # all sport
    "RTS Info|Culture",            # culture/arts (soft entertainment)
    "RTS Fiction",                 # fiction/entertainment
    "RTS Découverte",              # educational/discovery (not news)
    "RTS Météo",                   # weather
    "RTS Religion",                # religion
    "RTS Archives",                # archive programmes
    "Sport|",                      # sport taxonomy
    "Gens animaux insolite",       # celebrity/human interest
    "Vie quotidienne",             # lifestyle
    "Arts, culture",               # arts & entertainment
]

# RSI: simple single-level genres e.g. "Mondo", "Economia e Finanza", "Calcio"
RSI_INCLUDE = {
    "Ticino e Grigioni",           # regional news (politics, society, economy)
    "Mondo",                       # international news
    "Svizzera",                    # Swiss news
    "Economia e Finanza",          # economics
    "Cronaca",                     # current affairs / crime
    "Scienza e Tecnologia",        # science & technology
    "Tech&Scienza",                # science & technology
    "Consumi",                     # consumer affairs
    "Speciali",                    # special reports
    "Oltre la News",               # in-depth news
    "Dialogo",                     # dialogue / in-depth
    "Ambiente",                    # environment
    "Salute",                      # health
    "Società",                     # society
    "Politica",                    # politics
    "Notizie",                     # news
    "Attualità",                   # current affairs
    "Info",                        # news/info
    "Dossier",                     # editorial dossier
    "Le nostre inchieste",         # investigative journalism
    "Inchieste andate in onda",    # broadcast investigations
    "Inchieste in corso",          # ongoing investigations
    "Reportage",                   # reportage
    "Patti chiari",                # consumer affairs programme
    "Accadde oggi",                # history/current events
    "Storia",                      # history
    "Filosofia e Religioni",       # culture/society
    "Storia dell'economia",        # economic history
    "Ucraina",                     # Ukraine war coverage
}
RSI_EXCLUDE = {
    "Calcio", "Hockey", "Tennis", "Ciclismo", "Motori", "Basket",
    "Sport invernali", "Sci alpino", "Atletica", "Altri sport", "Nuoto",
    "Sport", "Parigi 2024", "Tokyo 2020", "Beijing 2022",
    "Milano Cortina 2026", "UEFA EURO 2024", "UEFA Euro 2020",
    "UEFA EURO 2025", "Qatar 2022", "Paralimpiadi", "Paralimpiadi 2022",
    "Paralimpiadi Milano Cortina 2026",
    "Cultura e spettacoli", "Cinema", "Musica", "Arte", "Libri",
    "Letteratura", "Arte e Spettacoli", "Cultura", "Concerti",
    "People", "Voceanimale", "Natura e Animali",
    "Spam", "Play Top",
}



# Bieri (2025) keyword filter — Table 1

GENRE_TERMS = {
    "SRF": ["Wirtschaft", "News", "Nachrichten", "Schweiz", "Ausland",
            "Schwerpunkt", "Meinung", "International", "Region",
            "Analyse", "Politik"],
    "RTS": ["Economie", "Actu", "Suisse", "Monde", "Focus", "Opinion",
            "International", "Régio", "Regio", "Analyse", "Politique"],
    "RSI": ["Economia", "Notizie", "Svizzera", "Estero", "Focus",
            "Opinione", "Internazionale", "Regione", "Analisi", "Politica"],
}


def content_matches(genres: str, title: str, lead: str,
                    content: str, publisher: str) -> bool:
    """Return True if any Bieri (2025) keyword appears in the combined text."""
    terms = GENRE_TERMS.get(publisher, [])
    combined = " ".join([
        genres or "", title or "", lead or "", content or ""
    ]).lower()
    return any(t.lower() in combined for t in terms)


def genre_is_hard_news(genres: str, publisher: str) -> bool:
    """
    Return True if the article's genre field matches the hard news whitelist
    for this publisher, following Udris et al. (2020):
    hard news = politics, economy, science/health, society
    soft news excluded = sport, entertainment, celebrity, weather
    """
    if not genres:
        return False
    g = genres.strip()

    if publisher == "SRF":
        # Check exclusions first
        for excl in SRF_EXCLUDE_PREFIXES:
            if g.startswith(excl):
                return False
        # Then check inclusions
        for incl in SRF_INCLUDE_PREFIXES:
            if g.startswith(incl):
                return True
        return False

    elif publisher == "RTS":
        # Check exclusions first
        for excl in RTS_EXCLUDE_PREFIXES:
            if g.startswith(excl):
                return False
        # Then check inclusions
        for incl in RTS_INCLUDE_PREFIXES:
            if g.startswith(incl):
                return True
        return False

    elif publisher == "RSI":
        # RSI genres are simple single tokens — exact match
        # The genre field may contain just one value
        if g in RSI_EXCLUDE:
            return False
        if g in RSI_INCLUDE:
            return True
        # For RSI, many genre strings are programme names etc.
        # Default to False for unknown genres (conservative)
        return False

    return False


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


CREATE_CLEAN_TABLE = f"""
CREATE TABLE IF NOT EXISTS {OUTPUT_TABLE} (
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


def transform(use_langdetect: bool = True,
              start_date: str = DEFAULT_START,
              end_date: str = DEFAULT_END):
    con = duckdb.connect(str(DB_PATH))
    con.execute(CREATE_CLEAN_TABLE)

    rows = con.execute(f"""
        SELECT a.id, a.publisher, a.release_date,
               a.title_lang, a.title_text,
               a.lead_lang,  a.lead_text,
               a.content_text, a.genres
        FROM articles a
        LEFT JOIN {OUTPUT_TABLE} ac ON a.id = ac.id
        WHERE ac.id IS NULL
          AND a.release_date >= ?
          AND a.release_date <= ?
        ORDER BY a.release_date
    """, [start_date, end_date + "T23:59:59Z"]).fetchall()

    log.info("Candidate articles: %d (%s to %s)", len(rows), start_date, end_date)

    inserted      = 0
    skipped_genre = 0
    skipped_bieri = 0
    skipped_words = 0
    batch         = []

    for i, row in enumerate(rows):
        (art_id, publisher, release_date,
         title_lang, title_text,
         lead_lang,  lead_text,
         content_text, genres) = row

        # Filter 1: hard news genre (genre field only, per Udris et al. 2020)
        if not genre_is_hard_news(genres, publisher):
            skipped_genre += 1
            continue

        # Filter 2: Bieri (2025) keyword filter
        if not content_matches(genres, title_text, lead_text,
                               content_text, publisher):
            skipped_bieri += 1
            continue

        # Filter 3: minimum word count (per Shapiro et al. 2022)
        wc = word_count(content_text)
        if wc < 200:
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
                f"INSERT INTO {OUTPUT_TABLE} VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT (id) DO NOTHING",
                batch,
            )
            log.info("  Flushed %d | kept=%d skipped_genre=%d skipped_bieri=%d skipped_words=%d",
                     i + 1, inserted, skipped_genre, skipped_bieri, skipped_words)
            batch.clear()

    if batch:
        con.executemany(
            f"INSERT INTO {OUTPUT_TABLE} VALUES (?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT (id) DO NOTHING",
            batch,
        )

    con.close()
    log.info("Done. kept=%d | skipped_genre=%d | skipped_bieri=%d | skipped_words=%d",
             inserted, skipped_genre, skipped_bieri, skipped_words)

    # Summary
    con = duckdb.connect(str(DB_PATH), read_only=True)

    print("\n=== Articles kept per publisher × year ===")
    print(con.execute(f"""
        PIVOT (
            SELECT publisher, LEFT(year_month, 4) AS year, COUNT(*) AS n
            FROM {OUTPUT_TABLE} GROUP BY 1, 2
        )
        ON publisher USING SUM(n)
        GROUP BY year ORDER BY year
    """).df().to_string(index=False))

    print("\n=== Word count stats (kept articles) ===")
    print(con.execute(f"""
        SELECT publisher,
               MIN(word_count)                                   AS min,
               CAST(AVG(word_count) AS INTEGER)                  AS avg,
               CAST(PERCENTILE_CONT(0.5) WITHIN GROUP
                   (ORDER BY word_count) AS INTEGER)             AS median,
               MAX(word_count)                                   AS max
        FROM {OUTPUT_TABLE} GROUP BY publisher ORDER BY publisher
    """).df().to_string(index=False))

    con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-langdetect", dest="langdetect",
                        action="store_false", default=True)
    parser.add_argument("--start-date", default=DEFAULT_START)
    parser.add_argument("--end-date", default=DEFAULT_END)
    args = parser.parse_args()
    transform(use_langdetect=args.langdetect,
              start_date=args.start_date,
              end_date=args.end_date)


if __name__ == "__main__":
    main()
