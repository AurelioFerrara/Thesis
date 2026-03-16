"""
scripts/sentiment.py
--------------------
Scores articles in articles_clean using a multilingual sentiment model.

Default model: cardiffnlp/twitter-xlm-roberta-base-sentiment
  - Labels: negative / neutral / positive
  - Covers DE, FR, IT, EN, RM (+ many more)
  - ~280MB download, runs CPU or GPU

Writes to: articles_sentiment table in DuckDB

Usage:
    python scripts/sentiment.py
    python scripts/sentiment.py --model cardiffnlp/twitter-xlm-roberta-base-sentiment
    python scripts/sentiment.py --batch-size 64 --device cuda
    python scripts/sentiment.py --resume  # skip already-scored
"""

import argparse
import logging
import sys
from pathlib import Path

import duckdb
import torch
from transformers import pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH = Path("data/raw/articles.duckdb")
DEFAULT_MODEL = "clapAI/mmBERT-small-multilingual-sentiment"

# Lighter alternative if memory is tight:
# DEFAULT_MODEL = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"

CREATE_SENTIMENT_TABLE = """
CREATE TABLE IF NOT EXISTS articles_sentiment (
    id          TEXT PRIMARY KEY,
    sentiment   TEXT,        -- negative / neutral / positive
    score_neg   FLOAT,
    score_neu   FLOAT,
    score_pos   FLOAT,
    compound    FLOAT        -- score_pos - score_neg  (range -1 to +1)
);
"""

LABEL_MAP = {
    # cardiffnlp model labels
    "negative": "negative", "neg": "negative", "NEG": "negative",
    "neutral":  "neutral",  "neu": "neutral",  "NEU": "neutral",
    "positive": "positive", "pos": "positive", "POS": "positive",
    # distilbert model labels
    "Negative": "negative", "Neutral": "neutral", "Positive": "positive",
}


def normalise_scores(raw_scores: list[dict]) -> dict:
    """Convert raw [{label, score}] list to {neg, neu, pos} floats."""
    out = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
    for item in raw_scores:
        label = LABEL_MAP.get(item["label"], item["label"].lower())
        if label in out:
            out[label] = item["score"]
    return out


def score_articles(
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
    device: str = "auto",
    resume: bool = True,
):
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    log.info("Using device: %s", device)

    log.info("Loading model: %s", model_name)
    classifier = pipeline(
        "text-classification",
        model=model_name,
        top_k=None,           # return all label scores
        device=0 if device == "cuda" else ("mps" if device == "mps" else -1),
        truncation=True,
        max_length=512,
        use_fast=False,       # avoids tokenizer bug on transformers>=4.40 / Python 3.13
    )

    con = duckdb.connect(str(DB_PATH))
    con.execute(CREATE_SENTIMENT_TABLE)

    if resume:
        rows = con.execute("""
            SELECT ac.id, ac.text_for_sentiment
            FROM articles_clean ac
            LEFT JOIN articles_sentiment s ON ac.id = s.id
            WHERE s.id IS NULL
              AND ac.text_for_sentiment IS NOT NULL
              AND LENGTH(ac.text_for_sentiment) > 10
        """).fetchall()
    else:
        rows = con.execute("""
            SELECT id, text_for_sentiment
            FROM articles_clean
            WHERE text_for_sentiment IS NOT NULL
              AND LENGTH(text_for_sentiment) > 10
        """).fetchall()

    log.info("Scoring %d articles...", len(rows))

    def chunked(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i : i + n]

    total = 0
    for batch in chunked(rows, batch_size):
        ids = [r[0] for r in batch]
        texts = [r[1] for r in batch]

        try:
            results = classifier(texts)
        except Exception as e:
            log.warning("Batch failed (%s), scoring individually...", e)
            results = []
            for t in texts:
                try:
                    results.append(classifier([t])[0])
                except Exception:
                    results.append([{"label": "neutral", "score": 1.0}])

        records = []
        for art_id, raw_scores in zip(ids, results):
            scores = normalise_scores(raw_scores)
            top_label = max(scores, key=scores.get)
            compound = scores["positive"] - scores["negative"]
            records.append((
                art_id, top_label,
                scores["negative"], scores["neutral"], scores["positive"],
                compound,
            ))

        con.executemany(
            "INSERT INTO articles_sentiment VALUES (?,?,?,?,?,?) ON CONFLICT (id) DO NOTHING",
            records,
        )
        total += len(records)

        if total % 5000 == 0:
            log.info("  Scored %d articles...", total)

    con.close()
    log.info("Sentiment scoring complete. Total scored: %d", total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    args = parser.parse_args()

    score_articles(
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()