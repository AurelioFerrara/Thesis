"""
scripts/aggregate.py
--------------------
Joins articles_clean + articles_sentiment and produces monthly sentiment
aggregates per publisher and combined across all publishers.

Output columns:
    year_month       -- YYYY-MM
    publisher        -- SRF / RTS / RSI / ALL
    article_count    -- number of scored articles in that month
    avg_compound     -- mean of (score_pos - score_neg) per article
    compound_stdev   -- standard deviation of compound scores
    pct_positive     -- % articles with top label = positive
    pct_neutral      -- % articles with top label = neutral
    pct_negative     -- % articles with top label = negative
    compound_zscore  -- avg_compound standardised within each publisher
                        (zero mean, unit variance over 2013-2025)
                        Use this column as input to your forecasting model.

Output files:
    data/output/monthly_sentiment.parquet
    data/output/monthly_sentiment.csv

Usage:
    python scripts/aggregate.py
    python scripts/aggregate.py --out-dir data/output
"""

import argparse
import logging
from pathlib import Path

import duckdb
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH    = Path("data/raw/articles.duckdb")
OUTPUT_DIR = Path("data/output")

# ---------------------------------------------------------------------------
# Per-publisher aggregation
# ---------------------------------------------------------------------------
PER_PUB_QUERY = """
WITH scored AS (
    SELECT
        ac.year_month,
        ac.publisher,
        s.sentiment,
        s.compound
    FROM articles_clean ac
    JOIN articles_sentiment s ON ac.id = s.id
    WHERE ac.year_month != 'unknown'
)
SELECT
    year_month,
    publisher,
    COUNT(*)                                                                    AS article_count,
    ROUND(AVG(compound), 4)                                                     AS avg_compound,
    ROUND(STDDEV(compound), 4)                                                  AS compound_stdev,
    ROUND(100.0 * SUM(CASE WHEN sentiment='positive' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_positive,
    ROUND(100.0 * SUM(CASE WHEN sentiment='neutral'  THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_neutral,
    ROUND(100.0 * SUM(CASE WHEN sentiment='negative' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_negative
FROM scored
GROUP BY year_month, publisher
ORDER BY publisher, year_month
"""

# ---------------------------------------------------------------------------
# Combined across all publishers (weighted by article count)
# ---------------------------------------------------------------------------
ALL_QUERY = """
WITH scored AS (
    SELECT
        ac.year_month,
        s.sentiment,
        s.compound
    FROM articles_clean ac
    JOIN articles_sentiment s ON ac.id = s.id
    WHERE ac.year_month != 'unknown'
)
SELECT
    year_month,
    'ALL'                                                                       AS publisher,
    COUNT(*)                                                                    AS article_count,
    ROUND(AVG(compound), 4)                                                     AS avg_compound,
    ROUND(STDDEV(compound), 4)                                                  AS compound_stdev,
    ROUND(100.0 * SUM(CASE WHEN sentiment='positive' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_positive,
    ROUND(100.0 * SUM(CASE WHEN sentiment='neutral'  THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_neutral,
    ROUND(100.0 * SUM(CASE WHEN sentiment='negative' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_negative
FROM scored
GROUP BY year_month
ORDER BY year_month
"""


def add_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add compound_zscore column: avg_compound standardised within each publisher.
    Z = (x - mean) / std  computed over the full time series per publisher.
    This removes level differences between publishers and makes the series
    directly comparable and suitable as model input.
    """
    df = df.copy()
    df["compound_zscore"] = (
        df.groupby("publisher")["avg_compound"]
        .transform(lambda x: (x - x.mean()) / x.std(ddof=1))
        .round(4)
    )
    return df


def aggregate(out_dir: Path = OUTPUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(DB_PATH), read_only=True)

    log.info("Running per-publisher aggregation...")
    per_pub = con.execute(PER_PUB_QUERY).df()

    log.info("Running ALL-publishers aggregation...")
    all_pub = con.execute(ALL_QUERY).df()

    con.close()

    # Combine and sort
    combined = pd.concat([per_pub, all_pub], ignore_index=True)
    combined = combined.sort_values(["year_month", "publisher"]).reset_index(drop=True)

    # Z-score normalisation per publisher (including ALL)
    combined = add_zscore(combined)

    # Save
    parquet_path = out_dir / "monthly_sentiment.parquet"
    csv_path     = out_dir / "monthly_sentiment.csv"
    combined.to_parquet(parquet_path, index=False)
    combined.to_csv(csv_path, index=False)

    log.info("Saved: %s  (%d rows)", parquet_path, len(combined))
    log.info("Saved: %s", csv_path)

    # Summary
    print("\n=== Sample output (SRF, first 6 months) ===")
    print(combined[combined.publisher == "SRF"].head(6).to_string(index=False))

    print("\n=== Z-score stats per publisher (should be ~mean=0, std=1) ===")
    print(
        combined.groupby("publisher")["compound_zscore"]
        .agg(mean="mean", std="std", min="min", max="max")
        .round(3)
        .to_string()
    )

    print("\n=== Coverage by year (ALL publishers combined) ===")
    summary = (
        combined[combined.publisher == "ALL"]
        .assign(year=lambda df: df.year_month.str[:4])
        .groupby("year")
        .agg(months=("year_month", "count"), total_articles=("article_count", "sum"))
        .reset_index()
    )
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()
    aggregate(Path(args.out_dir))


if __name__ == "__main__":
    main()