"""
scripts/smoke_test.py
---------------------
End-to-end pipeline test using only ~5 pages per publisher (~50 articles).
Verifies: auth → crawl → DuckDB insert → transform → sentiment → aggregate.

Run this BEFORE the full overnight crawl to catch issues early.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --pages 3 --publishers SRF
"""

import argparse
import sys
import time
import logging
from pathlib import Path

# ── Use a SEPARATE test DB so we don't pollute real data ──────────────────────
TEST_DB = Path("data/smoke_test.duckdb")
TEST_OUTPUT = Path("data/smoke_output")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def step1_auth(settings):
    """Verify token fetch works."""
    print("\n[1/5] Auth check...")
    from srgssr_articles.auth import OAuthClientCredentials
    token = OAuthClientCredentials(settings).get_token()
    assert token and len(token) > 10, "Token looks empty!"
    print(f"  ✅ Got token: {token[:20]}...")
    return token


def step2_raw_request(settings, token):
    """Verify raw GET /articles returns 200 + parseable JSON."""
    print("\n[2/5] Raw API request check...")
    import requests
    url = settings.base_url.rstrip("/") + "/articles"
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}"},
        params={"limit": 1, "publisher": "SRF"},
        timeout=30,
    )
    print(f"  Status: {resp.status_code}")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text[:200]}"
    data = resp.json()
    results = data.get("results", data.get("data", []))
    print(f"  ✅ Got {len(results)} article(s), cursor present: {'cursor' in data}")
    print(f"  First article keys: {list(results[0].keys()) if results else 'none'}")
    return data


def step3_mini_crawl(settings, publishers, pages):
    """Run crawl.py with max_pages limit into test DB."""
    print(f"\n[3/5] Mini crawl ({pages} pages × {publishers})...")

    # Monkey-patch DB_PATH in crawl module to use test DB
    import importlib
    import crawl as crawl_mod
    original_db = crawl_mod.DB_PATH
    original_ckpt = crawl_mod.CHECKPOINT_DIR
    crawl_mod.DB_PATH = TEST_DB
    crawl_mod.CHECKPOINT_DIR = Path("data/smoke_checkpoints")

    con = crawl_mod.get_db(TEST_DB)
    session = crawl_mod.APISession(settings)

    for pub in publishers:
        crawl_mod.crawl_publisher(
            publisher=pub,
            session=session,
            con=con,
            base_url=settings.base_url,
            sleep=0.3,       # faster for smoke test
            resume=False,    # always fresh
            max_pages=pages,
        )

    # Check what we got
    counts = con.execute("SELECT publisher, COUNT(*) AS n FROM articles GROUP BY 1").fetchall()
    print(f"  Inserted rows: {counts}")
    assert sum(c[1] for c in counts) > 0, "No articles inserted!"

    sample = con.execute(
        "SELECT id, publisher, release_date, title_text FROM articles LIMIT 3"
    ).fetchall()
    for row in sample:
        print(f"  Sample: {row[0][:20]}... | {row[1]} | {row[2][:10]} | {row[3][:50]}")

    con.close()

    # Restore
    crawl_mod.DB_PATH = original_db
    crawl_mod.CHECKPOINT_DIR = original_ckpt
    print("  ✅ Mini crawl OK")


def step4_mini_transform():
    """Run transform on test DB."""
    print("\n[4/5] Transform check...")
    import transform as transform_mod
    original_db = transform_mod.DB_PATH
    transform_mod.DB_PATH = TEST_DB

    transform_mod.transform(use_langdetect=False)  # skip langdetect for speed

    import duckdb
    con = duckdb.connect(str(TEST_DB))
    n = con.execute("SELECT COUNT(*) FROM articles_clean").fetchone()[0]
    sample = con.execute(
        "SELECT id, year_month, text_for_sentiment FROM articles_clean LIMIT 2"
    ).fetchall()
    con.close()

    print(f"  articles_clean rows: {n}")
    for row in sample:
        print(f"  {row[0][:20]}... | {row[1]} | text: {row[2][:60]}")
    assert n > 0, "Transform produced no rows!"
    print("  ✅ Transform OK")

    transform_mod.DB_PATH = original_db


def step5_mini_sentiment(device="cpu", model="cardiffnlp/twitter-xlm-roberta-base-sentiment"):
    """Score the small test batch and check output."""
    print("\n[5/5] Sentiment check...")
    import sentiment as sent_mod
    original_db = sent_mod.DB_PATH
    sent_mod.DB_PATH = TEST_DB

    sent_mod.score_articles(
        model_name=model,
        batch_size=16,
        device=device,
        resume=False,
    )

    import duckdb
    con = duckdb.connect(str(TEST_DB))
    n = con.execute("SELECT COUNT(*) FROM articles_sentiment").fetchone()[0]
    dist = con.execute(
        "SELECT sentiment, COUNT(*) FROM articles_sentiment GROUP BY 1"
    ).fetchall()
    avg = con.execute("SELECT AVG(compound) FROM articles_sentiment").fetchone()[0]
    con.close()

    print(f"  Scored rows: {n}")
    print(f"  Label distribution: {dict(dist)}")
    print(f"  Avg compound score: {avg:.4f}")
    assert n > 0, "No sentiment rows produced!"
    print("  ✅ Sentiment OK")

    sent_mod.DB_PATH = original_db


def step6_mini_aggregate():
    """Run aggregation on test data."""
    print("\n[6/6] Aggregate check...")
    import aggregate as agg_mod
    import duckdb

    original_db = agg_mod.DB_PATH
    agg_mod.DB_PATH = TEST_DB
    TEST_OUTPUT.mkdir(parents=True, exist_ok=True)
    agg_mod.aggregate(TEST_OUTPUT)

    out = TEST_OUTPUT / "monthly_sentiment.parquet"
    assert out.exists(), "Output parquet not created!"
    import pandas as pd
    df = pd.read_parquet(out)
    print(f"  Output rows: {len(df)}")
    print(df.head(10).to_string(index=False))
    print("  ✅ Aggregate OK")

    agg_mod.DB_PATH = original_db


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=5, help="Pages per publisher (default 5 = ~50 articles)")
    parser.add_argument("--publishers", nargs="+", default=["SRF", "RTS"])
    parser.add_argument("--skip-sentiment", action="store_true", help="Skip model download (test crawl+transform only)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--model", default="clapAI/mmBERT-small-multilingual-sentiment")
    args = parser.parse_args()

    from srgssr_articles.settings import Settings
    settings = Settings()

    print("=" * 60)
    print("SRG SSR Pipeline Smoke Test")
    print(f"Publishers: {args.publishers}  Pages: {args.pages}")
    print("=" * 60)

    try:
        token = step1_auth(settings)
        step2_raw_request(settings, token)
        step3_mini_crawl(settings, args.publishers, args.pages)
        step4_mini_transform()
        if not args.skip_sentiment:
            step5_mini_sentiment(device=args.device, model=args.model)
            step6_mini_aggregate()
        else:
            print("\n[5-6/6] Skipped (--skip-sentiment)")

        print("\n" + "=" * 60)
        print("✅ ALL CHECKS PASSED — pipeline is working end-to-end")
        print(f"   Test DB: {TEST_DB}")
        print(f"   Test output: {TEST_OUTPUT}/monthly_sentiment.parquet")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ SMOKE TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    finally:
        # Cleanup test artifacts
        import shutil
        shutil.rmtree("data/smoke_checkpoints", ignore_errors=True)


if __name__ == "__main__":
    main()