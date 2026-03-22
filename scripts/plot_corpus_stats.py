"""
scripts/plot_corpus_stats.py
----------------------------
Generates two line plots:
  Top:    Yearly raw article counts per publisher (full archive, 2000-2025)
  Bottom: Yearly filtered article counts per publisher (2013-2025)

Output:
    data/output/corpus_stats.png
    data/output/corpus_stats.csv

Usage:
    python scripts/plot_corpus_stats.py
"""

from pathlib import Path
import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

DB_PATH    = Path("data/raw/articles.duckdb")
OUTPUT_DIR = Path("data/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------
con = duckdb.connect(str(DB_PATH), read_only=True)

raw = con.execute("""
    SELECT LEFT(release_date, 4) AS year, publisher, COUNT(*) AS n
    FROM articles
    WHERE release_date >= '2000-01-01'
      AND release_date <= '2025-12-31'
    GROUP BY 1, 2
    ORDER BY 1, 2
""").df()

clean = con.execute("""
    SELECT LEFT(year_month, 4) AS year, publisher, COUNT(*) AS n
    FROM articles_clean
    GROUP BY 1, 2
    ORDER BY 1, 2
""").df()

con.close()

raw["stage"]   = "Raw"
clean["stage"] = "Filtered"

raw["year"]   = raw["year"].astype(int)
clean["year"] = clean["year"].astype(int)

# Save CSV
combined = pd.concat([raw, clean], ignore_index=True)
pivot = combined.pivot_table(
    index=["year", "publisher"], columns="stage", values="n"
).reset_index()
pivot.to_csv(OUTPUT_DIR / "corpus_stats.csv", index=False)
print(pivot.to_string(index=False))

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
PUBLISHERS = ["SRF", "RTS", "RSI"]
COLORS = {"SRF": "#c0392b", "RTS": "#1a6fa3", "RSI": "#1a8a4a"}
MARKERS = {"SRF": "o", "RTS": "s", "RSI": "^"}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=False)
fig.patch.set_facecolor("white")

# ── Top: Raw (full range 2000-2025) ─────────────────────────────────────────
for pub in PUBLISHERS:
    d = raw[raw["publisher"] == pub].sort_values("year")
    ax1.plot(d["year"], d["n"],
             color=COLORS[pub], label=pub,
             marker=MARKERS[pub], markersize=4,
             linewidth=1.8, alpha=0.9)

ax1.axvline(2013, color="#888", linewidth=1, linestyle="--", alpha=0.6)
ax1.text(2013.2, ax1.get_ylim()[1] * 0.95 if ax1.get_ylim()[1] > 0 else 1,
         "Analysis\nstart 2013", fontsize=8, color="#888", va="top")
ax1.set_title("Raw Crawled Articles per Year (full archive)", fontsize=12,
              fontweight="bold", pad=10)
ax1.set_ylabel("Number of articles")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax1.spines[["top", "right"]].set_visible(False)
ax1.yaxis.grid(True, color="#e8e8e8", linewidth=0.7)
ax1.set_axisbelow(True)
ax1.legend(fontsize=10, framealpha=0.7, edgecolor="#cccccc")
ax1.set_xlim(1999.5, 2025.5)

# ── Bottom: Filtered (2013-2025) ─────────────────────────────────────────────
for pub in PUBLISHERS:
    d = clean[clean["publisher"] == pub].sort_values("year")
    ax2.plot(d["year"], d["n"],
             color=COLORS[pub], label=pub,
             marker=MARKERS[pub], markersize=4,
             linewidth=1.8, alpha=0.9)

ax2.set_title("Filtered Articles per Year (2013–2025, ≥200 words, topic keywords)",
              fontsize=12, fontweight="bold", pad=10)
ax2.set_ylabel("Number of articles")
ax2.set_xlabel("Year")
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax2.spines[["top", "right"]].set_visible(False)
ax2.yaxis.grid(True, color="#e8e8e8", linewidth=0.7)
ax2.set_axisbelow(True)
ax2.legend(fontsize=10, framealpha=0.7, edgecolor="#cccccc")
ax2.set_xlim(2012.5, 2025.5)

for ax in [ax1, ax2]:
    ax.set_facecolor("#fafafa")
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout(h_pad=3)
out_path = OUTPUT_DIR / "corpus_stats.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"\n✅ Saved: {out_path}")
plt.show()