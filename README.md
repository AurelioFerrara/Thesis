# Interpretable Multimodal Forecasting Under Data Scarcity: Evidence from Swiss Retail Demand

**Author**: Aurelio Ferrara (student ID 16253124)
**Supervisor**: Satchit Chatterji, University of Amsterdam (`s.chatterji@uva.nl`)
**Program**: MSc Information Studies (Data Science), Faculty of Science, University of Amsterdam
**Submitted**: 15 June 2026
**Thesis document**: `Master Thesis Draft June - Aurelio Ferrrara.pdf` (repository root — not under a `thesis/` subdirectory). This file is present in the local working tree but is **not tracked by git** (`git ls-files` does not list it); it is not guaranteed to be present after a fresh clone unless it is added to version control. See [§13](#13-known-limitations--missing-reproducibility-steps).

This repository contains the data-processing, modeling, and analysis code for the
thesis above. The thesis evaluates whether learned multimodal forecasting models
(LightGBM, MLP, LSTM, Temporal Fusion Transformer, and a Mamba-inspired gated
sequence model) improve six-month-ahead forecasts of the monthly **Swiss Retail
Trade Turnover Index (SRTTI)** — real, calendar-adjusted, fuel sales excluded — over
parsimonious baselines (Seasonal Naïve, SARIMA), under a low-frequency,
small-sample, rolling-origin evaluation design. Four modality sets are compared:
structural macroeconomic indicators only, structural + Google Trends (behavioral),
structural + SRG SSR news sentiment (informational), and the full multimodal set.
Three post-hoc interpretability methods — SHAP attribution, modality ablation, and
Grouped Permutation Importance (GPI) — are used to examine which feature groups the
fitted models attribute predictions to, whether modalities incrementally improve
out-of-sample accuracy, and whether fitted models rely on a feature group once it is
present. This README documents how to reproduce the dataset construction, model
training, evaluation, and every table/figure used in the thesis, to the extent the
repository currently supports it; gaps are listed explicitly in
[§13 Known limitations](#13-known-limitations--missing-reproducibility-steps).

This README was produced from a systematic inventory of the repository
(`REPO_INVENTORY.md`, included alongside this file). Every command, path, and
generator reference below was verified against that inventory; nothing here is
inferred from filenames alone.

---

## 1. Overview

See above. Research questions, full methodology, results, and discussion are in the
thesis PDF; this README does not restate or interpret results — see the thesis for
findings. The GitHub repository URL stated on page 2 of the thesis is
`https://github.com/AurelioFerrara/Thesis`, which matches this repository's `origin` remote.

---

## 2. Quickstart

A lightweight pytest suite exists for the SRG SSR API client under `tests/`.
Normal tests are offline and pass with `pytest -q`. Live SRG SSR API tests are
marked separately, skipped by default, and require credentials plus
`pytest -q --run-live`.

This pytest suite covers the API-client package only. It does not test or execute
the thesis modeling notebooks. The closest automated checks for the thesis pipeline
itself remain the 15 inline pipeline-validation checks inside
`pipeline_master_models.ipynb`, which require executing that notebook in Jupyter.
The steps below get you to the point of being able to run that notebook; see
[§6](#6-full-reproduction-workflow-reproducing-the-thesis-results) for the complete
pipeline.

```bash
git clone https://github.com/AurelioFerrara/Thesis.git
cd Thesis
```

```bash
# Best-effort environment files are included, but exact package versions were
# not originally pinned. Minor version adjustments may still be required,
# especially for torch, lightning, and pytorch-forecasting.
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# Launch Jupyter and run pipeline_master_models.ipynb from the repository root.
# All six raw-modality inputs it reads (data/Target/retail_sales_real.csv,
# data/cpi_series.csv, data/consumer_sentiment_monthly.csv,
# data/unemployment_total_monthly.csv, data/gt_monthly_ch.csv,
# data/output/monthly_sentiment.csv) are already committed to git, so this step
# does not require API credentials or external network access.
jupyter notebook pipeline_master_models.ipynb
```

If this completes without assertion errors, the 15 inline validation tests have
passed and `data/processed/folds.pkl` / `data/processed/tuning_fold_reservation.json`
have been (re)written. Continue with [§6](#6-full-reproduction-workflow-reproducing-the-thesis-results)
for the rest of the pipeline.

---

## 3. Repository structure

```
.
├── Master Thesis Draft June - Aurelio Ferrrara.pdf   # thesis document (source of record); present locally, NOT tracked by git
├── pyproject.toml                                     # build/dependency spec for src/srgssr_articles ONLY
├── .env                                                # SRG SSR API credentials (gitignored, not in repo)
├── .gitignore
├── .github/workflows/                                  # present, empty — no CI configured
│
├── data/                                                # raw + processed data, organized by modality
│   ├── LIK_CPI-d-05.02.66.xlsx                          # [raw, tracked] BFS CPI workbook
│   ├── je-d-03.03.02.05.xlsx                            # [raw, tracked] BFS/SECO unemployment workbook
│   ├── ks_q.csv                                         # [raw, tracked] SECO Consumer Sentiment Index
│   ├── retail_categories_definitions_eng.xlsx           # [raw, tracked] BFS retail taxonomy
│   ├── Target/                                          # SRTTI target variable
│   │   ├── px-x-0603020000_101.px                       # [raw, tracked] BFS PX-cube
│   │   ├── dataloader_time_series_target.py             # [source] loads .px → target_data_raw.csv
│   │   ├── target_data_raw.csv                          # [generated, tracked]
│   │   ├── target_variable.ipynb                        # [source] cleans target series
│   │   └── retail_sales_real.csv                        # [generated, tracked] final target series
│   ├── CPI_extract.ipynb                                # [source] LIK_CPI-d-05.02.66.xlsx → cpi_series.csv
│   ├── CSI.ipynb                                        # [source] ks_q.csv inspection
│   ├── unemployment_rate.ipynb                          # [source] je-d-03.03.02.05.xlsx → unemployment_total_monthly.csv
│   ├── cpi_series.csv / consumer_sentiment_monthly.csv / unemployment_total_monthly.csv  # [generated, tracked]
│   ├── google_trends_category_mapping.ipynb             # [source] SRTTI↔GT mapping + pytrends retrieval
│   ├── bfs_to_gt_mapping.csv / bfs_to_gt_mapping_adj.csv # [generated, tracked] candidate / reviewed mapping
│   ├── gt_monthly_ch.csv (+ standardized variants)       # [generated, tracked] raw Google Trends series
│   ├── EDA_3.ipynb, kof_data.ipynb                       # [source] exploratory, not in production pipeline
│   ├── checkpoints/{RSI,RTS,SRF}.json                    # [generated, tracked] crawler resume cursors
│   ├── crawl.log                                         # [generated, tracked] crawl run log
│   ├── raw/articles.duckdb                               # [generated, NOT tracked, 4.1 GB] raw SRG SSR corpus
│   ├── sentiment_local.ipynb                             # [source] BERT scoring of news corpus
│   ├── sentiment_crosscheck.ipynb                        # [source] manual spot-check tool
│   ├── output/monthly_sentiment.csv / .parquet           # [generated, tracked] monthly news-sentiment series
│   ├── output/{genres_*.csv, genres_full.txt, corpus_stats.csv/.png, sentiment_timeseries.png}  # [generated, tracked]
│   └── processed/
│       ├── folds.pkl                                     # [generated, NOT tracked, 168 MB] canonical rolling folds
│       └── tuning_fold_reservation.json                  # [generated, tracked]
│
├── scripts/
│   ├── crawl.py                                          # [source] SRG SSR article crawler
│   └── transform_april.py                                # [source] genre/keyword/word-count corpus filter
│
├── src/
│   ├── srgssr_articles/{client,auth,settings,__init__}.py  # [source] OAuth2 API client used by scripts/crawl.py
│   └── thesis_srgssr_articles_tests.egg-info/             # [generated build artifact]
│
├── openapi/srgssr-articles-v2.yaml                        # [config] OpenAPI stub for the SRG SSR Articles API
│
├── pipeline_master_models.ipynb                           # [source] canonical dataset + rolling folds + 15 validation tests
├── tuning.ipynb / tft_tuning.ipynb                         # [source] Optuna hyperparameter search
├── models.ipynb / lstm.ipynb / mamba.ipynb / tft.ipynb     # [source] model training/evaluation
├── shap_lstm.ipynb / shap_mamba.ipynb / shap_tft.ipynb / shap_mlp_lgbm.ipynb  # [source] per-model SHAP
├── SHAP_summary.ipynb                                      # [source] SHAP aggregation
├── gpi_tabular_lgbm_mlp.ipynb / gpi_sequence_lstm_mamba.ipynb / gpi_tft.ipynb  # [source] per-model GPI
├── GPI_summary.ipynb                                       # [source] GPI aggregation
├── analysis_modality_ablation.ipynb                        # [source] ablation, benchmark metrics, common-time inference
├── models_pairwise_significance.ipynb                      # [source] Table 2 / Table 20 significance tests
├── compare_shap_ablation_gpi.ipynb                         # [source] SHAP↔ablation↔GPI evidence comparison
├── appendix_tables_EDA.ipynb                                # [source] Appendix A.3 tables + Figure 1
├── news_sentiment_appendix.ipynb                            # [source] Appendix A.2 tables + Figure 8
├── thesis_figures_rq2_rq3.ipynb                             # [source] main-text Figures 3–6
├── training_log_analysis.ipynb                              # [source] W&B parsing + Figure 2 + Figure 11 (MLP)
├── extract_wandb_runs.py                                    # [source] standalone W&B extraction (overlaps with above; see §13)
│
├── appendix_outputs_csv/                                    # [generated, tracked] Appendix A.3 tables (Tables 9–13)
├── output/appendix_news/                                    # [generated, tracked] Appendix A.2 outputs (Table 8 and Figure 8)
├── results/                                                  # [generated] all model results, SHAP, GPI, ablation, figures
│   ├── figures/                                              # [generated, tracked] main-text + diagnostic figures
│   ├── figures/evidence_comparison/                          # [generated, tracked] Figures 7, 13, 14
│   ├── table2_significance/                                  # [generated, tracked] Tables 2, 20
│   ├── common_time_inference/                                # [generated, tracked] Table 22
│   ├── archive_pre_structural_split/                         # [generated, tracked] archived prior SHAP result set
│   ├── tft_shap_partials/                                    # [generated, tracked] per-seed TFT SHAP partials
│   └── {lgbm,lstm,mamba,mlp,tft}_checkpoints/                # [generated, NOT tracked] saved model checkpoints
│
├── wandb/                                                    # [generated, NOT tracked, 1.8 GB] offline W&B run logs
├── lightning_logs/                                           # [generated, NOT tracked, 2.4 GB] PyTorch Lightning logs
├── .hypothesis/                                              # [tracked] Hypothesis cache data (see §13)
└── REPO_INVENTORY.md                                         # evidence base for this README
```

---

## 4. Environment setup

Best-effort environment specifications are now provided in `requirements.txt` and
`environment.yml`. Exact versions were not pinned in the original project, so these
files should be treated as practical starting points rather than fully locked
reproducibility environments. Minor version adjustments may still be required,
especially for `torch`, `lightning`, and `pytorch-forecasting`.

The dependency declaration in `pyproject.toml` is scoped to the SRG SSR API-client
sub-package (`src/srgssr_articles`):

```
[project]
name = "thesis-srgssr-articles-tests"
requires-python = ">=3.10"
dependencies = ["requests", "pydantic", "python-dotenv", "pytest", "schemathesis", "hypothesis"]
```

The broader modeling and notebook stack is covered by `requirements.txt` and
`environment.yml`; both include `-e .` so the local API-client package is installed
alongside the analysis dependencies.

| Item | Value found | Source |
|---|---|---|
| Python version | `3.13.5` (one data point) | `models.ipynb` saved kernel `language_info.version` |
| Python version (alternate constraint) | `>=3.10` | `pyproject.toml` (API-client sub-package only) |
| GPU/CPU notes | None documented in the repository | — |
| Editor/IDE hint | `python-envs.defaultEnvManager`/`defaultPackageManager` = `ms-python.python:conda` | `.vscode/settings.json`; current `environment.yml` is best-effort, not an original conda lock/export |
| Historical run dependency snapshots | `wandb/offline-run-*/files/requirements.txt` (auto-generated per training run; not a maintained spec) | `wandb/` (gitignored, local only) |
| Ad hoc install line for the news-sentiment scoring step | `!pip install -q duckdb transformers torch sentencepiece pyarrow pandas` | first cell of `data/sentiment_local.ipynb` |

**Seed/determinism notes** (only what is in the repository):
- `lstm.ipynb` and `mamba.ipynb` both set `seed = 42`, `torch.manual_seed(seed)`,
  `np.random.seed(seed)`.
- TFT SHAP outputs are partitioned per seed: `results/tft_shap_partials/*_seed42.csv`,
  `_seed43.csv`, `_seed44.csv`, consistent with the thesis's statement that a fixed
  seed set is used for the stochastic models (LSTM, TFT, Mamba-inspired).
- `tuning.ipynb` and `tft_tuning.ipynb` use Optuna with a TPE sampler; the thesis
  states (Appendix B notes) that this sampler is seeded with 42.

---

## 5. Data requirements

| Modality | Source | Access | Expected location (already in repo?) | Preprocessing |
|---|---|---|---|---|
| SRTTI (target) | BFS, *Indices and variation rates of turnover in retail sector* (`https://www.bfs.admin.ch/asset/en/36433855`) | Public | `data/Target/px-x-0603020000_101.px` → **already tracked** | `data/Target/dataloader_time_series_target.py` (PX→CSV), `data/Target/target_variable.ipynb` → `data/Target/retail_sales_real.csv` (**already tracked**) |
| CPI / YoY inflation | BFS, CPI global index (`https://www.bfs.admin.ch/bfs/en/home/statistics/prices/consumer-price-index/indexierung.assetdetail.36453496.html`) | Public | `data/LIK_CPI-d-05.02.66.xlsx` → **already tracked** | `data/CPI_extract.ipynb` → `data/cpi_series.csv` (**already tracked**) |
| Unemployment rate | BFS/SECO, registered unemployment (`https://www.bfs.admin.ch/bfs/de/home/statistiken/arbeit-erwerb/erwerbslosigkeit-unterbeschaeftigung/registrierte-arbeitslose-seco.html`) | Public | `data/je-d-03.03.02.05.xlsx` → **already tracked** | `data/unemployment_rate.ipynb` → `data/unemployment_total_monthly.csv` (**already tracked**) |
| Consumer Sentiment Index | SECO, quarterly survey (`https://www.seco.admin.ch/seco/en/home/wirtschaftslage---wirtschaftspolitik/Wirtschaftslage/Konsumentenstimmung/daten-ab-1972.html`) | Public | `data/ks_q.csv` → **already tracked** | `data/CSI.ipynb` → `data/consumer_sentiment_monthly.csv` (forward-filled to monthly; **already tracked**) |
| Google Trends (behavioral) | Google Trends via `pytrends` (`https://pypi.org/project/pytrends/`); category mapping uses BFS retail taxonomy `data/retail_categories_definitions_eng.xlsx` | Public API (rate-limited; live retrieval required only to regenerate from scratch) | `data/gt_monthly_ch.csv` → **already tracked** (28 categories retrieved; aggregation/exclusion to 25 happens fold-locally downstream, not in this file) | `data/google_trends_category_mapping.ipynb` (semantic mapping via `sentence-transformers/all-MiniLM-L6-v2`, manual review, `pytrends` retrieval) |
| News sentiment (informational) — raw corpus | SRG SSR Articles API (`https://developer.srgssr.ch/en/apis/srgssr-articles-v2`) | **Private / requires API credentials**; cannot be redistributed | `data/raw/articles.duckdb` — **NOT in repository** (gitignored, 4.1 GB, present only on the original author's machine) | `scripts/crawl.py` (requires a local `.env` with `SRGSSR_BASE_URL`, `SRGSSR_OAUTH_TOKEN_URL`, `SRGSSR_OAUTH_CLIENT_ID`, and `SRGSSR_OAUTH_CLIENT_SECRET`; the current tracked scripts do not read `SRGSSR_ARTICLES_API_KEY`) → `scripts/transform_april.py` (genre/keyword/word-count filtering, writes DuckDB table `articles_clean_april`) |
| News sentiment — scored/aggregated | Derived from the raw corpus above | Derived | `data/output/monthly_sentiment.csv` / `.parquet` → **already tracked** | `data/sentiment_local.ipynb` (`clapAI/mmBERT-small-multilingual-sentiment` scoring, compound = positive − negative, monthly mean) |
| Seasonal/calendar features | Derived (no external source) | N/A | Constructed in-memory in `pipeline_master_models.ipynb` | Cyclic month encoding, binary calendar indicators |

**What cannot be redistributed and what a user must do**:
- `data/raw/articles.duckdb` (raw SRG SSR article text) is not in the repository and
  is excluded from version control by `.gitignore` (`*.duckdb`). To regenerate it,
  a user needs their own SRG SSR Articles API credentials (apply via
  `https://developer.srgssr.ch/en/apis/srgssr-articles-v2`), placed in a local
  `.env` file with the variables currently read by the tracked code:
  `SRGSSR_BASE_URL`, `SRGSSR_OAUTH_TOKEN_URL`, `SRGSSR_OAUTH_CLIENT_ID`, and
  `SRGSSR_OAUTH_CLIENT_SECRET`. If your SRG SSR API access separately requires an API
  key, provide it as required by your local setup; the current tracked scripts do not
  read `SRGSSR_ARTICLES_API_KEY`. Then run `scripts/crawl.py` followed by
  `scripts/transform_april.py` and `data/sentiment_local.ipynb`.
- Because `data/output/monthly_sentiment.csv` (the already-tracked, derived output of
  that pipeline) **is** committed to the repository, regenerating the raw corpus is
  only necessary if you want to verify or extend the news-sentiment construction
  itself, not to run the forecasting pipeline as currently checked in.
- Google Trends retrieval is rate-limited by Google and the already-tracked
  `data/gt_monthly_ch.csv` is sufficient to run the forecasting pipeline without
  re-querying the API.

---

## 6. Full reproduction workflow ("Reproducing the Thesis Results")

All notebooks below assert or implicitly require that the Jupyter working directory
is the **repository root** unless otherwise noted (verified from each notebook's own
`ROOT = Path(".").resolve()` / `Path.cwd()` assertions, except where noted). No
runtime is stated for any step below because none is documented anywhere in the
repository (logs, comments, docstrings); runtimes are therefore omitted throughout,
per the constraint of this README.

1. **Raw modality extraction** (already-tracked outputs; rerun only to regenerate from the original raw files)
   - Working directory: `data/`
   - `data/Target/dataloader_time_series_target.py` → reads `data/Target/px-x-0603020000_101.px`, writes `data/Target/target_data_raw.csv` (script resolves its own directory via `__file__`, so it can also be run from the repo root as `python data/Target/dataloader_time_series_target.py`).
   - `data/Target/target_variable.ipynb` → reads `target_data_raw.csv`, produces `retail_sales_real.csv`.
   - `data/CPI_extract.ipynb` → reads `LIK_CPI-d-05.02.66.xlsx`, produces `cpi_series.csv`.
   - `data/CSI.ipynb` → reads `ks_q.csv` (downstream forward-fill to `consumer_sentiment_monthly.csv` occurs in this notebook; verified file-level, not cell-by-cell).
   - `data/unemployment_rate.ipynb` → reads `je-d-03.03.02.05.xlsx`, produces `unemployment_total_monthly.csv`.
   - All outputs of this step are already committed; this step is optional unless you are auditing or changing the extraction logic itself.

2. **Google Trends category mapping and retrieval**
   - Working directory: `data/`
   - `data/google_trends_category_mapping.ipynb` → reads `retail_categories_definitions_eng.xlsx`, produces `bfs_to_gt_mapping.csv` (candidate mapping via `sentence-transformers/all-MiniLM-L6-v2`); a manually reviewed version is read back from `bfs_to_gt_mapping_adj.csv` (this manual-review step cannot be automated — see §13). Live retrieval against `pytrends` produces `gt_monthly_ch.csv`.
   - Output already committed; optional unless re-deriving the mapping or refreshing the series.

3. **News corpus acquisition and filtering** (requires private API credentials; see §5)
   - Working directory: repository root (for `scripts/crawl.py`, `scripts/transform_april.py`); `data/` (for `data/sentiment_local.ipynb`, whose `BASE_DIR = Path(".")` expects `raw/` and `output/` as direct children).
   - `scripts/crawl.py` → requires the SRG SSR credentials described in §5; writes `data/raw/articles.duckdb` (table `articles`), `data/checkpoints/{SRF,RTS,RSI}.json`, `data/crawl.log`.
   - `scripts/transform_april.py` → reads `data/raw/articles.duckdb`, applies genre filter (`SRF_INCLUDE_PREFIXES`/`EXCLUDE_PREFIXES` and RTS/RSI equivalents), Bieri-style keyword filter, and word-count ≥200 filter; writes DuckDB table `articles_clean_april`.
   - `data/sentiment_local.ipynb` → loads `clapAI/mmBERT-small-multilingual-sentiment`, scores `articles_clean_april`, writes `output/monthly_sentiment.csv` / `.parquet` and `output/sentiment_timeseries.png` (paths relative to `data/`).
   - This entire step is optional for running the forecasting pipeline because its final output (`data/output/monthly_sentiment.csv`) is already committed.

4. **Canonical monthly dataset and rolling-origin folds**
   - Working directory: repository root
   - `pipeline_master_models.ipynb` → reads the six already-tracked modality CSVs listed in §5/Quickstart, builds the merged monthly dataset in-memory, constructs Track A (2004–2025, min. train 120 months, 139 folds) and Track B (2013–2025, min. train 60 months, 91 folds) rolling-origin folds with fold-local lag construction and standardization, and runs the 15 inline validation-test cells (`#test1`…`#test12`, including sub-letters `4b`, `4c`, `7b`).
   - Inputs: `data/Target/retail_sales_real.csv`, `data/cpi_series.csv`, `data/consumer_sentiment_monthly.csv`, `data/unemployment_total_monthly.csv`, `data/gt_monthly_ch.csv`, `data/output/monthly_sentiment.csv`.
   - Outputs: `data/processed/folds.pkl` (168 MB, not tracked by git — must be regenerated locally), `data/processed/tuning_fold_reservation.json` (tracked).

5. **Validation tests** — see [§9](#9-validation-and-leakage-prevention) below.

6. **Hyperparameter optimization**
   - Working directory: repository root
   - `tuning.ipynb` → Optuna (TPE sampler, seed 42) search for LightGBM/MLP/LSTM/Mamba-inspired on the reserved tuning folds (18 Track A / 19 Track B, from `tuning_fold_reservation.json`); writes `results/{lgbm,mlp,lstm,mamba}_best_params_{a,b}_{modality_set}.json`.
   - `tft_tuning.ipynb` → same for TFT; writes `results/tft_best_params_*.json`, `results/tft_tuning_summary.csv`, `results/tft_tuning_trials_*.csv`.
   - Inputs: `data/processed/folds.pkl`, `data/processed/tuning_fold_reservation.json`.

7. **Model training / forecast generation**
   - Working directory: repository root
   - `models.ipynb` → Seasonal Naïve, SARIMA, LightGBM, MLP; writes `results/naive_results_track_{a,b}.csv`, `results/sarima_results.csv`, `results/lgbm_results*.csv`, `results/mlp_results*.csv`, `results/benchmark_summary_tabular.csv`; also computes LightGBM/MLP SHAP inline (`results/lgbm_shap*.csv`, `results/mlp_shap*.csv`).
   - `lstm.ipynb`, `mamba.ipynb`, `tft.ipynb` → train/evaluate the respective sequence models; write `results/{lstm,mamba,tft}_results*.csv`, `*_summary*.csv`, plus model checkpoints to `results/{lstm,mamba,tft}_checkpoints/` (gitignored).
   - Inputs: `data/processed/folds.pkl`, the relevant `*_best_params_*.json` files from step 6.

8. **Metric computation**
   - Working directory: repository root
   - `analysis_modality_ablation.ipynb` → computes `results/benchmark_error_metrics_*.csv` (overall, by-horizon, by-seed, coverage, common-time), `results/figure2_structural_mase_track_comparison_ci.csv`, and `results/common_time_inference/*.csv`.
   - `models_pairwise_significance.ipynb` → cross-model fold-level reconciliation and pairwise significance; writes `results/table2_significance/{table2_fold_level_mase,table2_reproduction_check,table2_pairwise_wilcoxon_sign_tests,appendix_table2_pairwise_tests}.csv`.
   - Inputs: per-model `results/*_results*.csv` files from step 7.

9. **SHAP**
   - Working directory: repository root
   - `shap_lstm.ipynb`, `shap_mamba.ipynb`, `shap_tft.ipynb` → reload checkpoints from step 7, apply `shap.GradientExplainer`; write `results/{lstm,mamba,tft}_shap_benchmark_only.csv` and seed-stability/sign-agreement CSVs.
   - `shap_mlp_lgbm.ipynb` → reconciles the LightGBM/MLP SHAP outputs produced inline in `models.ipynb`.
   - `SHAP_summary.ipynb` → aggregates all per-model SHAP CSVs into group-level shares (`results/shap_group_importance_summary.csv`, `results/shap_model_group_share_wide.csv`, `results/shap_external_modality_share.csv`, `results/shap_feature_group_map*.csv`).
   - Inputs: `data/processed/folds.pkl`, model checkpoints, `results/shap_feature_group_map_manual.csv`.

10. **Modality ablation**
    - Already covered by `analysis_modality_ablation.ipynb` in step 8 (`results/modality_ablation_*.csv`).

11. **Grouped Permutation Importance (GPI)**
    - Working directory: repository root
    - `gpi_tabular_lgbm_mlp.ipynb`, `gpi_sequence_lstm_mamba.ipynb`, `gpi_tft.ipynb` → reload checkpoints, perturb feature groups (`N_rep = 50` seeds, same-fold training-pool donor replacement); write `results/gpi_{lgbm,mlp,lstm_target_rescaled,mamba_target_rescaled,tft}_benchmark_only.csv` and failure logs. The raw `results/gpi_*_benchmark_only.csv` files match a `.gitignore` pattern and are **not tracked by git** — they are generated locally by this step and consumed by `GPI_summary.ipynb` in the same run. Only the aggregate GPI summary outputs (e.g. `results/gpi_group_contribution_summary.csv`, `results/gpi_model_family_summary.csv`) are tracked.
    - `GPI_summary.ipynb` → aggregates with Wilcoxon/sign tests and Benjamini–Hochberg adjustment; writes `results/gpi_group_contribution_{summary,inference,by_horizon}.csv`, `results/gpi_model_family_summary.csv`.
    - Inputs: `data/processed/folds.pkl`, model checkpoints, `results/shap_feature_group_map_manual.csv`.

12. **Table generation**
    - `appendix_tables_EDA.ipynb` → `appendix_outputs_csv/A1_*.csv` … `A33_*.csv` (Tables 9–13).
    - `news_sentiment_appendix.ipynb` → `output/appendix_news/appendix_news_corpus_summary*.csv`, `appendix_news_monthly_counts_sentiment.csv/.tex` (Table 8).
    - `compare_shap_ablation_gpi.ipynb` → `results/evidence_comparison_*.csv` (Tables 28, 29).
    - Tables 1, 6, 7, 14, 15, 19 have no generator script in the repository — see [§7](#7-tables-and-figures-reproduction-map) and [§13](#13-known-limitations--missing-reproducibility-steps).

13. **Figure generation**
    - `appendix_tables_EDA.ipynb` → Figure 1.
    - `thesis_figures_rq2_rq3.ipynb` → Figures 3–6.
    - `analysis_modality_ablation.ipynb` → Figure 2, including `fig_structural_mase_track_comparison_common_time_ci.png`.
    - `compare_shap_ablation_gpi.ipynb` → Figure 7, 13, 14.
    - `news_sentiment_appendix.ipynb` → Figure 8.
    - `training_log_analysis.ipynb` → Figure 11 (MLP only).
    - Figures 9, 10, 12 (LSTM, Mamba-inspired, TFT training diagnostics): **no source cell or script with working generation code was found** in the current repository, although stored notebook output text still references the saved filenames — see [§13](#13-known-limitations--missing-reproducibility-steps).

**On duplicate/ambiguous canonical scripts**: `extract_wandb_runs.py` overlaps with
the W&B run-extraction logic embedded in the first cell of `training_log_analysis.ipynb`
(same `MODEL_ALIASES` mapping). It could not be determined which is the maintained,
canonical version — see [§13](#13-known-limitations--missing-reproducibility-steps).
`tuning.ipynb` and `tft_tuning.ipynb` are **not** duplicates of each other: the
former covers LightGBM/MLP/LSTM/Mamba-inspired, the latter covers TFT only, each is
canonical for its own model subset.

---

## 7. Tables and figures reproduction map

| Label | Caption (short) | Generator | Command | Inputs | Output path | Auto/Manual | Notes |
|---|---|---|---|---|---|---|---|
| Table 1 | Dataset overview | *Not reproducible from repository as-is* | — | — | — | Manual | No script assembles this exact table; appears hand-authored in LaTeX from the per-modality processing notebooks (§3, §5). |
| Figure 1 | Monthly time series overview | `appendix_tables_EDA.ipynb` | Run all cells from repo root | the 6 tracked modality CSVs (§5) | `results/figures/fig1_time_series_raw_units.png` | Automatic | |
| Table 2 | MASE by track/modality/model | `models_pairwise_significance.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/table2_significance/table2_reproduction_check.csv` | Automatic | Verified against thesis values, e.g. LGBM Track A MASE 1.6530 ≈ reported 1.653. |
| Figure 2 | Structural-only mean MASE, Track A/B/common-time | `analysis_modality_ablation.ipynb` | Run all cells from repo root | `results/benchmark_error_metrics_by_model_track_modality*.csv` | `results/figure2_structural_mase_track_comparison_ci.csv`; `results/figures/fig_structural_mase_track_comparison_common_time_ci.png` | Automatic | The similarly named non-`_ci` figure is generated in `training_log_analysis.ipynb`; this `_ci` figure is generated in `analysis_modality_ablation.ipynb`. |
| Figure 3 | SHAP group shares, Track A | `thesis_figures_rq2_rq3.ipynb` | Run all cells from repo root | `results/shap_model_group_share_wide.csv` | `results/figures/fig_shap_group_share_track_a.png` | Automatic | |
| Figure 4 | SHAP group shares, Track B | `thesis_figures_rq2_rq3.ipynb` | Run all cells from repo root | `results/shap_model_group_share_wide.csv` | `results/figures/fig_shap_group_share_track_b.png` | Automatic | |
| Figure 5 | Modality ablation, Track A | `thesis_figures_rq2_rq3.ipynb` | Run all cells from repo root | `results/modality_ablation_summary_inference.csv` | `results/figures/fig_modality_forest_track_a.png` | Automatic | |
| Figure 6 | Modality ablation, Track B | `thesis_figures_rq2_rq3.ipynb` | Run all cells from repo root | `results/modality_ablation_summary_inference.csv` | `results/figures/fig_modality_forest_track_b.png` | Automatic | |
| Table 3 | Aggregate GPI by feature group | `GPI_summary.ipynb` | Run all cells from repo root | per-model `results/gpi_*_benchmark_only.csv` (generated locally by step 11; matched by `results/gpi_*_benchmark_only.csv` in `.gitignore` and **not tracked**) | `results/gpi_group_contribution_summary.csv` (tracked) | Automatic | Requires having run the GPI notebooks locally first; the raw per-model GPI CSVs are not distributed via git, only the aggregate summary is. |
| Figure 7 | GPI with SHAP attribution, structural groups | `compare_shap_ablation_gpi.ipynb` | Run all cells from repo root | `results/gpi_group_contribution_inference.csv`, `results/shap_group_importance_summary.csv` | `results/figures/evidence_comparison/evidence_comparison_structural_groups_heatmap.png` | Automatic | |
| Table 4 | SRTTI↔GT mapping | `data/google_trends_category_mapping.ipynb` (candidate) + manual review | Run notebook; manual review step not scripted | `data/retail_categories_definitions_eng.xlsx` | `data/bfs_to_gt_mapping.csv` (candidate), `data/bfs_to_gt_mapping_adj.csv` (reviewed) | Manual step required | Printed table is transcribed from the reviewed CSV; no script renders it directly. |
| Table 5 | Excluded GT categories | same as Table 4 | same as Table 4 | same as Table 4 | same as Table 4 | Manual step required | |
| Table 6 | Publisher genre filters | *Not reproducible from repository as-is* | — | `scripts/transform_april.py` (`SRF_INCLUDE_PREFIXES` etc., hardcoded constants) | — | Manual | No script renders these constants into a table; transcribed by hand. |
| Table 7 | Publisher keyword filters | *Not reproducible from repository as-is* | — | `scripts/transform_april.py` (keyword lists) | — | Manual | Same as Table 6. |
| Table 8 | News corpus sizes | `news_sentiment_appendix.ipynb` | Run all cells from repo root | `data/raw/articles.duckdb` (private, not in repo) | `output/appendix_news/appendix_news_corpus_summary*.csv` | Automatic (requires private raw corpus) | |
| Figure 8 | Monthly article counts/sentiment by publisher | `news_sentiment_appendix.ipynb` | Run all cells from repo root | `data/raw/articles.duckdb` | `output/appendix_news/fig_news_monthly_counts_sentiment_by_publisher*.png/.pdf` | Automatic (requires private raw corpus) | |
| Table 9 | Descriptive statistics | `appendix_tables_EDA.ipynb` | Run all cells from repo root | 6 tracked modality CSVs | `appendix_outputs_csv/A1_descriptive_statistics_raw_units.csv` | Automatic | |
| Table 10 | ADF stationarity tests | `appendix_tables_EDA.ipynb` | Run all cells from repo root | 6 tracked modality CSVs | `appendix_outputs_csv/A2_adf_stationarity.csv` | Automatic | |
| Table 11 | Contemporaneous correlations | `appendix_tables_EDA.ipynb` | Run all cells from repo root | 6 tracked modality CSVs | `appendix_outputs_csv/A31_corr_all_2013_2025.csv`, `A31_corr_structural_2004_2025.csv` | Automatic | |
| Table 12 | Lead–lag correlations, levels | `appendix_tables_EDA.ipynb` | Run all cells from repo root | 6 tracked modality CSVs | `appendix_outputs_csv/A32_lead_lag_levels.csv` | Automatic | |
| Table 13 | Lead–lag correlations, first differences | `appendix_tables_EDA.ipynb` | Run all cells from repo root | 6 tracked modality CSVs | `appendix_outputs_csv/A33_lead_lag_first_differences.csv` | Automatic | |
| Table 14 | Baseline model specifications | *Not reproducible from repository as-is* | — | — | — | Manual | Descriptive text; SARIMA/seasonal-naive specs are hardcoded constants in `models.ipynb`/`analysis_modality_ablation.ipynb`, not rendered into a table. |
| Table 15 | Selected hyperparameters | Source files only, no assembler script | — | `results/{lgbm,mlp,lstm,tft,mamba}_best_params_*.json` (30 files: 6 modality-set combinations × 5 models) | — | Manual transcription from JSON | The printed thesis table appears to use a manually selected/transcribed subset of these 30 files, not an automated export. |
| Figure 9 | LSTM training diagnostics | **Not reproducible from repository as-is** | — | — | `results/figures/fig_lstm_loss_curves.png`, `fig_lstm_epochs_to_earlystop.png` (files exist; no source cell/script with working generation code found — see notes) | Not reproducible | `training_log_analysis.ipynb` cell 2 has stored *output text* (`saved -> fig_lstm_loss_curves.pdf + ...`) from a past run, but its current source no longer contains the generating code. |
| Figure 10 | Mamba-inspired training diagnostics | **Not reproducible from repository as-is** | — | — | `results/figures/fig_mamba_loss_curves.png`, `fig_mamba_epochs_to_earlystop.png` (files exist; no source cell/script with working generation code found — see notes) | Not reproducible | Same situation as Figure 9; matching saved output text is present in the same notebook cell. |
| Figure 11 | MLP convergence diagnostics | `training_log_analysis.ipynb` | Run all cells from repo root | `wandb/` offline run logs | `results/figures/fig_mlp_iterations_to_convergence.png`, `fig_mlp_final_train_mse.png` | Automatic (requires local `wandb/` run logs, not tracked) | |
| Figure 12 | TFT training diagnostics | **Not reproducible from repository as-is** | — | — | `results/figures/fig_tft_loss_curves.png`, `fig_tft_epochs_to_earlystop.png` (files exist; no source cell/script with working generation code found — see notes) | Not reproducible | Same situation as Figure 9; matching saved output text is present in the same notebook cell. |
| Table 16 | Benchmark coverage | `analysis_modality_ablation.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/benchmark_error_metrics_coverage.csv` | Automatic | |
| Table 17 | Full forecast accuracy | `analysis_modality_ablation.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/benchmark_error_metrics_by_model_track_modality.csv` | Automatic | |
| Table 18 | Per-horizon MASE | `analysis_modality_ablation.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/benchmark_error_metrics_by_model_track_modality_horizon.csv` | Automatic | |
| Table 19 | Model ranking | Derived from Table 17's data; no dedicated output file | — | `results/benchmark_error_metrics_by_model_track_modality.csv` | — | Manual sort/transcription | |
| Table 20 | Pairwise significance tests | `models_pairwise_significance.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/table2_significance/appendix_table2_pairwise_tests.csv` | Automatic | |
| Table 21 | Common-time evaluation | `analysis_modality_ablation.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/benchmark_error_metrics_by_model_track_modality_common_time.csv` | Automatic | |
| Table 22 | Common-time paired inference | `analysis_modality_ablation.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/common_time_inference/common_time_trackA_vs_trackB_paired_dm_mbb_ci.csv` | Automatic | |
| Table 23 | Feature-group definitions | Manually curated map | — | — | `results/shap_feature_group_map_manual.csv` | Manual | Used as an input by SHAP/GPI notebooks, not generated by a script itself. |
| Table 24 | Modality ablation inference | `analysis_modality_ablation.ipynb` | Run all cells from repo root | per-model `results/*_results*.csv` | `results/modality_ablation_summary_inference.csv` | Automatic | |
| Table 25 | Full SHAP feature-group shares | `SHAP_summary.ipynb` | Run all cells from repo root | per-model `results/*_shap_benchmark_only.csv` | `results/shap_model_group_share_wide.csv` | Automatic | |
| Table 26 | External-modality SHAP shares | `SHAP_summary.ipynb` | Run all cells from repo root | per-model `results/*_shap_benchmark_only.csv` | `results/shap_external_modality_share.csv` | Automatic | |
| Table 27 | Full GPI inference | `GPI_summary.ipynb` | Run all cells from repo root | per-model `results/gpi_*_benchmark_only.csv` (generated locally; not tracked, see Table 3 note) | `results/gpi_group_contribution_inference.csv` (tracked) | Automatic | Same tracked/untracked split as Table 3. |
| Table 28 | SHAP–GPI evidence comparison | `compare_shap_ablation_gpi.ipynb` | Run all cells from repo root | ablation/SHAP/GPI summary CSVs | `results/evidence_comparison_external_modalities.csv` | Automatic | |
| Table 29 | SHAP–GPI quadrant summary | `compare_shap_ablation_gpi.ipynb` | Run all cells from repo root | ablation/SHAP/GPI summary CSVs | `results/evidence_comparison_shap_gpi_quadrants.csv` | Automatic | |
| Figure 13 | External-modality evidence heatmap | `compare_shap_ablation_gpi.ipynb` | Run all cells from repo root | ablation/SHAP/GPI summary CSVs | `results/figures/evidence_comparison/evidence_comparison_external_modalities_heatmap.png` | Automatic | |
| Figure 14 | SHAP vs. GPI scatter | `compare_shap_ablation_gpi.ipynb` | Run all cells from repo root | ablation/SHAP/GPI summary CSVs | `results/figures/evidence_comparison/evidence_comparison_shap_vs_gpi_scatter_track_A.png`, `..._track_B.png` | Automatic | Thesis describes one two-panel figure; the repository produces two separate per-track PNGs. |

---

## 8. Experiment design

(Stated directly from the thesis; not reinterpreted here — see the thesis for full detail and rationale.)

- **Tracks**: Track A spans 2004–2025, excludes the news modality, minimum training
  window 120 months, 139 total rolling-origin folds (121 benchmark folds after
  excluding 18 tuning folds). Track B spans 2013–2025, includes all modality sets,
  minimum training window 60 months, 91 total folds (72 benchmark folds after
  excluding 19 tuning folds).
- **Modality sets**: `structural`, `structural_gt` (+ Google Trends), `structural_news`
  (+ news sentiment, Track B only), `full_multimodal` (Track B only).
- **Forecast horizon**: h = 6 months. Sequence-model lookback: L = 12 months.
- **Evaluation design**: rolling expanding-window, one-month-per-fold growth,
  models refit at every fold.
- **Metrics**: MASE (primary, seasonal period s = 12, denominator computed
  fold-locally from the raw, unscaled training-fold target); MAE, RMSE, MAPE
  (secondary, reported in Appendix C.2).
- **Benchmark fold counts** (after excluding hyperparameter-tuning folds): Track A =
  121 folds; Track B = 72 folds.
- **Hyperparameter tuning**: Optuna, fixed reserved-fold subset (18 Track A / 19
  Track B), excluded from all reported evaluation results.

---

## 9. Validation and leakage prevention

- All transformations (Google Trends z-scoring, feature scaling, target scaling for
  non-TFT neural models) are fit on the training portion of each fold only, then
  applied unchanged to the test portion.
- Lag features are constructed from the concatenated train+test window so that
  test-fold lags can access preceding training values without leaking future values.
- The MASE denominator is computed from the raw, unscaled training-fold target.
- **The 15 automated validation tests referenced in the thesis are 15 inline
  assertion cells inside `pipeline_master_models.ipynb`** (leading comments
  `#test1`…`#test12`, with sub-letters `4b`, `4c`, `7b`), covering: structural
  integrity of saved folds; leakage/shape/horizon correctness; consistent feature
  names across folds; value sanity checks; tabular and TFT long-format alignment;
  fold-local (not global) Google Trends aggregation; lag feature presence/naming;
  sequence-model future-known-block consistency; modality-set semantic correctness;
  scaler exclusion of seasonal/target columns; horizon-specific row alignment; and
  lag-depth row-count consistency.

  ```bash
  # Working directory: repository root
  # No standalone pytest command exists for these checks (see §13) — run the
  # notebook end-to-end and confirm no AssertionError is raised:
  jupyter nbconvert --to notebook --execute --inplace pipeline_master_models.ipynb
  ```

- **This is different from the `tests/` pytest suite.** The pytest suite covers
  only the SRG SSR API-client package. It does not validate or execute the thesis
  modeling notebooks or the full forecasting pipeline.

---

## 10. Results files

| Content | Location |
|---|---|
| Per-model forecasts/metrics | `results/{naive,sarima,lgbm,mlp,lstm,mamba,tft}_results*.csv` |
| Aggregated benchmark metrics | `results/benchmark_error_metrics_*.csv`, `results/benchmark_summary_tabular.csv` |
| Table 2 / significance tests | `results/table2_significance/` |
| Common-time inference | `results/common_time_inference/` |
| SHAP outputs (raw + aggregated) | `results/*_shap_benchmark_only.csv`, `results/shap_*.csv`, `results/tft_shap_partials/` |
| Modality ablation outputs | `results/modality_ablation_*.csv` |
| GPI outputs | `results/gpi_*.csv`, `results/gpi_*.json` — note: raw per-model `results/gpi_*_benchmark_only.csv` files are generated locally and **not tracked** by git (`.gitignore`); aggregate GPI summary outputs (`results/gpi_group_contribution_*.csv`, `results/gpi_model_family_summary.csv`) are tracked |
| SHAP↔ablation↔GPI evidence comparison | `results/evidence_comparison_*.csv` |
| Optuna best-parameter files | `results/{lgbm,mlp,lstm,tft,mamba}_best_params_*.json` |
| Model checkpoints (not tracked by git) | `results/{lgbm,lstm,mamba,mlp,tft}_checkpoints/` |
| Generated figures | `results/figures/`, `results/figures/evidence_comparison/` |
| Appendix A.2 (news corpus) tables/figures | `output/appendix_news/` |
| Appendix A.3 (descriptive/stationarity/correlation) tables | `appendix_outputs_csv/` |
| Archived prior SHAP result set | `results/archive_pre_structural_split/` |

---

## 11. Citation

No DOI, publisher, or ISBN is assigned to this thesis in the repository or the PDF;
the entry below is a placeholder using only the metadata found in the PDF and is
marked accordingly.

```bibtex
@mastersthesis{ferrara2026interpretable,
  title        = {Interpretable Multimodal Forecasting Under Data Scarcity: Evidence from Swiss Retail Demand},
  author       = {Ferrara, Aurelio},
  school       = {University of Amsterdam},
  year         = {2026},
  type         = {Master's thesis},
  note         = {PLACEHOLDER ENTRY -- no DOI/publisher/ISBN is recorded in the source repository or PDF; do not cite a DOI for this work},
}
```

```bibtex
@misc{ferrara2026thesisrepo,
  author       = {Ferrara, Aurelio},
  title        = {Thesis: Interpretable Multimodal Forecasting Under Data Scarcity},
  year         = {2026},
  howpublished = {\url{https://github.com/AurelioFerrara/Thesis}},
  note         = {PLACEHOLDER ENTRY -- repository URL as stated on page 2 of the thesis PDF},
}
```

---

## 12. License and contact

No `LICENSE` file is included in the repository as of the time of this README.

Contact information available in the repository/thesis PDF: supervisor Satchit
Chatterji, `s.chatterji@uva.nl` (UvA Supervisor). The thesis PDF's earlier coursework
notebook (`data/EDA_3.ipynb`) lists the author's student email as
`aurelio.ferrara@student.uva.nl`. No other contact details were found.

---

## 13. Known limitations / missing reproducibility steps

- **Best-effort environment files are provided, but not locked.** `requirements.txt`
  and `environment.yml` cover the main notebook/modeling stack, but exact versions
  were not originally pinned. Minor version adjustments may still be required,
  especially for `torch`, `lightning`, and `pytorch-forecasting`.
- **A lightweight pytest suite exists for the SRG SSR API client under `tests/`.**
  Normal tests are offline and pass with `pytest -q`. Live SRG SSR API tests are
  marked separately, skipped by default, and require credentials plus
  `pytest -q --run-live`.
- **The pytest suite covers the API-client package only.** It does not test or
  execute the thesis modeling notebooks or validate the full forecasting pipeline.
- **The "15 automated validation tests" described in the thesis are inline
  notebook assertion cells**, not a pytest suite. They can only be run by executing
  `pipeline_master_models.ipynb` end-to-end in Jupyter; there is no scripted,
  standalone command to run only these checks.
- **The raw SRG SSR news corpus (`data/raw/articles.duckdb`, 4.1 GB) cannot be
  redistributed** and is excluded from git. Regenerating it requires the SRG SSR
  credentials described in §5. The already-tracked derived output
  (`data/output/monthly_sentiment.csv`) is sufficient to run the forecasting
  pipeline without these credentials.
- **`data/processed/folds.pkl` (168 MB) is not tracked by git** and must be
  regenerated locally by running `pipeline_master_models.ipynb`; this is
  straightforward because all of its inputs are already committed.
- **Model checkpoints (`results/{lgbm,lstm,mamba,mlp,tft}_checkpoints/`) are not
  tracked by git.** SHAP and GPI notebooks that reload checkpoints (`shap_lstm.ipynb`,
  `gpi_tabular_lgbm_mlp.ipynb`, etc.) therefore require model training (step 7) to
  have been run first in the same environment; there is no separate checkpoint
  distribution mechanism.
- **Figures 9, 10, and 12** (LSTM, Mamba-inspired, and TFT training-diagnostics
  figures in Appendix B): **no source cell or script with working generation code
  for these figures was found anywhere in the current repository.** The PNG/PDF
  files exist under `results/figures/`, and the saved *output text* of cell 2 in
  `training_log_analysis.ipynb` still prints lines such as
  `saved -> fig_lstm_loss_curves.pdf + fig_lstm_loss_curves.png` (and the
  equivalents for `fig_lstm_epochs_to_earlystop`, `fig_mamba_loss_curves`,
  `fig_mamba_epochs_to_earlystop`, `fig_tft_loss_curves`, and
  `fig_tft_epochs_to_earlystop`) from a past execution — but the cell's current
  *source* no longer contains the code that produced them. A placeholder cell
  (`#original code`) elsewhere in the same notebook suggests this generation logic
  was edited out or replaced, possibly during the `40b546b cleanup` commit. Only
  Figure 11 (MLP) has a working generator in the current source
  (`training_log_analysis.ipynb`).
- **Tables 1, 6, 7, 14, and 19 have no generator script.** They appear to be
  hand-authored in LaTeX (Table 1, 14) or manually transcribed from hardcoded
  Python constants (Tables 6, 7, from `scripts/transform_april.py`) or from sorting
  an existing CSV (Table 19, from `results/benchmark_error_metrics_by_model_track_modality.csv`).
- **Tables 4 and 5 (Google Trends category mapping) require a manual review step**
  that is not automated: `data/google_trends_category_mapping.ipynb` produces a
  candidate semantic-similarity mapping (`bfs_to_gt_mapping.csv`), but the notebook
  then reads back a manually edited file (`bfs_to_gt_mapping_adj.csv`) whose review
  process is not scripted or otherwise documented in the repository.
- **Table 15 (selected hyperparameters) has no assembler script.** 30 underlying
  `results/*_best_params_*.json` files exist (6 modality-set combinations × 5
  models) and are git-tracked, but no script concatenates them into the printed
  table; the table appears to use a manually selected/transcribed subset of these
  30 files.
- **`extract_wandb_runs.py` duplicates logic found in `training_log_analysis.ipynb`**
  (same `MODEL_ALIASES` table for parsing offline W&B run directories). It could not
  be determined from the repository which is the canonical/maintained version, or
  whether one supersedes the other.
- **`wandb/` (1.8 GB) and `lightning_logs/` (2.4 GB) are present locally but not
  tracked by git.** `training_log_analysis.ipynb` and `extract_wandb_runs.py`
  depend on the `wandb/` directory's offline run logs; without it, Figure 11 and
  the W&B-derived parts of the training-diagnostics pipeline cannot be reproduced
  on a fresh clone — these logs are only produced as a byproduct of actually
  re-running model training.
- **No CI is configured.** `.github/workflows/` exists but contains no workflow files.
- **`.hypothesis/` contains Hypothesis cache data and is currently tracked.** Running
  `pytest -q` may modify files under this directory; those generated cache changes
  should generally be reverted rather than committed.
- **The thesis's reported GitHub repository path differs from the requested task
  framing.** The thesis PDF is at the repository root
  (`Master Thesis Draft June - Aurelio Ferrrara.pdf`), not under a `thesis/`
  subdirectory.
- **No automated, single-command smoke check exists** for a fresh clone (see §2).
- **The Abstract section of the thesis PDF (page 1) contains unrelated Latin filler
  text** ("Lorem ipsum..."), a draft artifact of the source document, not a content
  issue with this repository but worth flagging for anyone consulting the PDF
  directly.

---

## 14. Reproducibility checklist

- [x] Canonical monthly dataset + rolling-origin folds: rerunnable from
      `pipeline_master_models.ipynb` (all six modality inputs are already tracked
      by git), subject to an unpinned, manually assembled environment (see §4).
- [x] 15 inline pipeline-validation checks: rerunnable by executing
      `pipeline_master_models.ipynb` end-to-end (no standalone CLI command),
      subject to the same unpinned environment.
- [x] Hyperparameter optimization, model training, forecast generation, SHAP,
      modality ablation, GPI, evidence comparison: rerunnable from the notebooks
      listed in §6, in the order given there, subject to an unpinned, manually
      assembled environment.
- [x] Appendix A.3 tables (9–13) and Figure 1: rerunnable from
      `appendix_tables_EDA.ipynb`, subject to an unpinned, manually assembled
      environment.
- [ ] News-corpus appendix tables/figures (Table 8, Figure 8): require the private,
      non-redistributable raw SRG SSR corpus or independently obtained API credentials.
- [ ] Tables 1, 6, 7, 14, 15, 19: not reproducible from any script in the
      repository; manually authored/transcribed.
- [ ] Tables 4, 5 (Google Trends mapping/exclusions): require an unscripted manual
      review step.
- [ ] Figures 9, 10, 12 (LSTM/Mamba-inspired/TFT training diagnostics): not
      reproducible — no source cell or script with working generation code was
      found, though stored notebook output text still references the saved
      filenames.
- [x] A pytest-style automated test suite for the SRG SSR API client exists under
      `tests/`; normal offline tests pass with `pytest -q`.
- [ ] A single-command, fresh-clone smoke check: does not exist.
- [ ] A pinned, installable environment specification for the main analysis stack:
      best-effort files exist, but exact versions remain unpinned.
