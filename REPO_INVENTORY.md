# Repository Inventory

This file is the evidence base for `README_v2.md`. It was produced by inspecting the
working tree, `git log`, and the thesis PDF directly (no claim in `README_v2.md` goes
beyond what is recorded here). All paths are relative to the repository root unless
stated otherwise. Repository root: `/Users/aurelioferrara/Documents/GitHub/Thesis`.

Generated: 2026-06-24. Git branch: `main`. Latest commit: `c80314e`.

---

## 1. Full directory tree (depth ≥ 3, git-tracked files; gitignored bulk-data
   directories noted separately below)

```
.
├── .github/workflows/                     (exists, empty — no CI workflow files)
├── .gitattributes
├── .gitignore
├── .hypothesis/                            (pytest-hypothesis example-database cache; tracked)
├── .vscode/settings.json
├── GPI_summary.ipynb
├── SHAP_summary.ipynb
├── analysis_modality_ablation.ipynb
├── appendix_outputs_csv/
│   ├── A1_descriptive_statistics_raw_units.csv
│   ├── A2_adf_stationarity.csv
│   ├── A31_corr_all_2013_2025.csv
│   ├── A31_corr_structural_2004_2025.csv
│   ├── A32_lead_lag_levels.csv
│   └── A33_lead_lag_first_differences.csv
├── appendix_tables_EDA.ipynb
├── compare_shap_ablation_gpi.ipynb
├── data/
│   ├── CPI_extract.ipynb
│   ├── CSI.ipynb
│   ├── EDA_3.ipynb
│   ├── LIK_CPI-d-05.02.66.xlsx
│   ├── Target/
│   │   ├── dataloader_time_series_target.py
│   │   ├── px-x-0603020000_101.px
│   │   ├── retail_sales_real.csv
│   │   ├── target_data_raw.csv
│   │   └── target_variable.ipynb
│   ├── bfs_to_gt_mapping.csv
│   ├── bfs_to_gt_mapping_adj.csv
│   ├── checkpoints/{RSI,RTS,SRF}.json      (SRG SSR crawler resume-cursor state)
│   ├── consumer_sentiment_monthly.csv
│   ├── cpi_series.csv
│   ├── crawl.log
│   ├── google_trends_category_mapping.ipynb
│   ├── gt_monthly_ch.csv / .png
│   ├── gt_monthly_ch_standardized.csv
│   ├── gt_monthly_ch_standardized_AGG_EDA.csv
│   ├── je-d-03.03.02.05.xlsx
│   ├── kof_data.ipynb
│   ├── ks_q.csv
│   ├── output/
│   │   ├── corpus_stats.csv / .png
│   │   ├── genres_{RSI,RTS,SRF}.csv, genres_full.txt
│   │   ├── monthly_sentiment.csv / .parquet
│   │   └── sentiment_timeseries.png
│   ├── processed/                           (gitignored: folds.pkl; tracked: tuning_fold_reservation.json)
│   ├── raw/                                  (gitignored, present locally: articles.duckdb, 4.1 GB)
│   ├── retail_categories_definitions_eng.xlsx
│   ├── sentiment_crosscheck.ipynb
│   ├── sentiment_local.ipynb
│   ├── unemployment_rate.ipynb
│   └── unemployment_total_monthly.csv
├── gpi_sequence_lstm_mamba.ipynb
├── gpi_tabular_lgbm_mlp.ipynb
├── gpi_tft.ipynb
├── lightning_logs/                          (gitignored, present locally; PyTorch Lightning run logs)
├── lstm.ipynb
├── mamba.ipynb
├── models.ipynb
├── models_pairwise_significance.ipynb
├── news_sentiment_appendix.ipynb
├── openapi/srgssr-articles-v2.yaml
├── output/appendix_news/                    (Table 7 and Figure 8 generated artifacts)
├── pipeline_master_models.ipynb
├── environment.yml                          (best-effort conda/mamba environment spec)
├── pyproject.toml
├── pytest.ini
├── requirements.txt                         (best-effort pip environment spec)
├── results/                                  (~13 GB on disk incl. gitignored checkpoints; see §3)
├── sarimax.ipynb
├── scripts/
│   ├── crawl.py
│   └── transform_april.py
├── shap_lstm.ipynb
├── shap_mamba.ipynb
├── shap_mlp_lgbm.ipynb
├── shap_tft.ipynb
├── src/
│   ├── srgssr_articles/{__init__.py, auth.py, client.py, settings.py}
│   └── thesis_srgssr_articles_tests.egg-info/   (build artifact)
├── tests/                                    (lightweight SRG SSR API-client pytest suite)
├── tft.ipynb
├── tft_tuning.ipynb
├── thesis_figures_rq2_rq3.ipynb
├── training_log_analysis.ipynb
├── tuning.ipynb
├── wandb/                                   (gitignored, present locally, ~1.8 GB; offline W&B run logs)
└── README_v2.md
```

Not present anywhere in the repository (tracked or untracked): `Makefile`, `dvc.yaml`,
`Snakefile`, `*.smk`, Airflow/Prefect DAG files, `Pipfile`, `setup.py`/`setup.cfg`
at the repository root, `.python-version`.

---

## 2. Scripts, notebooks, and configs — one-line descriptions (from headers/contents, not filenames)

| File | Type | Description (derived from code, not guessed) |
|---|---|---|
| `pyproject.toml` | config | Build config for the `thesis-srgssr-articles-tests` package only (`src/srgssr_articles`); declares `requests`, `pydantic`, `python-dotenv`, `pytest`, `schemathesis`, `hypothesis` as dependencies; Python `>=3.10`. Does **not** cover the data-science/modeling stack used by the rest of the repo. |
| `data/CPI_extract.ipynb` | notebook | Reads `LIK_CPI-d-05.02.66.xlsx` (BFS CPI index sheet `INDEX_m`) and extracts a date/value series. |
| `data/CSI.ipynb` | notebook | Reads `ks_q.csv` (SECO Consumer Sentiment Index, quarterly) for initial inspection. |
| `data/EDA_3.ipynb` | notebook | Personal/coursework EDA notebook; markdown header gives author name, student ID, submission date 23.03.2026, and a narrative description of all modalities. |
| `data/google_trends_category_mapping.ipynb` | notebook | Maps BFS SRTTI retail subcategories to Google Trends categories via `sentence-transformers/all-MiniLM-L6-v2` cosine similarity (writes `bfs_to_gt_mapping.csv`); after manual review (`bfs_to_gt_mapping_adj.csv`), retrieves monthly Google Trends series for the selected categories via `pytrends`, drops a `Watches` duplicate column, and writes `gt_monthly_ch.csv`. Computes (but does not persist outside the notebook) a PCA-based alternative aggregate; the actual production aggregate (`google_trends_agg`) is the per-category z-score mean computed fold-locally inside `pipeline_master_models.ipynb`, not this notebook's PCA factor. |
| `data/kof_data.ipynb` | notebook | Pulls a KOF economic sentiment index series from the public KOF API; not referenced as an input to the forecasting dataset (`pipeline_master_models.ipynb` does not read a KOF file). Exploratory only. |
| `data/sentiment_crosscheck.ipynb` | notebook | Manual/visual spot-check tool: samples scored articles from `data/raw/articles.duckdb` (table `articles_sentiment_new`) and renders them with sentiment-class color coding for human review. |
| `data/sentiment_local.ipynb` | notebook | Loads `clapAI/mmBERT-small-multilingual-sentiment`, scores articles in `articles_clean_april` (DuckDB table), aggregates to a monthly compound-sentiment series, and writes `data/output/monthly_sentiment.csv` / `.parquet` and `data/output/sentiment_timeseries.png`. |
| `data/unemployment_rate.ipynb` | notebook | Reads `je-d-03.03.02.05.xlsx` (BFS/SECO registered-unemployment workbook). |
| `data/Target/dataloader_time_series_target.py` | script | Loads the BFS `.px` cube (`px-x-0603020000_101.px`) via `pyaxis`, coerces values to numeric, and (when run as `__main__`) writes `target_data_raw.csv`. |
| `data/Target/target_variable.ipynb` | notebook | Reads `target_data_raw.csv` for inspection/cleaning into the SRTTI target series. |
| `scripts/crawl.py` | script | SRG SSR Articles API crawler. Authenticates via `srgssr_articles.auth.OAuthClientCredentials`, paginates the API, writes raw articles into `data/raw/articles.duckdb` (table `articles`), checkpoints crawl cursors per publisher into `data/checkpoints/{SRF,RTS,RSI}.json`, and logs to `data/crawl.log`. |
| `scripts/transform_april.py` | script | Cleans/filters the raw article corpus into `articles_clean_april`: applies a per-publisher hard-news genre allow/deny list (`SRF_INCLUDE_PREFIXES`/`EXCLUDE_PREFIXES`, similarly for RTS/RSI), a Bieri-style keyword filter (with terms given for German/French/Italian), and a minimum word-count filter of 200 words (`if wc < 200: skip`). Writes results to a DuckDB table, not to CSV. |
| `src/srgssr_articles/{client,auth,settings}.py` | package | Thin OAuth2 client-credentials HTTP client for the SRG SSR Articles API, used by `scripts/crawl.py`. |
| `openapi/srgssr-articles-v2.yaml` | config | OpenAPI 3.0.3 spec stub for the SRG SSR Articles v2 API; largely boilerplate template text, not a fully filled-in contract. |
| `pipeline_master_models.ipynb` | notebook | Builds the canonical monthly merged dataset in-memory (`load_data()`, joining target, CPI, consumer sentiment, unemployment, Google Trends aggregate, news sentiment), adds seasonal/calendar features, constructs Track A/B rolling-origin folds with fold-local lagging/scaling for both tabular and sequence formats, and contains 15 numbered inline validation-test cells (`#test1`…`#test12` with sub-letters `4b`,`4c`,`7b`; 15 cells total) guarding against leakage, temporal misalignment, and shape/dimension errors. Persists `data/processed/folds.pkl` and `data/processed/tuning_fold_reservation.json`. The merged monthly dataframe itself is **not** saved to disk as a standalone CSV/parquet — only the fold-windowed pickle is persisted. |
| `tuning.ipynb` | notebook | Optuna (TPE sampler, seed 42) hyperparameter search for LightGBM, MLP, LSTM, and Mamba-inspired models on the reserved tuning folds (18 Track A / 19 Track B, loaded from `tuning_fold_reservation.json`); writes `*_best_params_{track}_{modality_set}.json` files to `results/`. |
| `tft_tuning.ipynb` | notebook | Optuna hyperparameter search specifically for the TFT model; writes `tft_best_params_*.json` and `tft_tuning_summary.csv` / `tft_tuning_trials_*.csv`. |
| `models.ipynb` | notebook | Trains/evaluates Seasonal Naïve, SARIMA, LightGBM, and MLP across both tracks and all modality sets; computes SHAP for LightGBM (`shap.TreeExplainer`) and MLP (`shap.KernelExplainer`) inline; writes `naive_results_track_{a,b}.csv`, `sarima_results.csv`, `lgbm_results*.csv`, `mlp_results*.csv`, `lgbm_shap*.csv`, `mlp_shap*.csv`, `benchmark_summary_tabular.csv`. |
| `sarimax.ipynb` | notebook | Trains/evaluates SARIMAX models across both tracks and all modality sets using a grid of (p,d,q)×(P,D,Q,s) orders with modality-set-specific exogenous regressors; assembles a cross-model benchmark tabular summary (`benchmark_summary_tabular_V2.csv`); writes `sarimax_results.csv`, `sarimax_selected_orders.csv`, `sarimax_order_audit.csv` (→ Table 14), and `results/sensitivity/sarimax_common_convergence_{origin_deltas,coverage,inference_raw,sensitivity_report}.csv`. |
| `lstm.ipynb` | notebook | Trains/evaluates the LSTM sequence model (`LSTMWithFutureKnown`) across tracks/modality sets with fixed seeds; writes `lstm_results*.csv`, `lstm_summary*.csv`, `lstm_per_horizon*.csv`, `lstm_run_diagnostics.csv`. Logs to W&B in offline mode. |
| `mamba.ipynb` | notebook | Trains/evaluates the Mamba-inspired gated sequence model analogously to `lstm.ipynb`. |
| `tft.ipynb` | notebook | Trains/evaluates the Temporal Fusion Transformer via `pytorch_forecasting`; writes `tft_results*.csv`, `tft_summary*.csv`, `tft_interpretability*.csv`, `tft_attention.csv`, `tft_checkpoint_manifest.csv`. Contains a `FORCE_TFT_CHECKPOINT_RERUN` flag for regenerating permanent checkpoints. |
| `shap_lstm.ipynb`, `shap_mamba.ipynb`, `shap_tft.ipynb` | notebooks | Post-hoc `shap.GradientExplainer` attribution for the respective sequence model, reloading saved checkpoints; write `*_shap_benchmark_only.csv`, `*_shap_seed_stability.csv`, `*_shap_sign_agreement.csv`, `*_shap_failures.json`. |
| `shap_mlp_lgbm.ipynb` | notebook | Cross-checks/reconciles `lgbm_shap_benchmark_only.csv` and `mlp_shap_benchmark_only.csv` key coverage and writes `tabular_lgbm_mlp_*agreement*.csv`, `tabular_shap_feature_summary.csv`. |
| `SHAP_summary.ipynb` | notebook | Aggregates all per-model SHAP CSVs into group-level shares (`shap_group_importance_summary.csv`, `shap_model_group_share_wide.csv`, `shap_external_modality_share.csv`, `shap_feature_group_map*.csv`, seed-stability and sign-agreement summaries). Archives a prior ("pre structural split") result set into `results/archive_pre_structural_split/`. |
| `gpi_tabular_lgbm_mlp.ipynb` | notebook | Grouped Permutation Importance for LightGBM/MLP: reloads checkpoints, perturbs feature groups using `N_rep=50` seeds and same-fold training-pool donor replacement; writes `gpi_lgbm_benchmark_only.csv`, `gpi_mlp_benchmark_only.csv` (both match the `.gitignore` pattern `results/gpi_*_benchmark_only.csv` and are **not tracked**), failure logs, `gpi_run_status.json` (tracked). |
| `gpi_sequence_lstm_mamba.ipynb` | notebook | GPI for LSTM and Mamba-inspired sequence models, analogous perturbation design; writes `gpi_lstm_target_rescaled_benchmark_only.csv`, `gpi_mamba_target_rescaled_benchmark_only.csv` (both **not tracked**, same gitignore pattern). |
| `gpi_tft.ipynb` | notebook | GPI for TFT, reconstructing the TFT dataset/checkpoint loading logic; writes `gpi_tft_benchmark_only.csv` (**not tracked**, same gitignore pattern). |
| `GPI_summary.ipynb` | notebook | Aggregates all per-model GPI CSVs with Wilcoxon/sign tests and Benjamini–Hochberg adjustment; writes `gpi_group_contribution_{summary,inference,by_horizon}.csv`, `gpi_model_family_summary.csv`, `shap_gpi_joined_group_summary.csv`. |
| `analysis_modality_ablation.ipynb` | notebook | Computes paired ΔASE between modality-set configurations with percentile bootstrap CIs, Wilcoxon/sign tests, and Benjamini–Hochberg adjustment; also computes the overall/common-time benchmark error-metric tables and the common-time Track A vs Track B paired inference. Writes `benchmark_error_metrics_*.csv`, `modality_ablation_*.csv`, `results/common_time_inference/*.csv`, `figure_structural_mase_track_comparison_common_time_ci.csv`, and `results/figures/fig_structural_mase_track_comparison_common_time_ci.png` (Figure 2). |
| `models_pairwise_significance.ipynb` | notebook | Cross-model fold-level MASE reconciliation and pairwise significance testing (baselines vs. learned models) under Benjamini–Hochberg adjustment; writes `results/table2_significance/{table2_fold_level_mase,table2_reproduction_check,table2_pairwise_wilcoxon_sign_tests,appendix_table2_pairwise_tests}.csv`. |
| `compare_shap_ablation_gpi.ipynb` | notebook | Joins ablation, SHAP, and GPI evidence into combined tables/figures; writes `results/evidence_comparison_*.csv` and `results/figures/evidence_comparison/*.png`. |
| `appendix_tables_EDA.ipynb` | notebook | Builds the Appendix A.3 descriptive/stationarity/correlation tables and Figure 1; writes `appendix_outputs_csv/A1_*.csv` … `A33_*.csv` and `results/figures/fig1_time_series_raw_units.png`. |
| `news_sentiment_appendix.ipynb` | notebook | Builds the Appendix A.2 news-corpus tables and Figure 8 from `data/raw/articles.duckdb` over 2013–2025; writes `output/appendix_news/appendix_news_corpus_summary*.csv`, `appendix_news_monthly_counts_sentiment.csv/.tex`, and `fig_news_monthly_counts_sentiment_by_publisher_strong.png/.pdf`. |
| `thesis_figures_rq2_rq3.ipynb` | notebook | Generates the RQ2/RQ3 main-text figures (modality-ablation forest plots, SHAP group-share stacked bars, SHAP external-share, SHAP stability forest, SHAP sign-agreement) into `results/figures/`. |
| `training_log_analysis.ipynb` | notebook | Two-cell notebook. **Cell 1**: parses offline W&B run directories under `wandb/` (gitignored, 1.8 GB) and writes `results/mlp_wandb_summary.csv`, `results/wandb_{lstm,mamba}_epoch_rows.csv`, and (via a corrected per-epoch extractor) `results/wandb_tft_epoch_rows_corrected.csv` (all tracked; un-ignored via explicit `!` negation rules in `.gitignore`). The legacy `results/wandb_tft_epoch_rows.csv` was produced by an earlier step-based extractor that over-counted TFT epochs; it is superseded by `wandb_tft_epoch_rows_corrected.csv` and is no longer consumed by cell 2. **Cell 2**: reads the tracked CSVs and the benchmark-metric CSVs, then generates all four model-group training-diagnostic figure sets — Figure 9 (LSTM: `fig_lstm_loss_curves`, `fig_lstm_epochs_to_earlystop`), Figure 10 (Mamba: `fig_mamba_loss_curves`, `fig_mamba_epochs_to_earlystop`), Figure 11 (MLP: `fig_mlp_iterations_to_convergence`, `fig_mlp_final_train_mse`), Figure 12 (TFT: `fig_tft_loss_curves`, `fig_tft_epochs_to_earlystop`, using `wandb_tft_epoch_rows_corrected.csv`) — plus a non-CI structural-MASE variant (`fig_structural_mase_track_comparison_common_time.png`, distinct from thesis Figure 2) and several benchmark-metric summary figures. When an epoch-rows CSV is absent, cell 2 writes an honest "no data" placeholder rather than fabricating curves. Figures 9–11 are fully reproducible from a fresh clone; Figure 12 requires `wandb_tft_epoch_rows_corrected.csv` (tracked). Cell 1 only needs to be re-run to refresh the extracted data after a new training run. |
| `tft_tuning.ipynb` vs `tuning.ipynb` | — | Two separate tuning notebooks: `tuning.ipynb` covers LightGBM/MLP/LSTM/Mamba-inspired; `tft_tuning.ipynb` covers TFT only. Not duplicates — each is canonical for its own model subset. |

---

## 3. Datasets — presence and rough size

| Path | Role | Present in working tree? | Tracked by git? | Size |
|---|---|---|---|---|
| `data/LIK_CPI-d-05.02.66.xlsx` | Raw BFS CPI workbook | Yes | Yes | 5.5 MB |
| `data/je-d-03.03.02.05.xlsx` | Raw BFS/SECO unemployment workbook | Yes | Yes | 656 KB |
| `data/Target/px-x-0603020000_101.px` | Raw BFS SRTTI PX-cube | Yes | Yes | (tracked) |
| `data/Target/target_data_raw.csv` | Extracted raw target series | Yes | Yes | (tracked) |
| `data/Target/retail_sales_real.csv` | Cleaned target series feeding `pipeline_master_models.ipynb` | Yes | Yes | (tracked) |
| `data/ks_q.csv` | Raw SECO Consumer Sentiment Index | Yes | Yes | 413 KB |
| `data/consumer_sentiment_monthly.csv` | Forward-filled monthly CSI feeding the pipeline | Yes | Yes | (tracked) |
| `data/cpi_series.csv` | Processed CPI/YoY-inflation series feeding the pipeline | Yes | Yes | (tracked) |
| `data/unemployment_total_monthly.csv` | Processed unemployment series feeding the pipeline | Yes | Yes | (tracked) |
| `data/retail_categories_definitions_eng.xlsx` | BFS retail category taxonomy (for GT mapping) | Yes | Yes | 11 KB |
| `data/bfs_to_gt_mapping.csv` / `_adj.csv` | Candidate / manually reviewed SRTTI↔GT mapping | Yes | Yes | ~17 KB each |
| `data/gt_monthly_ch.csv` | Raw monthly Google Trends series, 28 categories | Yes | Yes | 39.6 KB |
| `data/gt_monthly_ch_standardized*.csv` | Standardized GT variants used in exploratory EDA | Yes | Yes | small |
| `data/raw/articles.duckdb` | Raw SRG SSR article corpus (DuckDB, table `articles`) | Yes (local only) | **No** (`*.duckdb` gitignored) | 4.1 GB |
| `data/output/monthly_sentiment.csv` / `.parquet` | Monthly aggregated news-sentiment series feeding the pipeline | Yes | Yes | (tracked) |
| `data/output/genres_{RSI,RTS,SRF}.csv`, `genres_full.txt`, `corpus_stats.csv/.png` | News-corpus genre/stat exploration outputs | Yes | Yes | small |
| `data/checkpoints/{RSI,RTS,SRF}.json` | Crawler resume-cursor checkpoints (pagination cursor, page count, date range) | Yes | Yes | small |
| `data/crawl.log` | Crawl run log | Yes | Yes | 142 KB |
| `data/processed/folds.pkl` | Canonical rolling-origin fold structure (tabular + sequence views, all tracks/modality sets) | Yes (local only) | **No** (gitignored) | 168 MB |
| `data/processed/tuning_fold_reservation.json` | Reserved tuning-fold indices per track | Yes | Yes | 365 B |
| `output/appendix_news/*` | Appendix A.2 news-corpus tables/figures | Yes | Yes | small–medium |
| `appendix_outputs_csv/*` | Appendix A.3 descriptive/stationarity/correlation CSVs | Yes | Yes | small |
| `results/*.csv`, `results/*.json` | Model results, SHAP, GPI, ablation, significance outputs | Yes | Yes (most) | small–medium each |
| `results/gpi_*_benchmark_only.csv` (e.g. `gpi_lgbm_benchmark_only.csv`, `gpi_mlp_benchmark_only.csv`, `gpi_lstm_target_rescaled_benchmark_only.csv`, `gpi_mamba_target_rescaled_benchmark_only.csv`, `gpi_tft_benchmark_only.csv`) | Raw per-model GPI perturbation outputs | Yes (local only) | **No** (matches `.gitignore` pattern `results/gpi_*_benchmark_only.csv`) | not measured |
| `results/figures/**` | Generated figures (PNG/PDF) | Yes | Yes | small each |
| `results/{lgbm,lstm,mamba,mlp,tft}_checkpoints/` | Saved model checkpoints used by SHAP/GPI notebooks | Yes (local only) | **No** (gitignored) | not measured (excluded from inventory walk) |
| `results/gpi_*_partials/`, `results/lstm_shap_partials/`, `results/mamba_shap_partials/` | Resumable intermediate partial files | Local only, intermittently present | **No** (gitignored) | n/a |
| `results/wandb_{lstm,mamba}_epoch_rows.csv` | Intermediate W&B epoch-loss rows extracted by `training_log_analysis.ipynb` cell 1; consumed by cell 2 to generate Figures 9 and 10 | Yes | **Yes** (un-ignored via `!` negation rules in `.gitignore` after the `results/wandb*` block pattern) | 17–18 MB each |
| `results/wandb_tft_epoch_rows_corrected.csv` | Corrected per-epoch TFT extraction produced by `training_log_analysis.ipynb` cell 1 using a corrected extractor (epoch-keyed, not step-keyed); consumed by cell 2 to generate Figure 12 | Yes | **Yes** (un-ignored via `!` negation in `.gitignore`) | ~17 MB |
| `results/wandb_tft_epoch_rows.csv` | Legacy step-based TFT extraction; superseded by `wandb_tft_epoch_rows_corrected.csv` (the step-based extractor over-counted epochs). No longer consumed by cell 2. Retained in the tracked tree for reference only. | Yes | **Yes** | ~17 MB |
| `results/mlp_wandb_summary.csv` | Intermediate MLP per-run convergence summary extracted by `training_log_analysis.ipynb` cell 1; consumed by cell 2 to generate Figure 11 | Yes | **Yes** (not matched by `results/wandb*` because the filename starts with `mlp_`) | 380 KB |
| `wandb/` | Offline W&B run logs (multiple `offline-run-*` dirs) | Yes (local only) | **No** (gitignored) | 1.8 GB |
| `lightning_logs/` | PyTorch Lightning per-run logs (`version_*`) | Yes (local only) | **No** (gitignored) | 2.4 GB |
| `.env` | SRG SSR API credentials (`SRGSSR_BASE_URL`, `SRGSSR_OAUTH_TOKEN_URL`, `SRGSSR_OAUTH_CLIENT_ID`, `SRGSSR_OAUTH_CLIENT_SECRET` — all four read by tracked code via `src/srgssr_articles/settings.py`; `SRGSSR_ARTICLES_API_KEY` is present in the local `.env` but is not read by any tracked script) | Yes (local only) | **No** (gitignored) | n/a |

Note: `results/` totals roughly 13 GB on disk locally (including gitignored
checkpoints), but the git-tracked portion of `results/` (CSV/JSON/PNG/PDF outputs) is
much smaller. No precise tracked-only size was computed.

Note on GPI outputs specifically: the raw per-model `results/gpi_*_benchmark_only.csv`
files are generated locally by the GPI notebooks and are not tracked by git (see row
above). The aggregate GPI summaries derived from them — `results/gpi_group_contribution_*.csv`,
`results/gpi_model_family_summary.csv`, `results/gpi_*.metadata.json`,
`results/gpi_*_failures.json`, `results/gpi_run_status.json` — **are** tracked.

---

## 4. Output directories referenced by code

- `results/` — all model results, SHAP, GPI, ablation, significance, and figure outputs (see §3).
- `results/figures/` — all main-text figures and per-model training-diagnostic figures.
- `results/figures/evidence_comparison/` — SHAP/GPI/ablation comparison heatmaps and scatter plots.
- `results/table2_significance/` — Table 2 reproduction check and pairwise significance tests.
- `results/common_time_inference/` — common-time Track A vs Track B paired inference.
- `results/archive_pre_structural_split/` — archived prior SHAP result set (created by `SHAP_summary.ipynb`'s archive cell).
- `results/{lgbm,lstm,mamba,mlp,tft}_checkpoints/` — saved model checkpoints (gitignored).
- `results/tft_shap_partials/` — per-seed partial TFT SHAP CSVs (tracked).
- `data/processed/` — canonical fold structure and tuning-fold reservation.
- `data/output/` — monthly news-sentiment series and corpus exploration outputs.
- `output/appendix_news/` — Appendix A.2 tables/figures.
- `appendix_outputs_csv/` — Appendix A.3 tables.

---

## 5. Environment specification

- The repository now includes best-effort environment specifications:
  - `requirements.txt`
  - `environment.yml`
- These files were reconstructed from `pyproject.toml`, Python imports, notebook
  imports inspected as JSON, and the restored pytest suite. Exact package versions
  were not pinned in the original project, so the files should be treated as
  practical starting points rather than fully locked reproducibility environments.
  Minor version adjustments may still be required, especially for `torch`,
  `lightning`, `pytorch-forecasting`, and the NLP stack.
- `pyproject.toml` remains the package metadata for the SRG SSR API-client package
  under `src/srgssr_articles`.
- The only Python version evidence found is notebook kernel metadata
  (`language_info.version = "3.13.5"` in `models.ipynb`'s saved kernel info) and
  `pyproject.toml`'s `requires-python = ">=3.10"` for the API-client sub-package.
  These are not necessarily the same environment.
- `.vscode/settings.json` sets `python-envs.defaultEnvManager`/`defaultPackageManager`
  to `ms-python.python:conda`, suggesting a personal conda environment was used. The
  current `environment.yml` is best-effort, not an original conda lock/export.
- `wandb/offline-run-*/files/requirements.txt` files exist (auto-generated W&B run
  snapshots of the *active* environment at training time). These are run artifacts,
  not a maintained project environment spec.

---

## 6. Tests

- A lightweight pytest suite is present under `tests/` for the SRG SSR API-client
  package. Normal tests are offline and pass with `pytest -q`. Live API tests are
  marked separately, skipped by default, and can be run with `pytest -q --run-live`
  when the required SRG SSR credentials are available.
- At the time of this inventory update, `pytest -q` returned `5 passed, 4 skipped`.
- The pytest suite does not validate the thesis modeling notebooks or the full
  forecasting pipeline. The thesis's pipeline validation checks remain inline cells
  inside `pipeline_master_models.ipynb`.
- **The "15 automated validation tests" referenced in the thesis (§3.6 Pipeline
  Validation)** are 15 inline assertion/sanity-check code cells inside
  `pipeline_master_models.ipynb`, identified by their leading comments:
  `#test1`, `#test2`, `#test3`, `#test4`, `#test4b`, `#test4c`, `#test5`, `#test6`,
  `#test7`, `#test7b`, `#test8`, `#test9`, `#test10`, `#test11`, `#test12` (cells 22–36
  of that notebook as currently saved). They run as part of executing the notebook
  end-to-end; there is no standalone `pytest`-style command to run only these checks.

---

## 7. W&B / Optuna / Hydra / MLflow artifacts

- **Weights & Biases**: `wandb/` directory present locally (gitignored), containing
  multiple `offline-run-<timestamp>-<id>/` directories (run logs from `WANDB_MODE=offline`,
  set in `lstm.ipynb`, `mamba.ipynb`, `tft.ipynb`, `tft_tuning.ipynb`, `gpi_tft.ipynb`).
  No online W&B project/entity configuration found in the repository (no `wandb login`
  artifacts, no `WANDB_PROJECT`/`WANDB_ENTITY` declared in tracked files).
  `training_log_analysis.ipynb` (cell 1) parses this directory.
- **Optuna**: used inline in `tuning.ipynb` and `tft_tuning.ipynb` (`import optuna`,
  TPE sampler, `optuna.logging.set_verbosity(optuna.logging.WARNING)`). No separate
  Optuna storage/db file or `optuna-dashboard` config found; studies appear to be
  run in-memory per notebook execution, with only the resulting best-parameter JSON
  files persisted (`results/*_best_params_*.json`).
- **Hydra**: no Hydra configuration found anywhere in the repository.
- **MLflow**: no MLflow configuration or `mlruns/` directory found.
- **Hypothesis** (the property-testing library, distinct from research hypotheses):
  `.hypothesis/` cache directory is tracked in git and may be updated by the restored
  pytest suite's use of the `hypothesis`/`schemathesis` packages for API contract
  fuzzing. Generated cache changes should generally not be committed.

---

## 8. Tables and Figures — generator map

See `README_v2.md` §7 for the full table. Summary of method used: grep across all
notebook `source` cells for the literal output filenames, cross-checked against
`results/`, `appendix_outputs_csv/`, and `output/appendix_news/` directory listings,
and against descriptive text inside the notebooks (markdown cells, comments,
docstrings). Every "FOUND" entry below was confirmed by locating the exact `to_csv`/
`savefig` call (or, for hand-authored content, by confirming no such call exists
anywhere in the tracked tree). Table and figure numbers are verified against the
final thesis PDF.

| Item | Status | Generator | Output |
|---|---|---|---|
| Table 1 — Dataset Overview | NOT FOUND (no generator) | — | Hand-authored in LaTeX from underlying per-modality notebooks; no script produces this table as a CSV/TeX artifact. |
| Figure 1 — Overview of Monthly Time Series | FOUND | `appendix_tables_EDA.ipynb` | `results/figures/fig1_time_series_raw_units.png` |
| Table 2 — MASE by Track/Modality/Model | FOUND | `models_pairwise_significance.ipynb` | `results/table2_significance/table2_reproduction_check.csv` |
| Figure 2 — Structural-Only Mean MASE | FOUND | `analysis_modality_ablation.ipynb` | `results/figure_structural_mase_track_comparison_common_time_ci.csv`; `results/figures/fig_structural_mase_track_comparison_common_time_ci.png` |
| Figure 3 — SHAP Group Shares, Track A | FOUND | `thesis_figures_rq2_rq3.ipynb` | `results/figures/fig_shap_group_share_track_a.png` |
| Figure 4 — SHAP Group Shares, Track B | FOUND | `thesis_figures_rq2_rq3.ipynb` | `results/figures/fig_shap_group_share_track_b.png` |
| Figure 5 — Modality Ablation, Track A | FOUND | `thesis_figures_rq2_rq3.ipynb` | `results/figures/fig_modality_forest_track_a.png` |
| Figure 6 — Modality Ablation, Track B | FOUND | `thesis_figures_rq2_rq3.ipynb` | `results/figures/fig_modality_forest_track_b.png` |
| Table 3 — Aggregate GPI by Feature Group | FOUND | `GPI_summary.ipynb` | `results/gpi_group_contribution_summary.csv` |
| Figure 7 — GPI with SHAP Attribution, Structural Groups | FOUND | `compare_shap_ablation_gpi.ipynb` | `results/figures/evidence_comparison/evidence_comparison_structural_groups_heatmap.png` |
| Table 4 — SRTTI↔GT Category Mapping | FOUND (partial) | `data/google_trends_category_mapping.ipynb` produces the candidate mapping (`data/bfs_to_gt_mapping.csv`); the final manually-reviewed mapping is `data/bfs_to_gt_mapping_adj.csv` | No script assembles the exact printed table; it is transcribed from `bfs_to_gt_mapping_adj.csv` after manual review. |
| Table 5 — Publisher Genre Filters | NOT FOUND (no generator; source constants exist) | `scripts/transform_april.py` (`SRF_INCLUDE_PREFIXES`/`EXCLUDE_PREFIXES`, similarly for RTS/RSI) | No script renders these constants into a table; manually transcribed. |
| Table 6 — Publisher Keyword Filters | NOT FOUND (no generator; source constants exist) | `scripts/transform_april.py` (Bieri-style keyword lists per language) | Same caveat as Table 5. |
| Table 7 — News Corpus Size Before and After Filtering | FOUND | `news_sentiment_appendix.ipynb` | `output/appendix_news/appendix_news_corpus_summary.csv`, `appendix_news_corpus_summary_by_publisher.csv` |
| Figure 8 — Monthly Article Counts/Sentiment by Publisher | FOUND | `news_sentiment_appendix.ipynb` | `output/appendix_news/fig_news_monthly_counts_sentiment_by_publisher_strong.png/.pdf` |
| Table 8 — Descriptive Statistics | FOUND | `appendix_tables_EDA.ipynb` | `appendix_outputs_csv/A1_descriptive_statistics_raw_units.csv` |
| Table 9 — ADF Stationarity Tests | FOUND | `appendix_tables_EDA.ipynb` | `appendix_outputs_csv/A2_adf_stationarity.csv` |
| Table 10 — Contemporaneous Correlations | FOUND | `appendix_tables_EDA.ipynb` | `appendix_outputs_csv/A31_corr_all_2013_2025.csv`, `A31_corr_structural_2004_2025.csv` |
| Table 11 — Lead–Lag Correlations, Levels | FOUND | `appendix_tables_EDA.ipynb` | `appendix_outputs_csv/A32_lead_lag_levels.csv` |
| Table 12 — Lead–Lag Correlations, First Differences | FOUND | `appendix_tables_EDA.ipynb` | `appendix_outputs_csv/A33_lead_lag_first_differences.csv` |
| Table 13 — Classical Baseline Model Specifications | NOT FOUND (no combined generator) | Seasonal-naïve and SARIMA specifications are defined in `models.ipynb`; SARIMAX specifications are defined in `sarimax.ipynb`. | No script renders the complete combined thesis table; it is manually assembled from the available baseline code. |
| Table 14 — SARIMAX Order-selection Audit | FOUND | `sarimax.ipynb` | `results/sarimax_order_audit.csv` (tracked) |
| Table 15 — Selected Hyperparameters | FOUND (source files only, no assembler) | `tuning.ipynb` / `tft_tuning.ipynb` → 30 JSON files (`results/{lgbm,mlp,lstm,tft,mamba}_best_params_*.json`) | No script assembles the printed table; it is a manual transcription of all 30 configurations (not a subset). |
| Figure 9 — LSTM Training Diagnostics | FOUND | `training_log_analysis.ipynb` | `results/figures/fig_lstm_loss_curves.png`, `fig_lstm_epochs_to_earlystop.png`; also writes `results/wandb_lstm_epoch_rows.csv`. |
| Figure 10 — Mamba-inspired Training Diagnostics | FOUND | `training_log_analysis.ipynb` | `results/figures/fig_mamba_loss_curves.png`, `fig_mamba_epochs_to_earlystop.png`; also writes `results/wandb_mamba_epoch_rows.csv`. |
| Figure 11 — MLP Convergence Diagnostics | FOUND | `training_log_analysis.ipynb` | `results/figures/fig_mlp_iterations_to_convergence.png`, `fig_mlp_final_train_mse.png`; also writes `results/mlp_wandb_summary.csv`. |
| Figure 12 — TFT Training Diagnostics | FOUND | `training_log_analysis.ipynb` | `results/figures/fig_tft_loss_curves.png`, `fig_tft_epochs_to_earlystop.png`; reads `results/wandb_tft_epoch_rows_corrected.csv` (the corrected per-epoch extraction). The legacy `results/wandb_tft_epoch_rows.csv` is superseded and no longer consumed. |
| Table 16 — Benchmark Coverage | FOUND | `analysis_modality_ablation.ipynb` | `results/benchmark_error_metrics_coverage.csv` |
| Table 17 — Full Forecast Accuracy | FOUND | `analysis_modality_ablation.ipynb` | `results/benchmark_error_metrics_by_model_track_modality.csv` |
| Table 18 — Per-horizon MASE | FOUND | `analysis_modality_ablation.ipynb` | `results/benchmark_error_metrics_by_model_track_modality_horizon.csv` |
| Table 19 — Pairwise Tests for Structural-Only Errors | FOUND | `models_pairwise_significance.ipynb` | `results/table2_significance/appendix_table2_pairwise_tests.csv` |
| Table 20 — Forecast Accuracy in Common-Time Window | FOUND | `analysis_modality_ablation.ipynb` | `results/benchmark_error_metrics_by_model_track_modality_common_time.csv` |
| Table 21 — Paired Common-Origin Track A vs Track B | FOUND | `analysis_modality_ablation.ipynb` | `results/common_time_inference/common_time_trackA_vs_trackB_paired_dm_mbb_ci.csv` |
| Table 22 — Feature-group Definitions | FOUND (manually curated) | manually curated map used throughout SHAP/GPI notebooks | `results/shap_feature_group_map_manual.csv` |
| Table 23 — Full Modality-ablation Inference | FOUND | `analysis_modality_ablation.ipynb` | `results/modality_ablation_summary_inference.csv` |
| Table 24 — Full SHAP Feature-group Shares | FOUND | `SHAP_summary.ipynb` | `results/shap_model_group_share_wide.csv` |
| Table 25 — Full GPI Inference | FOUND | `GPI_summary.ipynb` | `results/gpi_group_contribution_inference.csv` |
| Table 26 — External-modality Evidence Comparison | FOUND | `compare_shap_ablation_gpi.ipynb` | `results/evidence_comparison_external_modalities.csv` |
| Table 27 — SHAP–GPI Quadrant Summary | FOUND | `compare_shap_ablation_gpi.ipynb` | `results/evidence_comparison_shap_gpi_quadrants.csv` |
| Figure 13 — External-Modality Evidence Heatmap | FOUND | `compare_shap_ablation_gpi.ipynb` | `results/figures/evidence_comparison/evidence_comparison_external_modalities_heatmap.png` |
| Figure 14 — SHAP vs. GPI Scatter | FOUND | `compare_shap_ablation_gpi.ipynb` | `results/figures/evidence_comparison/evidence_comparison_shap_vs_gpi_scatter_track_A.png`, `..._track_B.png` |

---

## 9. Other notable findings

- `.env` exists locally (gitignored) with SRG SSR API credential variable names only
  (values not inspected/printed): `SRGSSR_BASE_URL`, `SRGSSR_OAUTH_TOKEN_URL`,
  `SRGSSR_OAUTH_CLIENT_ID`, `SRGSSR_OAUTH_CLIENT_SECRET` (all four read by tracked
  code via `src/srgssr_articles/settings.py`), and `SRGSSR_ARTICLES_API_KEY`
  (present in the local `.env` but not read by any tracked script).
- No `LICENSE` file anywhere in the repository.
- `.github/workflows/` directory exists but is empty — no CI is configured.
- `data/sentiment_local.ipynb` cell 1 runs `!pip install -q duckdb transformers torch
  sentencepiece pyarrow pandas` inline. This was an ad hoc notebook-level install
  line; the current reusable environment specs are `requirements.txt` and
  `environment.yml`.
- Random seeds: `lstm.ipynb` and `mamba.ipynb` both set `seed = 42`,
  `torch.manual_seed(seed)`, `np.random.seed(seed)` in their third cell. TFT SHAP
  partials are stored per seed (`tft_shap_partials/*_seed42.csv`, `_seed43`, `_seed44`),
  consistent with the thesis's statement of a fixed seed set across runs for the
  stochastic models. `tuning.ipynb` uses Optuna with a TPE sampler; the thesis states
  this sampler is seeded with 42 (consistent with the Appendix B notes about
  byte-identical startup-phase trials across modality sets).
