from pathlib import Path
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import defaultdict

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
WANDB_DIR = ROOT / "wandb"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_TZ = ZoneInfo("Europe/Amsterdam")

# =============================================================================
# CANONICAL MODEL MAPPING
# =============================================================================

MODEL_ALIASES = {
    "naive":    "naive",
    "lgbm":     "lgbm",
    "lightgbm": "lgbm",
    "mlp":      "mlp",
    "lstm":     "lstm",
    "lstm_fk":  "lstm",
    "mamba":    "mamba",
    "mamba_fk": "mamba",
    "tft":      "tft",
    "sarima":   "sarima",
    "sarimax":  "sarimax",
}

def canonical_model_name(x):
    if x is None:
        return None
    return MODEL_ALIASES.get(str(x).strip().lower())

# =============================================================================
# RUN SELECTION
# =============================================================================

RUN_SPECS = {
    "mlp": {
        "mode": "window",
        "start": datetime(2026, 4, 30, 15, 0, tzinfo=LOCAL_TZ),
        "end": None,
        "label": "MLP (Apr 30, >= 15:00)",
    },
    "lstm": {
        "mode": "window",
        "start": datetime(2026, 4, 25, 0, 0, tzinfo=LOCAL_TZ),
        "end": datetime(2026, 4, 26, 0, 0, tzinfo=LOCAL_TZ),
        "label": "LSTM (Apr 25)",
    },
    "mamba": {
        "mode": "window",
        "start": datetime(2026, 4, 26, 0, 0, tzinfo=LOCAL_TZ),
        "end": datetime(2026, 4, 27, 0, 0, tzinfo=LOCAL_TZ),
        "label": "Mamba (Apr 26)",
    },
    "tft": {
        "mode": "window",
        "start": datetime(2026, 5, 14, 0, 0, tzinfo=LOCAL_TZ),
        "end": datetime(2026, 5, 16, 0, 0, tzinfo=LOCAL_TZ),
        "label": "TFT (May 14-15)",
    },
}

# =============================================================================
# HELPERS
# =============================================================================

def get_modified_timestamp(path):
    return datetime.fromtimestamp(Path(path).stat().st_mtime, tz=LOCAL_TZ)

def get_created_timestamp(path):
    st = Path(path).stat()
    ts = getattr(st, "st_birthtime", st.st_mtime)
    return datetime.fromtimestamp(ts, tz=LOCAL_TZ)

def matches_window(ts, spec):
    start = spec.get("start")
    end   = spec.get("end")
    if start is not None and ts < start:
        return False
    if end is not None and ts >= end:
        return False
    return True

def has_epoch_data(rec, model):
    if model == "tft":
        has_train = "train_loss_epoch" in rec or "train_loss_step" in rec
        has_val   = "val_loss" in rec or "val_MAE" in rec
        return has_train or has_val
    return "train_loss" in rec and "val_loss" in rec

def get_train_loss_from_rec(rec, model):
    if model == "tft":
        return rec.get("train_loss_epoch", rec.get("train_loss_step", rec.get("train_loss")))
    return rec.get("train_loss")

def get_val_loss_from_rec(rec, model):
    if model == "tft":
        return rec.get("val_loss", rec.get("val_MAE"))
    return rec.get("val_loss")

# =============================================================================
# PARSER
# =============================================================================

def parse_wandb_binary(path):
    raw = Path(path).read_bytes()
    pattern = re.compile(
        rb'\x12([\x01-\x7f])([\w_]+)\x82\x01([\x01-\x7f])([\x20-\x7e]+)'
    )
    step_data = defaultdict(dict)
    current_step = 0

    for m in pattern.finditer(raw):
        key = m.group(2).decode("utf-8", errors="ignore")
        value = m.group(4).decode("utf-8", errors="ignore").strip()
        try:
            value = float(value)
        except ValueError:
            continue

        if key == "_step":
            current_step = int(value)
        else:
            step_data[current_step][key] = value

    return [{"_step": s, **v} for s, v in sorted(step_data.items())]

def get_model_from_binary(path):
    raw = Path(path).read_bytes()[:4000]
    # TFT must come before LSTM
    for candidate in [b"mamba_fk", b"lstm_fk", b"tft", b"mamba", b"lstm", b"mlp"]:
        if candidate in raw:
            return canonical_model_name(candidate.decode())
    return "unknown"

# =============================================================================
# EXTRACTION
# =============================================================================

def extract_model_runs(target_model, wandb_dir=WANDB_DIR):
    assert target_model in RUN_SPECS, f"Unknown model: {target_model}"
    spec = RUN_SPECS[target_model]

    rows = []
    mlp_rows = []

    for run_dir in sorted(Path(wandb_dir).glob("offline-run-*")):
        wandb_files = list(run_dir.glob("*.wandb"))
        if not wandb_files:
            continue

        wfile = wandb_files[0]
        if wfile.stat().st_size < 100:
            continue

        config_path = run_dir / "files" / "config.yaml"
        config = {}
        model = None

        if config_path.exists():
            try:
                raw_cfg = yaml.safe_load(config_path.read_text()) or {}
                config = {
                    k: (v.get("value", v) if isinstance(v, dict) else v)
                    for k, v in raw_cfg.items()
                    if not str(k).startswith("_")
                }
                model = canonical_model_name(config.get("model"))
            except Exception:
                pass

        if not model:
            model = get_model_from_binary(wfile)

        if model != target_model:
            continue

        run_ts = get_created_timestamp(wfile) if model == "tft" else get_modified_timestamp(wfile)
        if not matches_window(run_ts, spec):
            continue

        history = parse_wandb_binary(wfile)

        if model == "mlp":
            last_n_iter = None
            last_train_loss_final = None
            last_converged = None
            last_fold_idx = None
            last_horizon = None

            for rec in history:
                if "n_iter" in rec:
                    last_n_iter = rec["n_iter"]
                if "train_loss_final" in rec:
                    last_train_loss_final = rec["train_loss_final"]
                if "converged" in rec:
                    last_converged = rec["converged"]
                if "fold_idx" in rec:
                    last_fold_idx = rec["fold_idx"]
                if "horizon" in rec:
                    last_horizon = rec["horizon"]

            if (
                last_n_iter is not None
                or last_train_loss_final is not None
                or last_converged is not None
            ):
                mlp_rows.append({
                    "run_dir": run_dir.name,
                    "run_ts": run_ts.isoformat(),
                    "n_iter": last_n_iter,
                    "train_loss_final": last_train_loss_final,
                    "converged": last_converged,
                    "fold_idx": last_fold_idx,
                    "horizon": last_horizon,
                })
            continue

        epoch_rows = [r for r in history if has_epoch_data(r, model)]
        if not epoch_rows:
            continue

        epoch_steps = sorted({int(r["_step"]) for r in epoch_rows if "_step" in r})
        n_epochs = len(epoch_steps)

        for rec in epoch_rows:
            step = int(rec["_step"])
            train_loss = get_train_loss_from_rec(rec, model)
            val_loss = get_val_loss_from_rec(rec, model)

            rows.append({
                "model": model,
                "run_dir": run_dir.name,
                "run_ts": run_ts.isoformat(),
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "n_epochs": n_epochs,
            })

    return rows, mlp_rows

# =============================================================================
# SAVE
# =============================================================================

def save_extracted_model(target_model):
    print(f"\n=== Extracting {target_model} ===")
    rows, mlp_rows = extract_model_runs(target_model)

    if target_model == "mlp":
        out_csv = RESULTS_DIR / "mlp_wandb_summary.csv"
        df = pd.DataFrame(mlp_rows)
        df.to_csv(out_csv, index=False)
        print(f"Saved -> {out_csv} ({len(df)} rows)")
        return

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / f"wandb_{target_model}_epoch_rows.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved -> {out_csv} ({len(df)} rows, {df['run_dir'].nunique() if not df.empty else 0} runs)")

# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        target = sys.argv[1].strip().lower()
        save_extracted_model(target)
    else:
        for target in ["lstm", "mamba", "tft", "mlp"]:
            save_extracted_model(target)