from pathlib import Path
import re
import gc
import mmap
import sys
import subprocess
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
WANDB_DIR = ROOT / "wandb"
RESULTS_DIR = ROOT / "results"
MLP_OUT = RESULTS_DIR / "mlp_wandb_summary.csv"
LOCAL_TZ = ZoneInfo("Europe/Amsterdam")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_EPOCHS = 250
BATCH_SIZE = 500

# =============================================================================
# MODEL MAPPING
# =============================================================================

MODEL_ALIASES = {
    "naive": "naive",
    "lgbm": "lgbm",
    "lightgbm": "lgbm",
    "mlp": "mlp",
    "lstm": "lstm",
    "lstm_fk": "lstm",
    "mamba": "mamba",
    "mamba_fk": "mamba",
    "tft": "tft",
    "sarima": "sarima",
    "sarimax": "sarimax",
}

def canonical_model_name(x):
    if x is None:
        return None
    return MODEL_ALIASES.get(str(x).strip().lower())

# =============================================================================
# RUN FILTERS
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
        "start": datetime(2026, 5, 1, 0, 0, tzinfo=LOCAL_TZ),
        "end": datetime(2026, 5, 3, 0, 0, tzinfo=LOCAL_TZ),
        "label": "TFT (May 1–2)",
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
    end = spec.get("end")
    if start is not None and ts < start:
        return False
    if end is not None and ts >= end:
        return False
    return True

def get_model_from_binary(path):
    with open(path, "rb") as f:
        header = f.read(4000)

    for candidate in [b"mamba_fk", b"lstm_fk", b"tft", b"mamba", b"lstm", b"mlp"]:
        if candidate in header:
            return canonical_model_name(candidate.decode())

    return None

# =============================================================================
# STREAMING BINARY EXTRACTION
# =============================================================================

def _stream_binary_to_arrays(path, model):
    TRAIN_KEYS = {
        "lstm": {b"train_loss"},
        "mamba": {b"train_loss"},
        "tft": {b"train_loss_epoch", b"train_loss_step"},
    }
    VAL_KEYS = {
        "lstm": {b"val_loss"},
        "mamba": {b"val_loss"},
        "tft": {b"val_loss", b"val_MAE"},
    }
    MLP_KEYS = {b"n_iter", b"train_loss_final", b"converged", b"fold_idx", b"horizon"}

    path = Path(path)
    if path.stat().st_size < 100:
        return None

    pattern = re.compile(
        rb'\x12[\x01-\x7f]([\w_]+)\x82\x01[\x01-\x7f]([\x20-\x7e]+)'
    )

    step_data = {}
    current_step = 0
    mlp_summary = {}

    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for m in pattern.finditer(mm):
                key = m.group(1)
                raw_val = m.group(2).strip()

                try:
                    val = float(raw_val)
                except ValueError:
                    continue

                if key == b"_step":
                    current_step = int(val)
                    continue

                if model == "mlp":
                    if key in MLP_KEYS:
                        mlp_summary[key.decode()] = val
                    continue

                if key in TRAIN_KEYS.get(model, set()):
                    step_data.setdefault(current_step, {})["train"] = val
                elif key in VAL_KEYS.get(model, set()):
                    step_data.setdefault(current_step, {})["val"] = val

    if model == "mlp":
        return mlp_summary if mlp_summary else None

    if not step_data:
        return None

    max_step = max(step_data.keys())
    n = max_step + 1
    train_arr = np.full(n, np.nan, dtype=np.float32)
    val_arr = np.full(n, np.nan, dtype=np.float32)

    for step, d in step_data.items():
        if "train" in d:
            train_arr[step] = d["train"]
        if "val" in d:
            val_arr[step] = d["val"]

    step_data.clear()
    del step_data

    return train_arr, val_arr

# =============================================================================
# MAIN LOADER
# =============================================================================

def load_wandb_runs(
    wandb_dir=WANDB_DIR,
    run_specs=RUN_SPECS,
    skip_first=0,
    max_runs=None,
):
    sums = {
        m: {
            "train_sum": np.zeros((MAX_EPOCHS,), dtype=np.float64),
            "val_sum": np.zeros((MAX_EPOCHS,), dtype=np.float64),
            "train_sq_sum": np.zeros((MAX_EPOCHS,), dtype=np.float64),
            "val_sq_sum": np.zeros((MAX_EPOCHS,), dtype=np.float64),
            "train_count": np.zeros((MAX_EPOCHS,), dtype=np.int32),
            "val_count": np.zeros((MAX_EPOCHS,), dtype=np.int32),
            "n_epochs": [],
            "mlp_summaries": [],
        }
        for m in run_specs.keys()
    }

    # exact target-date restriction
    target_dates = set()
    for spec in run_specs.values():
        start = spec.get("start")
        end = spec.get("end")
        if start is None:
            continue

        d = start.replace(hour=0, minute=0, second=0, microsecond=0)

        if end is None:
            end_d = d + timedelta(days=7)
        else:
            end_d = end.replace(hour=0, minute=0, second=0, microsecond=0)

        # end is exclusive
        while d < end_d:
            target_dates.add(d.strftime("%Y%m%d"))
            d += timedelta(days=1)

    print(f"  Scanning only folders dated: {sorted(target_dates)}")

    n_seen = 0
    n_matched = {m: 0 for m in run_specs.keys()}
    n_matched_total = 0

    for run_dir in sorted(Path(wandb_dir).glob("offline-run-*")):
        n_seen += 1

        try:
            folder_date_str = run_dir.name.split("-")[2][:8]
            if folder_date_str not in target_dates:
                continue
        except Exception:
            continue

        wandb_files = list(run_dir.glob("*.wandb"))
        if not wandb_files:
            continue

        wfile = wandb_files[0]
        if wfile.stat().st_size < 100:
            continue

        model = None
        config_path = run_dir / "files" / "config.yaml"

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

        if model not in run_specs:
            continue

        spec = run_specs[model]
        run_ts = get_created_timestamp(wfile) if model == "tft" else get_modified_timestamp(wfile)
        if not matches_window(run_ts, spec):
            continue

        result = _stream_binary_to_arrays(wfile, model)
        if result is None:
            continue

        # skip and cap
        if n_matched_total < skip_first:
            n_matched_total += 1
            if result is not None and model != "mlp":
                del result
            continue

        if max_runs is not None and n_matched_total >= skip_first + max_runs:
            if result is not None and model != "mlp":
                del result
            break

        if model == "mlp":
            sums[model]["mlp_summaries"].append(result)
            n_matched[model] += 1
        else:
            train_arr, val_arr = result
            n = len(train_arr)
            valid_n = min(n, MAX_EPOCHS)

            train_slice = train_arr[:valid_n]
            val_slice = val_arr[:valid_n]

            mask_t = ~np.isnan(train_slice)
            mask_v = ~np.isnan(val_slice)

            sums[model]["train_sum"][:valid_n][mask_t] += train_slice[mask_t]
            sums[model]["val_sum"][:valid_n][mask_v] += val_slice[mask_v]
            sums[model]["train_sq_sum"][:valid_n][mask_t] += train_slice[mask_t] ** 2
            sums[model]["val_sq_sum"][:valid_n][mask_v] += val_slice[mask_v] ** 2
            sums[model]["train_count"][:valid_n][mask_t] += 1
            sums[model]["val_count"][:valid_n][mask_v] += 1
            sums[model]["n_epochs"].append(valid_n)

            del train_arr, val_arr, train_slice, val_slice, mask_t, mask_v
            n_matched[model] += 1

        n_matched_total += 1

        processed_total = sum(n_matched.values())
        if processed_total % 100 == 0 and processed_total > 0:
            print(
                f"Processed {processed_total} runs in this batch "
                + " ".join(f"{k}={v}" for k, v in n_matched.items())
            )
            gc.collect()

    gc.collect()
    print(f"Scanned {n_seen} run folders.")
    return sums

# =============================================================================
# SAVE HELPERS
# =============================================================================

def save_one_model(target_model, sums, suffix=""):
    s = sums[target_model]

    if target_model == "mlp":
        out_csv = RESULTS_DIR / f"mlp_wandb_summary{suffix}.csv"
        if s["mlp_summaries"]:
            pd.DataFrame(s["mlp_summaries"]).to_csv(out_csv, index=False)
            print(f"  MLP: saved {len(s['mlp_summaries'])} summaries -> {out_csv}")
        else:
            print("  MLP: no summaries found")
        return

    if not s["n_epochs"]:
        print(f"  {target_model}: no runs aggregated")
        return

    with np.errstate(invalid="ignore", divide="ignore"):
        train_mean = np.where(
            s["train_count"] > 0,
            s["train_sum"] / s["train_count"],
            np.nan,
        )
        val_mean = np.where(
            s["val_count"] > 0,
            s["val_sum"] / s["val_count"],
            np.nan,
        )

        train_var = np.where(
            s["train_count"] > 1,
            s["train_sq_sum"] / s["train_count"] - (s["train_sum"] / s["train_count"]) ** 2,
            np.nan,
        )
        val_var = np.where(
            s["val_count"] > 1,
            s["val_sq_sum"] / s["val_count"] - (s["val_sum"] / s["val_count"]) ** 2,
            np.nan,
        )

        train_std = np.sqrt(np.clip(train_var, a_min=0.0, a_max=None))
        val_std = np.sqrt(np.clip(val_var, a_min=0.0, a_max=None))

    save_dict = {
        f"{target_model}_train_mean": train_mean.astype(np.float32),
        f"{target_model}_train_std": train_std.astype(np.float32),
        f"{target_model}_val_mean": val_mean.astype(np.float32),
        f"{target_model}_val_std": val_std.astype(np.float32),
        f"{target_model}_n_epochs": np.array(s["n_epochs"], dtype=np.int32),
    }

    out = RESULTS_DIR / f"wandb_curves_{target_model}{suffix}.npz"
    np.savez_compressed(out, **save_dict)
    print(f"  Saved -> {out}  ({len(s['n_epochs'])} runs)")

# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        target = sys.argv[1]
        start_from = int(sys.argv[2]) if len(sys.argv) >= 3 else 0

        print(f"\n=== Processing {target} (starting from run {start_from}) ===")

        single_spec = {target: RUN_SPECS[target]}
        sums = load_wandb_runs(
            run_specs=single_spec,
            skip_first=start_from,
            max_runs=BATCH_SIZE,
        )
        save_one_model(target, sums, suffix=f"_part{start_from}")

        n = (
            len(sums[target]["n_epochs"])
            if target != "mlp"
            else len(sums[target]["mlp_summaries"])
        )
        print(f"  Processed {n} runs starting from {start_from}")

        del sums
        gc.collect()

    else:
        # mamba: process in 500-run chunks
        for start in range(0, 2000, 500):
            print(f"\n=== Launching mamba from {start} ===")
            result = subprocess.run(
                [sys.executable, __file__, "mamba", str(start)],
                capture_output=False,
            )
            print(f"  mamba/{start} exit code: {result.returncode}")

        # tft: resume from 1700
        for start in range(1700, 2000, 500):
            print(f"\n=== Launching tft from {start} ===")
            result = subprocess.run(
                [sys.executable, __file__, "tft", str(start)],
                capture_output=False,
            )
            print(f"  tft/{start} exit code: {result.returncode}")