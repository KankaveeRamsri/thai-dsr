"""The three models of docs/fusion_plan.md and the checks and time projection used by
notebooks/kaggle_fusion.ipynb. Training itself is src/training/train.py --layers."""

import re

import numpy as np
import torch

from src.models.mapper import build_mapper_from_config
from src.utils.config import layer_label

MODELS = {"F": (3, 18), "D3": (3, 3), "D18": (18, 18)}  # in training order
LAYERS = (3, 18)
N_PARAMETERS = 17_078_608
N_TRAIN, N_VAL, EPOCHS = 2383, 305, 50
STAGE1_EPOCH_S = 96.9  # single layer (1,024 inputs) on a Kaggle T4, both layers
EPOCH_LINE = re.compile(r"^epoch (\d+) time ([0-9.]+)s \(train ([0-9.]+)s\)")


def run_name(name):
    return f"cv27_layer{layer_label(MODELS[name])}_dtw"


def check_finished(name, best, latest, dtw_meta):
    """Raise unless a finished run is what the plan says; return its result row."""
    layers = list(MODELS[name])
    norm, config = best["input_norm"], best["model_config"]["mapper"]
    parameters = sum(p.numel() for p in build_mapper_from_config(best["model_config"]).parameters())
    checks = {
        "layers": best["train_config"]["data"]["layer"] == layers and norm["layer"] == layers,
        "statistics from the train clips": norm["split"] == "train" and norm["n_clips"] == N_TRAIN,
        "input normalisation": bool(config["input_norm"]),
        "size": config["input_dim"] == 2048 and parameters == N_PARAMETERS,
        "seed": best["train_config"]["runtime"]["seed"] == 42,
        "DTW targets": best["alignment"] == "dtw" and best["alignment_meta"] == dtw_meta,
        "epochs": latest["epoch"] == EPOCHS and len(latest["val_losses"]) == EPOCHS,
        "best.pt is the lowest validation loss": (
            best["best_val_loss"] == min(latest["val_losses"])
            and best["epoch"] == int(np.argmin(latest["val_losses"])) + 1),
        "same start as latest.pt": best["init_sha256"] == latest["init_sha256"],
    }
    if layers[0] == layers[1]:
        mean = best["model_state_dict"]["input_mean"]
        checks["halves are identical"] = torch.equal(mean[:1024], mean[1024:])
    failed = [label for label, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"{name}: failed checks: {', '.join(failed)}")
    return {"best_epoch": best["epoch"], "best_val_loss": float(best["best_val_loss"]), "init_sha256": best["init_sha256"]}


def measure_epochs(lines, n_train, n_val):
    """Speed from ``[(wall-clock time, log line), ...]`` of one train.py run; epoch 1 is warm-up.

    The epoch line is printed after the checkpoints are written, so the gap between two
    lines minus the epoch time is the saving time.
    """
    epochs = [(stamp, float(m[2]), float(m[3])) for stamp, line in lines if (m := EPOCH_LINE.match(line))]
    if len(epochs) < 2:
        raise ValueError(f"need at least 2 epochs to measure speed, got {len(epochs)}")
    used = epochs[1:]
    gaps = [b[0] - a[0] - b[1] for a, b in zip(epochs, used)]
    return {"train_s_per_clip": float(np.mean([train for _, _, train in used])) / n_train,
            "val_s_per_clip": float(np.mean([total - train for _, total, train in used])) / n_val,
            "save_s_per_epoch": max(0.0, float(np.mean(gaps))),
            "startup_s": max(0.0, epochs[0][0] - epochs[0][1] - lines[0][0])}


def project_model(speed, n_clips):
    """(seconds per epoch, hours for 50 epochs) at full size from a smoke run on ``n_clips`` clips.

    The start-up time (imports, loading, statistics) is scaled by the number of clips as a
    whole, so it is an upper estimate.
    """
    epoch_s = speed["train_s_per_clip"] * N_TRAIN + speed["val_s_per_clip"] * N_VAL
    startup_s = speed["startup_s"] * (N_TRAIN + N_VAL) / n_clips
    return epoch_s, (EPOCHS * (epoch_s + speed["save_s_per_epoch"]) + startup_s) / 3600
