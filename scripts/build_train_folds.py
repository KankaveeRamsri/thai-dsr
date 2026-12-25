#!/usr/bin/env python3
"""Split the train speakers into 5 speaker-disjoint folds for out-of-fold mapper mels.

docs/ablation_plan.md, Amendment 5. The sorted train speakers are shuffled once (seed
42) and dealt to folds 0-4 in turn. Reads only the speaker split and the split file.
Writes data/manifests/cv27_th_train_folds.csv (clip_id, fold).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data/manifests"
N_FOLDS, SEED = 5, 42


def assign_folds(clip_speaker, n_folds=N_FOLDS, seed=SEED):
    """clip -> fold from a clip -> speaker mapping; every clip of a speaker shares a fold."""
    speakers = sorted(set(clip_speaker.values()))
    order = np.random.default_rng(seed).permutation(len(speakers))
    fold_of = {speakers[index]: position % n_folds for position, index in enumerate(order)}
    return {clip: fold_of[speaker] for clip, speaker in clip_speaker.items()}


def main():
    train = json.loads((MANIFESTS / "cv27_th_splits.json").read_text())["splits"]["train"]
    speakers = pd.read_csv(MANIFESTS / "cv27_th_speaker_split.csv", usecols=["clip_id", "client_id"])
    speaker_of = dict(zip(speakers["clip_id"], speakers["client_id"]))
    folds = assign_folds({clip: speaker_of[clip] for clip in train})
    table = pd.DataFrame(sorted(folds.items()), columns=["clip_id", "fold"])
    table.to_csv(MANIFESTS / "cv27_th_train_folds.csv", index=False)
    table["speaker"] = table["clip_id"].map(speaker_of)
    print(table.groupby("fold").agg(clips=("clip_id", "size"), speakers=("speaker", "nunique")).to_string())


if __name__ == "__main__":
    main()
