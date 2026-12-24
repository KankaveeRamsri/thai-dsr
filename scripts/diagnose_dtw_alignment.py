#!/usr/bin/env python3
"""DTW alignment vs the oracle map, on the validation split only (Amendment 4).

DIAGNOSTICS ONLY. This is the one DTW script that reads tempo_segments, and
nothing in the training path imports it or reads its output. It exists to pick
one feature type for scripts/cache_dtw_targets.py by the rule fixed in
docs/ablation_plan.md before it was run:

  among types whose speech-frame median is within 1 mel frame of the best
  median, the lowest speech-frame p95.

Error of a distorted mel frame = |DTW clean position - oracle clean position| in
mel frames (11.6 ms). Speech frames: oracle-aligned clean frame energy within
40 dB of the clip maximum. "linear" stretches the clean clip uniformly.

Writes per_clip.csv, summary.csv and summary.md to results/cv27_dtw_alignment/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing.extract_embedding import extract_all_hidden_states, load_audio, load_model  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402
from src.utils.dtw_align import (  # noqa: E402
    FEATURE_TYPES, MEL_HOP, MEL_SAMPLE_RATE, align, feature_layer, w2v_to_mel_grid,
)
from src.utils.mel import compute_mel  # noqa: E402
from src.utils.time_warp import TempoWarp  # noqa: E402

SPLIT = "val"  # fixed: test clips must not influence the choice
SAMPLE_RATE = 16000
SPEECH_RANGE_DB = 40.0
MEDIAN_TOLERANCE = 1.0
FRAME_MS = 1000 * MEL_HOP / MEL_SAMPLE_RATE


def oracle_positions(segments, n_clean, n_distorted):
    """Clean frame position of every distorted frame, from the logged segments."""
    centres = (np.arange(n_distorted) + 0.5) * MEL_HOP / MEL_SAMPLE_RATE
    position = TempoWarp(segments, SAMPLE_RATE).distorted_to_clean(centres) * MEL_SAMPLE_RATE / MEL_HOP - 0.5
    return np.clip(position, 0, n_clean - 1)


def speech_frames(clean_mel, positions):
    energy_db = 20 * np.log10(np.sqrt((np.exp(clean_mel) ** 2).sum(axis=1)))
    energy_db = np.interp(positions, np.arange(len(energy_db)), energy_db)
    return energy_db > energy_db.max() - SPEECH_RANGE_DB


def summarise(errors, target_l1):
    rows = []
    for feature, clips in errors.items():
        everything = np.concatenate([e for e, _ in clips])
        speech = np.concatenate([e[s] for e, s in clips])
        rows.append({
            "feature": feature, "clips": len(clips), "frames": len(everything), "speech_frames": len(speech),
            "median_speech": np.median(speech), "p95_speech": np.percentile(speech, 95),
            "within_50ms_speech": (speech * FRAME_MS <= 50).mean(),
            "median_all": np.median(everything), "p95_all": np.percentile(everything, 95),
            "target_l1_speech": np.mean(target_l1[feature]),
        })
    return pd.DataFrame(rows)


def choose(summary):
    """The registered rule, over DTW feature types only."""
    dtw = summary[summary["feature"].isin(FEATURE_TYPES)]
    near = dtw[dtw["median_speech"] <= dtw["median_speech"].min() + MEDIAN_TOLERANCE]
    return near.sort_values("p95_speech").iloc[0]["feature"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results/cv27_dtw_alignment")
    parser.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    args = parser.parse_args()

    clips = sorted(json.loads((ROOT / "data/manifests/cv27_th_splits.json").read_text())["splits"][SPLIT])
    manifest = pd.read_csv(cv_data_root() / "training_manifest.csv")
    rows = manifest[manifest["utterance_id"].isin(clips) & (manifest["severity"] == "severe")]
    rows = rows.sort_values("utterance_id")
    if len(rows) != len(clips):
        raise SystemExit(f"{len(rows)} severe rows for {len(clips)} {SPLIT} clips")
    if args.limit:
        rows = rows.head(args.limit)
    segments = pd.read_csv(ROOT / "data/manifests/cv27_th_distortion_params.csv",
                           usecols=["clip_id", "severity", "tempo_segments"])
    segments = segments[segments["severity"] == "severe"].set_index("clip_id")["tempo_segments"]

    device = torch.device("cpu")
    extractor, model = load_model(device)
    names = ("linear", *FEATURE_TYPES)
    errors, target_l1, per_clip = {f: [] for f in names}, {f: [] for f in names}, []
    for count, row in enumerate(rows.itertuples(), 1):
        mel = {k: compute_mel(load_audio(p), sr=SAMPLE_RATE).T
               for k, p in (("clean", row.clean_path), ("distorted", row.distorted_path))}
        hidden = {k: extract_all_hidden_states(p, extractor, model, device)
                  for k, p in (("clean", row.clean_path), ("distorted", row.distorted_path))}
        n_clean, n_dist = len(mel["clean"]), len(mel["distorted"])
        oracle = oracle_positions(segments[row.utterance_id], n_clean, n_dist)
        speech = speech_frames(mel["clean"], oracle)
        grid = np.arange(n_clean)

        def warped(position):
            low = np.floor(position).astype(int)
            high = np.minimum(low + 1, n_clean - 1)
            weight = (position - low)[:, None]
            return (1 - weight) * mel["clean"][low] + weight * mel["clean"][high]

        for feature in names:
            if feature == "linear":
                position = np.clip((np.arange(n_dist) + 0.5) * n_clean / n_dist - 0.5, 0, grid[-1])
            else:
                layer = feature_layer(feature)
                pair = [mel[k] if layer is None else
                        w2v_to_mel_grid(hidden[k][layer][0].numpy(), len(mel[k])) for k in ("clean", "distorted")]
                position = align(*pair, feature).clean_positions()
            error = np.abs(position - oracle)
            errors[feature].append((error, speech))
            l1 = float(np.abs(warped(position) - warped(oracle))[speech].mean())
            target_l1[feature].append(l1)
            per_clip.append({"utterance_id": row.utterance_id, "feature": feature, "n_clean": n_clean,
                             "n_distorted": n_dist, "median_speech": np.median(error[speech]),
                             "p95_speech": np.percentile(error[speech], 95), "median_all": np.median(error),
                             "p95_all": np.percentile(error, 95), "target_l1_speech": l1})
        if count % 50 == 0 or count == len(rows):
            print(f"  {count}/{len(rows)}", flush=True)

    summary = summarise(errors, target_l1)
    chosen = choose(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_clip).round(4).to_csv(args.out / "per_clip.csv", index=False)
    summary.round(4).to_csv(args.out / "summary.csv", index=False)
    lines = [f"# DTW vs oracle alignment, {SPLIT} split ({len(rows)} severe clips)", "",
             "Diagnostics only; the oracle (`tempo_segments`) never enters a training target. "
             "Written by `scripts/diagnose_dtw_alignment.py`.", "",
             f"Frame error in mel frames (1 frame = {FRAME_MS:.1f} ms), pooled over frames. `target L1` is the mean "
             "absolute log-mel difference between the DTW and the oracle target on speech frames.", "",
             "| feature | median (speech) | p95 (speech) | within 50 ms (speech) | median (all) | p95 (all) | target L1 |",
             "|---|---|---|---|---|---|---|"]
    for r in summary.itertuples():
        name = f"**{r.feature}** (chosen)" if r.feature == chosen else r.feature
        lines.append(f"| {name} | {r.median_speech:.2f} | {r.p95_speech:.2f} | {r.within_50ms_speech:.1%} | "
                     f"{r.median_all:.2f} | {r.p95_all:.2f} | {r.target_l1_speech:.3f} |")
    lines += ["", f"Rule (Amendment 4): speech median within {MEDIAN_TOLERANCE:g} frame of the best, then lowest "
              f"speech p95 → **{chosen}**.", ""]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
