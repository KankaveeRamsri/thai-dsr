#!/usr/bin/env python3
"""Can a mapper output be paired with the real clean waveform for Stage 2? (train and val only)

For random severe clips of each split: run a DTW-trained mapper, un-warp its mel to
the clean timeline with the audio-only DTW map (the one behind the training target)
and compare it with the clean mel. Test clips and distortion parameters are never
read. See docs/ablation_plan.md, Amendment 5.

  l1_native / l1_unwarped  mapper mel error before / after un-warping
  l1_roundtrip             clean mel warped and un-warped: cost of the interpolation
  change_native / _unwarped  mean frame-to-frame change of the mapper mel
  vocoder_l1               UNIVERSAL_V1 on the un-warped mel against the clean waveform,
                           mel L1 up to 8 kHz (the checkpoint-selection metric at step 0)
  lag_*                    lag of the un-warped mel in 64-frame speech windows

Writes pairing.csv to results/cv27_dtw_runs/.
"""

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.mapper_eval import load_vocoder  # noqa: E402
from src.inference.run import MEL_CLAMP_MAX, MEL_CLAMP_MIN, load_mapper  # noqa: E402
from src.preprocessing.extract_embedding import extract_all_hidden_states, load_audio, load_model  # noqa: E402
from src.utils.config import DEFAULT_MODEL_CONFIG_PATH, DEFAULT_TRAIN_CONFIG_PATH, cv_data_root  # noqa: E402
from src.utils.dtw_align import _interpolate, align, w2v_to_mel_grid  # noqa: E402
from src.utils.mel import compute_mel, compute_mel_tensor  # noqa: E402

COLUMNS = ["utterance_id", "severity", "clean_path", "distorted_path"]
WINDOW, MAX_LAG = 64, 8


def window_lag(estimate, reference):
    """Frames by which ``estimate`` is late, by lowest mel L1."""
    errors = {}
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        a = estimate[max(lag, 0):len(estimate) + min(lag, 0)]
        b = reference[max(-lag, 0):len(reference) - max(lag, 0)]
        errors[lag] = np.abs(a - b).mean()
    return min(errors, key=errors.get)


def mel8k(waveform):
    return compute_mel_tensor(torch.as_tensor(waveform)[None].float(), sr=22050, n_fft=1024, hop_length=256,
                              win_length=1024, n_mels=80, fmax=8000)[0].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=None,
                        help="default: <data root>/kaggle_runs/dtw_20261224/runs")
    parser.add_argument("--layer", type=int, default=9)
    parser.add_argument("--clips", type=int, default=60, help="random clips per split")
    parser.add_argument("--out", type=Path, default=ROOT / "results/cv27_dtw_runs/pairing.csv")
    args = parser.parse_args()
    root, device = cv_data_root(), torch.device("cpu")
    runs = args.runs or root / "kaggle_runs/dtw_20261224/runs"
    mapper = load_mapper(str(runs / f"cv27_layer{args.layer:02d}_dtw/best.pt"), device,
                         DEFAULT_MODEL_CONFIG_PATH, DEFAULT_TRAIN_CONFIG_PATH, layer=args.layer)
    vocoder = load_vocoder(device)
    extractor, model = load_model(device)
    rows = pd.read_csv(root / "training_manifest.csv", usecols=COLUMNS)
    rows = rows[rows["severity"] == "severe"].set_index("utterance_id")
    splits = json.loads((ROOT / "data/manifests/cv27_th_splits.json").read_text())["splits"]
    rng, summary = np.random.default_rng(0), []

    for split in ("train", "val"):
        clips, lags = [], []
        for clip in rng.choice(sorted(splits[split]), args.clips, replace=False):
            paths = rows.loc[clip, ["clean_path", "distorted_path"]]
            audio = [load_audio(p) for p in paths]
            clean, distorted = (compute_mel(a, sr=16000).T.astype(np.float32) for a in audio)
            states = [extract_all_hidden_states(p, extractor, model, device) for p in paths]
            features = [w2v_to_mel_grid(s[6][0].numpy(), len(m)) for s, m in zip(states, (clean, distorted))]
            warp = align(*features, "w2v06")
            target = warp.warp_frames(clean)
            embedding = F.interpolate(states[1][args.layer][0].float().T[None], size=len(distorted),
                                      mode="linear", align_corners=False)[0].T
            with torch.no_grad():
                native = mapper(embedding[None], torch.tensor([len(distorted)]))[0].numpy()
            positions = np.interp(np.arange(len(clean)), warp.clean_knots, warp.distorted_knots)
            unwarped = _interpolate(native, positions)
            with torch.no_grad():
                output = vocoder(torch.from_numpy(unwarped.T.copy())[None].clamp(MEL_CLAMP_MIN, MEL_CLAMP_MAX))
            output = output[0, 0].numpy()
            reference = librosa.resample(audio[0], orig_sr=16000, target_sr=22050)
            n = min(len(output), len(reference))
            clips.append({
                "l1_native": np.abs(native - target).mean(),
                "l1_unwarped": np.abs(unwarped - clean).mean(),
                "l1_roundtrip": np.abs(_interpolate(target, positions) - clean).mean(),
                "change_native": np.abs(np.diff(native, axis=0)).mean(),
                "change_unwarped": np.abs(np.diff(unwarped, axis=0)).mean(),
                "vocoder_l1": np.abs(mel8k(output[:n]) - mel8k(reference[:n])).mean(),
            })
            energy = clean.mean(axis=1)
            speech = energy > energy.max() - 4
            lags += [window_lag(unwarped[i:i + WINDOW], clean[i:i + WINDOW])
                     for i in range(0, len(clean) - WINDOW, WINDOW // 2) if speech[i:i + WINDOW].mean() > 0.7]
        lags = np.abs(lags)
        summary.append({"split": split, "layer": args.layer, "clips": len(clips), **pd.DataFrame(clips).mean(),
                        "lag_windows": len(lags), "lag_within_1": np.mean(lags <= 1),
                        "lag_within_2": np.mean(lags <= 2), "lag_5_or_more": np.mean(lags >= 5)})
    table = pd.DataFrame(summary).round(3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
