#!/usr/bin/env python3
"""Where the constant DTW-vs-oracle offset comes from (exploratory, validation split only).

DIAGNOSTICS ONLY, like scripts/diagnose_dtw_alignment.py. On severe clips the
DTW map runs 1-1.5 mel frames behind the tempo_segments map. This rebuilds the
severe distortion of every 5th validation clip one stage at a time (clean clip,
logged tempo, then fresh noise and reverb with the severe settings) and reports
the signed error on speech frames. The real severe clip is the last row; it
also has the pitch and formant changes.

Writes offset.csv to results/cv27_dtw_alignment/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from diagnose_dtw_alignment import SAMPLE_RATE, SPLIT, oracle_positions, speech_frames  # noqa: E402
from src.preprocessing.distortion import SEVERITY_PARAMS, add_noise_and_reverb  # noqa: E402
from src.preprocessing.extract_embedding import load_audio, load_model, registered_hidden_states  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402
from src.utils.dtw_align import align, feature_layer, w2v_to_mel_grid  # noqa: E402
from src.utils.mel import compute_mel  # noqa: E402
from src.utils.time_warp import TempoWarp  # noqa: E402

FEATURES = ("logmel", "w2v06")
SEVERE = SEVERITY_PARAMS["severe"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--every", type=int, default=5, help="use every N-th validation clip")
    parser.add_argument("--out", type=Path, default=ROOT / "results/cv27_dtw_alignment/offset.csv")
    args = parser.parse_args()

    clips = sorted(json.loads((ROOT / "data/manifests/cv27_th_splits.json").read_text())["splits"][SPLIT])
    segments = pd.read_csv(ROOT / "data/manifests/cv27_th_distortion_params.csv",
                           usecols=["clip_id", "severity", "tempo_segments"])
    segments = segments[segments["severity"] == "severe"].set_index("clip_id")["tempo_segments"]
    root = cv_data_root()
    extractor, model = load_model(torch.device("cpu"))

    def features(waveform, mel, feature):
        if feature_layer(feature) is None:
            return mel
        values = extractor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
        with torch.no_grad():
            hidden = registered_hidden_states(model(values, output_hidden_states=True))[feature_layer(feature)]
        return w2v_to_mel_grid(hidden[0].numpy(), len(mel))

    def degrade(waveform, wet, rng):
        return add_noise_and_reverb(waveform, SAMPLE_RATE, SEVERE["snr_db_range"], wet, SEVERE["reverb_decay"], rng=rng)

    errors, selected = {}, clips[::args.every]
    for seed, clip in enumerate(selected):
        clean = load_audio(root / "clean_16k" / f"{clip}.wav")
        tempo = TempoWarp(segments[clip], SAMPLE_RATE).stretch_waveform(clean)
        rng = np.random.default_rng(seed)
        stages = {
            "tempo": tempo,
            "tempo + noise": degrade(tempo, 0.0, rng),
            "tempo + noise + reverb": degrade(tempo, SEVERE["reverb_wet_mix"], rng),
            "real severe clip": load_audio(root / "distorted/severe" / f"{clip}_severe.wav"),
        }
        clean_mel = compute_mel(clean, sr=SAMPLE_RATE).T
        clean_features = {f: features(clean, clean_mel, f) for f in FEATURES}
        for stage, waveform in stages.items():
            mel = compute_mel(waveform, sr=SAMPLE_RATE).T
            oracle = oracle_positions(segments[clip], len(clean_mel), len(mel))
            speech = speech_frames(clean_mel, oracle)
            for feature in FEATURES:
                position = align(clean_features[feature], features(waveform, mel, feature), feature).clean_positions()
                errors.setdefault((stage, feature), []).append((position - oracle)[speech])

    rows = []
    for (stage, feature), values in errors.items():
        signed = np.concatenate(values)
        centred = np.abs(signed - np.median(signed))
        rows.append({"stage": stage, "feature": feature, "clips": len(values), "signed_median": np.median(signed),
                     "abs_median": np.median(np.abs(signed)), "abs_p95": np.percentile(np.abs(signed), 95),
                     "abs_median_offset_removed": np.median(centred), "abs_p95_offset_removed": np.percentile(centred, 95)})
    table = pd.DataFrame(rows).round(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
