#!/usr/bin/env python3
"""Signal-processing baseline, severe (docs/sp_baseline_plan.md, Amendment 7).

  tune   validation split: choose the SP1 and SP2 settings on mean spk_sim_other, freeze them in
         results/cv27_sp_baseline/settings.json, and score floor, SP1-SP3, SP2-voc and layer 3
  test   the frozen settings on the test split, once. Needs --test-approved (the user's approval)

Scores are ECAPA cosines: spk_sim_other (the speaker's other clean clips) and spk_margin
(spk_sim_other minus the mean over the other speakers of their mean cosine). No distortion parameter
is read; clean audio enters only through the cached clean-clip embeddings. Outputs go to
<data root>/eval/sp_baseline_<split>/<system>/{audio/,per_utterance.csv}. One process, clip by clip.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_cv_aligned import SpeakerEncoder, git_state, vocode  # noqa: E402
from src.evaluation.metrics import load_audio_16k  # noqa: E402
from src.preprocessing import signal_baseline as sp  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

RESULTS = ROOT / "results/cv27_sp_baseline"
SP1_GRID = [{"stationary": s, "strength": p} for p in (0.6, 0.8, 1.0) for s in (True, False)]  # weakest first
SP2_GRID = [{"wpe_taps": taps} for taps in (10, 30)]
TIE, REPRODUCE = 0.002, 1e-4
EVAL = {"val": "val_severe", "test": "test_full"}
CLIPS = {"train": 2383, "val": 305, "test": 308}


def distorted_paths(split, root):
    index = pd.read_csv(ROOT / "data/manifests/cv27_th_distorted_index.csv", usecols=["clip_id", "severity", "distorted_path"])
    ids = json.loads((ROOT / "data/manifests/cv27_th_splits.json").read_text())["splits"][split]
    rows = index[(index["severity"] == "severe") & index["clip_id"].isin(ids)].sort_values("clip_id")
    if len(rows) != CLIPS[split]:
        raise SystemExit(f"{split}: {len(rows)} severe clips, expected {CLIPS[split]}")
    return {row.clip_id: root / row.distorted_path for row in rows.itertuples()}


class Scorer:
    """spk_sim_other and spk_margin from the clean-clip embeddings cached by evaluate_cv_aligned.py."""

    def __init__(self, clips, speakers, embeddings, encode):
        self.row = {clip: i for i, clip in enumerate(clips)}
        self.speakers, self.embeddings, self.encode = np.asarray(speakers), embeddings, encode

    def __call__(self, clip, wav):
        cosine = pd.Series(self.embeddings @ self.encode(wav))
        mine = self.speakers[self.row[clip]]
        own = self.speakers == mine
        own[self.row[clip]] = False  # never the clip itself
        others = self.speakers != mine
        same = float(cosine[own].mean())
        return {"utterance_id": clip, "client_id": mine, "severity": "severe", "spk_sim_other": same,
                "spk_margin": same - float(cosine[others].groupby(self.speakers[others]).mean().mean())}


def pick(scores, tie=TIE):
    """Index of the setting to keep. ``scores`` go from the weakest to the strongest processing."""
    return next(i for i, score in enumerate(scores) if score >= max(scores) - tie)


def score_system(name, clips, make, scorer, out):
    """Write make(clip) as a 16-bit wav, score what is on disk."""
    folder = out / name
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    rows, start = [], time.time()
    for clip in clips:
        path = folder / "audio" / f"{clip}_severe.wav"
        sf.write(path, np.clip(make(clip), -1, 1), sp.SAMPLE_RATE, subtype="PCM_16")
        rows.append(scorer(clip, load_audio_16k(path)))
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "per_utterance.csv", index=False)
    print(f"{name}: spk_sim_other {frame.spk_sim_other.mean():.4f}, spk_margin {frame.spk_margin.mean():.4f} "
          f"({(time.time() - start) / len(clips):.2f} s/clip)", flush=True)
    return frame


def check_scorer(clips, scorer, eval_dir, out):
    """Layer 3 from its saved audio must give the stored spk_sim_other."""
    source = eval_dir / "mapper_dtw_norm_layer03"
    stored = pd.read_csv(source / "per_utterance.csv")
    stored = stored[stored["severity"] == "severe"].set_index("utterance_id")["spk_sim_other"]
    frame = pd.DataFrame([scorer(clip, load_audio_16k(source / "audio" / f"{clip}_severe.wav")) for clip in clips])
    gap = (frame.set_index("utterance_id")["spk_sim_other"] - stored.loc[list(clips)]).abs().max()
    print(f"layer 3 reproduced: largest spk_sim_other difference {gap:.2g} over {len(clips)} clips", flush=True)
    if not gap < REPRODUCE:
        raise SystemExit("the scorer does not reproduce the stored layer-3 values")
    (out / "L3").mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "L3/per_utterance.csv", index=False)


def tune(paths, load, scorer, out):
    records, best = [], {}
    for system, grid in (("SP1", SP1_GRID), ("SP2", SP2_GRID)):
        means = []
        for setting in grid:
            name = "candidates/" + "_".join([system, *(f"{k}-{v}" for k, v in setting.items())])
            settings = {**best, **setting}
            frame = score_system(name, paths, lambda clip: sp.process(load(clip), settings, system), scorer, out)
            means.append(frame["spk_sim_other"].mean())
            records.append({"system": system, **settings, "spk_sim_other": means[-1], "spk_margin": frame["spk_margin"].mean()})
        chosen = pick(means)
        best.update(grid[chosen])
        for i, record in enumerate(records[-len(grid):]):
            record["chosen"] = i == chosen
    pd.DataFrame(records).to_csv(RESULTS / "val_candidates.csv", index=False, float_format="%.5f")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("tune", "test"))
    parser.add_argument("--test-approved", action="store_true", help="the user has approved the test-set run")
    args = parser.parse_args()
    split = "val" if args.command == "tune" else "test"
    settings_path = RESULTS / "settings.json"
    if split == "test" and not (args.test_approved and settings_path.exists()):
        raise SystemExit("the test set needs the user's approval (--test-approved) and frozen settings")
    torch.set_num_threads(4)
    root = cv_data_root()
    out, eval_dir = root / f"eval/sp_baseline_{split}", root / "eval" / EVAL[split]
    RESULTS.mkdir(parents=True, exist_ok=True)

    paths = distorted_paths(split, root)
    cached = np.load(eval_dir / f"ecapa_clean_{split}.npz", allow_pickle=False)
    encoder = SpeakerEncoder()
    if str(cached["revision"]) != encoder.revision or set(cached["clip_id"]) != set(paths):
        raise SystemExit("the cached clean embeddings do not match the encoder or the split")
    scorer = Scorer(list(cached["clip_id"]), cached["client_id"], cached["embedding"], encoder)
    check_scorer(paths, scorer, eval_dir, out)

    def load(clip):
        return load_audio_16k(paths[clip])

    if split == "val":
        rates = [sp.syllable_rate(load_audio_16k(path)) for path in distorted_paths("train", root).values()]
        settings = tune(paths, load, scorer, out)
        settings["reference_rate"] = round(float(np.median([rate for rate in rates if rate > 0])), 4)
        settings_path.write_text(json.dumps({**settings, "chosen_on": "305 severe validation clips, mean spk_sim_other",
                                             "tuned_for_cer": False, "git": git_state()}, indent=2) + "\n")
    settings = json.loads(settings_path.read_text())
    print("settings", settings, flush=True)

    score_system("floor", paths, load, scorer, out)
    for system in ("SP1", "SP2", "SP3"):
        score_system(system, paths, lambda clip: sp.process(load(clip), settings, system), scorer, out)
    from src.evaluation.mapper_eval import load_vocoder
    from src.inference.run import get_device
    from src.utils.mel import compute_mel
    device = get_device()
    vocoder, scratch = load_vocoder(device), out / "vocoder_tmp.wav"

    def through_vocoder(clip):
        source = load_audio_16k(out / "SP2/audio" / f"{clip}_severe.wav")
        return vocode(vocoder, compute_mel(source, sr=sp.SAMPLE_RATE).T, device, scratch, keep=False)
    score_system("SP2-voc", paths, through_vocoder, scorer, out)


if __name__ == "__main__":
    main()
