#!/usr/bin/env python3
"""Layer probes on train and validation (docs/probing_plan.md, Amendment 9).

  features   frozen encoder on clean and severe clips: frame features (16-bit) and clip means, 6 layers
  audio      Praat F0 per 20 ms frame and ECAPA embeddings of the validation clips
  speaker    one LDA per layer, fitted on clean and severe train clip means together
  f0         ridge per voiced frame
  content    linear CTC on characters
  content-fixed  the same probe with the corrected optimiser (Deviation 1); --layers to split the work
  all        everything above except content-fixed, in this order
  clean-up   delete the frame features; needs every score file

Test clips raise an error and no distortion parameter is read. Every step resumes. The script does not start
with less than 25 GB of free disk or while the Whisper job is running, and stops 2.5 h after its start.
Scores per speaker go to <data root>/probing/scores_*.csv; scripts/probing_report.py makes the tables.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.evaluation import probes  # noqa: E402
from src.evaluation.pitch import PITCH_CEILING_HZ, PITCH_FLOOR_HZ, TIME_STEP, _sound  # noqa: E402
from src.evaluation.thai_text import edit_distance, normalize_thai  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

LAYERS, CONDITIONS, SPLITS, DIM = (3, 6, 9, 12, 18, 24), ("clean", "severe"), ("train", "val"), 1024
MIN_FREE_GB, TIME_LIMIT_S, SHUFFLES, STARTED = 25, 2.5 * 3600, 5, time.time()
WORK = cv_data_root() / "probing"
LOCK = cv_data_root() / "logs/asr_dtw.lock"


def log(text):
    print(f"[{(time.time() - STARTED) / 60:5.1f} min] {text}", flush=True)


def test_ids():
    return set(json.loads((ROOT / "data/manifests/cv27_th_splits.json").read_text())["splits"]["test"])


def refuse_test(names):
    ids = {re.search(r"common_voice_th_\d+", str(name)).group(0) for name in names}
    if ids & test_ids():
        raise SystemExit("a test clip was requested: probing uses train and validation only")


def load_clips():
    """{split: table} for train and validation, sorted by clip id, severe rows (they hold both audio paths)."""
    table = pd.read_csv(cv_data_root() / "training_manifest.csv")
    splits = json.loads((ROOT / "data/manifests/cv27_th_splits.json").read_text())["splits"]
    table = table[table["severity"] == "severe"].sort_values("utterance_id")
    clips = {name: table[table["utterance_id"].isin(splits[name])].reset_index(drop=True) for name in SPLITS}
    for name, frame in clips.items():
        refuse_test(frame["utterance_id"])
        refuse_test([*frame["clean_path"], *frame["distorted_path"]])
        if len(frame) != len(splits[name]):
            raise SystemExit(f"{name}: clips missing from the manifest")
    return clips


def paths(frame, condition):
    return frame["clean_path" if condition == "clean" else "distorted_path"].tolist()


def whisper_running():
    if not LOCK.exists():
        return False
    try:
        os.kill(int(LOCK.read_text()), 0)
        return True
    except (ValueError, ProcessLookupError):
        return False


def check_time():
    if whisper_running():
        raise SystemExit("the Whisper job is running: stopped, run again later to continue")
    if time.time() - STARTED > TIME_LIMIT_S:
        raise SystemExit("time limit reached: stopped, run again to continue")


# --- features ----------------------------------------------------------------------------

class Features:
    """One split and condition: frame features per layer in one file, with the clip borders."""

    def __init__(self, split, condition):
        self.name = f"{split}_{condition}"
        self.borders = WORK / f"{self.name}_borders.npy"

    def file(self, layer):
        return WORK / "frames" / f"{self.name}_layer{layer:02d}.npy"

    @property
    def pooled(self):
        return WORK / f"{self.name}_clip_means.npy"        # (clips, layers, dim)

    def open(self, layer):
        self.border, self.data = np.load(self.borders), np.load(self.file(layer), mmap_mode="r")
        return self

    def __len__(self):
        return len(self.border) - 1

    def __getitem__(self, i):
        return self.data[self.border[i]:self.border[i + 1]]

    def stats(self, layer):
        """Mean and standard deviation of every dimension over all frames."""
        path = WORK / "frames" / f"{self.name}_layer{layer:02d}_stats.npy"
        if not path.exists():
            self.open(layer)
            total, squares = np.zeros(DIM), np.zeros(DIM)
            for start in range(0, len(self.data), 50000):
                block = self.data[start:start + 50000].astype(np.float64)
                total += block.sum(0)
                squares += (block ** 2).sum(0)
            mean = total / len(self.data)
            np.save(path, np.stack([mean, np.sqrt(squares / len(self.data) - mean ** 2) + 1e-8]).astype(np.float32))
        return np.load(path)


class Standardised:
    """Clips of ``features`` in float32, standardised with the statistics of the probe's training condition."""

    def __init__(self, features, stats):
        self.features, (self.mean, self.std) = features, stats

    def __len__(self):
        return len(self.features)

    def __getitem__(self, i):
        return (self.features[i].astype(np.float32) - self.mean) / self.std


def extract(clips):
    from src.preprocessing.extract_embedding import extract_all_hidden_states, load_model
    import soundfile as sf
    model = None
    for split in SPLITS:
        for condition in CONDITIONS:
            store, wavs = Features(split, condition), paths(clips[split], condition)
            progress = WORK / f"{store.name}_done.txt"
            done = int(progress.read_text()) if progress.exists() else 0
            if done == len(wavs):
                continue
            if model is None:
                extractor, model = load_model(torch.device("cpu"))
            if not store.borders.exists():
                lengths = [int(model._get_feat_extract_output_lengths(sf.info(p).frames)) for p in wavs]
                np.save(store.borders, np.append(0, np.cumsum(lengths)))
            border = np.load(store.borders)
            mode = "r+" if done else "w+"
            frames = {n: np.lib.format.open_memmap(store.file(n), mode, np.float16, (int(border[-1]), DIM)) for n in LAYERS}
            means = np.lib.format.open_memmap(store.pooled, mode, np.float32, (len(wavs), len(LAYERS), DIM))
            log(f"features {store.name}: {done}/{len(wavs)}")
            for i in range(done, len(wavs)):
                states = extract_all_hidden_states(wavs[i], extractor, model, "cpu")
                for j, layer in enumerate(LAYERS):
                    value = states[layer][0].numpy()
                    if not np.isfinite(value).all() or np.abs(value).max() > 6e4:
                        raise SystemExit(f"{wavs[i]}: layer {layer} does not fit 16-bit floats")
                    frames[layer][border[i]:border[i + 1]] = value
                    means[i, j] = value.mean(0)
                if (i + 1) % 200 == 0 or i + 1 == len(wavs):
                    for array in (*frames.values(), means):
                        array.flush()
                    progress.write_text(str(i + 1))
                    log(f"features {store.name}: {i + 1}/{len(wavs)}")
                    check_time()


# --- targets from the audio ----------------------------------------------------------------

def frame_f0(wav, n_frames):
    """Praat F0 in semitones re 100 Hz at the centre of each encoder frame; NaN when unvoiced."""
    pitch = _sound(wav, 16000).to_pitch_ac(time_step=TIME_STEP, pitch_floor=PITCH_FLOOR_HZ, pitch_ceiling=PITCH_CEILING_HZ)
    hz, times = np.nan_to_num(pitch.selected_array["frequency"]), pitch.xs()
    centres = (200 + 320 * np.arange(n_frames)) / 16000     # receptive field 400 samples, stride 320
    nearest = np.clip(np.round((centres - times[0]) / TIME_STEP).astype(int), 0, len(times) - 1)
    value = np.where(np.abs(times[nearest] - centres) <= TIME_STEP, hz[nearest], 0.0)
    return np.where(value > 0, 12 * np.log2(np.maximum(value, 1) / 100), np.nan)


def audio(clips):
    from evaluate_cv_aligned import SpeakerEncoder
    from src.evaluation.metrics import load_audio_16k
    for split in SPLITS:
        for condition in CONDITIONS:
            out, border = WORK / f"{split}_{condition}_f0.npy", np.load(Features(split, condition).borders)
            if not out.exists():
                tracks = [frame_f0(load_audio_16k(p), n) for p, n in zip(paths(clips[split], condition), np.diff(border))]
                np.save(out, np.concatenate(tracks).astype(np.float32))
                log(f"F0 {split} {condition}: {np.isfinite(np.concatenate(tracks)).mean():.0%} of frames voiced")
    encoder = None
    for condition in CONDITIONS:
        out = WORK / f"val_{condition}_ecapa.npy"
        if not out.exists():
            encoder = encoder or SpeakerEncoder()
            np.save(out, np.stack([encoder(load_audio_16k(p)) for p in paths(clips["val"], condition)]))
            log(f"ECAPA val {condition} done")


# --- probes ------------------------------------------------------------------------------

def save_scores(name, records):
    path = WORK / f"scores_{name}.csv"
    pd.DataFrame(records).to_csv(path.with_suffix(".tmp"), index=False)
    os.replace(path.with_suffix(".tmp"), path)


def speaker(clips):
    if (WORK / "scores_speaker.csv").exists():
        return
    train = np.concatenate([clips["train"]["speaker_id"]] * 2)
    who = clips["val"]["speaker_id"].to_numpy()
    counts = clips["val"]["speaker_id"].value_counts()
    eight = np.isin(who, counts.index[counts >= 8])
    shuffled = np.random.default_rng(probes.SEED).permutation(who)
    pooled = {(s, c): np.load(Features(s, c).pooled, mmap_mode="r") for s in SPLITS for c in CONDITIONS}
    pairings = {"clean-clean": ("clean", "clean"), "severe-severe": ("severe", "severe"), "severe-clean": ("severe", "clean")}
    records = []

    def score(reader, projection, vectors):
        for pairing, (a, b) in pairings.items():
            for group, mask, ks in (("all", np.ones(len(who), bool), (1, 2)), ("8 clips", eight, (1, 2, 4))):
                for k in ks:
                    names, auc, gap = probes.speaker_separation(vectors[a][mask], vectors[b][mask], who[mask], k)
                    records.extend({"reader": reader, "projection": projection, "pairing": pairing, "speakers": group, "k": k,
                                    "speaker": n, "auc": x, "gap": g} for n, x, g in zip(names, auc, gap))
            names, auc, gap = probes.speaker_separation(vectors[a], vectors[b], shuffled, 1)
            records.extend({"reader": reader, "projection": projection, "pairing": pairing, "speakers": "permuted", "k": 1,
                            "speaker": n, "auc": x, "gap": g} for n, x, g in zip(names, auc, gap))

    for j, layer in enumerate(LAYERS):
        lda = probes.SpeakerLDA().fit(np.concatenate([pooled["train", c][:, j] for c in CONDITIONS]), train)
        score(f"layer{layer:02d}", "LDA", {c: lda(pooled["val", c][:, j]) for c in CONDITIONS})
        score(f"layer{layer:02d}", "none", {c: probes.unit(lda.standardise(pooled["val", c][:, j])) for c in CONDITIONS})
        log(f"speaker layer {layer}: LDA shrinkage {lda.shrinkage:.3f}")
        check_time()
    score("ECAPA", "none", {c: np.load(WORK / f"val_{c}_ecapa.npy") for c in CONDITIONS})
    save_scores("speaker", records)


def settings(kind, layers=LAYERS):
    """(layer, training condition, conditions to report on); severe-trained probes are not used on clean."""
    for layer in layers:
        for fit in CONDITIONS:
            if not (WORK / f"scores_{kind}_layer{layer:02d}_{fit}.csv").exists():
                yield layer, fit, CONDITIONS if fit == "clean" else ("severe",)
                check_time()


def f0(clips):
    for layer, fit, reports in settings("f0"):
        features = Features("train", fit)
        stats, target = features.stats(layer), np.load(WORK / f"train_{fit}_f0.npy")
        data, ridge = Standardised(features.open(layer), stats), probes.Ridge(DIM)
        for start in range(0, len(data), 100):
            index = range(start, min(start + 100, len(data)))
            x = np.concatenate([data[i] for i in index])
            y = target[features.border[index[0]]:features.border[index[-1] + 1]]
            ridge.add(x[np.isfinite(y)], y[np.isfinite(y)].astype(np.float64))
        ridge.solve()
        records = []
        for report in reports:
            source = Features("val", report).open(layer)
            held, truth = Standardised(source, stats), np.load(WORK / f"val_{report}_f0.npy")
            for i, (clip, who) in enumerate(zip(clips["val"]["utterance_id"], clips["val"]["speaker_id"])):
                y = truth[source.border[i]:source.border[i + 1]]
                voiced = np.isfinite(y)
                if voiced.sum() < 10:
                    continue
                parts = probes.r2_parts(y[voiced].astype(np.float64), ridge(held[i][voiced]), ridge.y_mean)
                records.append({"layer": layer, "fit": fit, "report": report, "clip": clip, "speaker": who,
                                **dict(zip(("error", "spread", "error_within", "spread_within"), parts))})
        save_scores(f"f0_layer{layer:02d}_{fit}", records)
        log(f"F0 layer {layer}, fitted on {fit}: {ridge.n} voiced frames")


def content(clips, fixed=False, layers=LAYERS):
    texts = {split: clips[split]["transcript"].map(normalize_thai).tolist() for split in SPLITS}
    symbols = sorted(set("".join(texts["train"])))
    number = {c: i + 1 for i, c in enumerate(symbols)}
    targets = [[number[c] for c in text] for text in texts["train"]]
    who = clips["val"]["speaker_id"].to_numpy()
    rng, others = np.random.default_rng(probes.SEED), []
    while len(others) < SHUFFLES:           # each output against a clip of another speaker
        order = rng.permutation(len(who))
        for _ in range(1000):
            clash = np.flatnonzero(who[order] == who)
            if not len(clash):
                others.append(order)
                break
            for i in clash:
                j = rng.integers(len(who))
                order[i], order[j] = order[j], order[i]
    kind = "contentfixed" if fixed else "content"
    for layer, fit, reports in settings(kind, layers):
        features = Features("train", fit)
        stats = features.stats(layer)
        log(f"{kind} layer {layer}, fitted on {fit}")
        data, wrap = Standardised(features.open(layer), stats), lambda x: x
        if fixed:
            matrix = probes.Whitened.fit(data)
            wrap = lambda x: probes.Whitened(x, matrix)  # noqa: E731
        model = probes.train_ctc(wrap(data), targets, len(symbols) + 1, log=log,
                                 **({"lr": probes.FIXED_LR, "cosine": True} if fixed else {}))
        records = []
        for report in reports:
            held = wrap(Standardised(Features("val", report).open(layer), stats))
            outputs = [probes.greedy(model, held[i], symbols) for i in range(len(held))]
            for i, clip in enumerate(clips["val"]["utterance_id"]):
                records.append({"layer": layer, "fit": fit, "report": report, "clip": clip, "speaker": who[i],
                                "edits": edit_distance(texts["val"][i], outputs[i]), "length": len(texts["val"][i]),
                                "edits_chance": sum(edit_distance(texts["val"][o[i]], outputs[i]) for o in others),
                                "length_chance": sum(len(texts["val"][o[i]]) for o in others), "output": outputs[i]})
        save_scores(f"{kind}_layer{layer:02d}_{fit}", records)


def clean_up(_):
    expected = [WORK / "scores_speaker.csv"] + [WORK / f"scores_{kind}_layer{layer:02d}_{fit}.csv"
                                                for kind in ("f0", "content", "contentfixed") for layer in LAYERS for fit in CONDITIONS]
    missing = [p.name for p in expected if not p.exists()]
    if missing:
        raise SystemExit(f"scores missing, nothing deleted: {missing}")
    frames = WORK / "frames"
    names = sorted(p.name for p in frames.iterdir())
    if any(not re.fullmatch(r"(train|val)_(clean|severe)_layer\d\d(_stats)?\.npy", n) for n in names):
        raise SystemExit(f"unexpected files in {frames}, nothing deleted")
    size = sum(p.stat().st_size for p in frames.iterdir()) / 1e9
    shutil.rmtree(frames)
    for path in WORK.glob("*_done.txt"):
        path.unlink()
    log(f"deleted {len(names)} frame-feature files, {size:.1f} GB; clip means kept")


STEPS = {"features": extract, "audio": audio, "speaker": speaker, "f0": f0, "content": content}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=[*STEPS, "content-fixed", "all", "clean-up"])
    parser.add_argument("--layers", type=int, nargs="+", choices=LAYERS, default=LAYERS, help="content-fixed only")
    args = parser.parse_args()
    if args.step == "clean-up":
        return clean_up(None)
    torch.set_num_threads(4)
    if whisper_running():
        raise SystemExit("the Whisper job is running: not started")
    (WORK / "frames").mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(WORK).free / 1e9
    if free < MIN_FREE_GB and not (WORK / "val_severe_done.txt").exists():
        raise SystemExit(f"{free:.0f} GB free, {MIN_FREE_GB} GB needed: not started")
    clips = load_clips()
    log(f"{free:.0f} GB free; " + ", ".join(f"{k} {len(v)} clips, {v['speaker_id'].nunique()} speakers" for k, v in clips.items()))
    if args.step == "content-fixed":
        content(clips, fixed=True, layers=args.layers)
    for name, step in STEPS.items():
        if args.step in (name, "all"):
            step(clips)
    log("finished")


if __name__ == "__main__":
    main()
