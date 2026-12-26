#!/usr/bin/env python3
"""Exploratory spk_margin table, severe test clips (docs/ablation_plan.md, Amendment 8).

Added after seeing the validation table of the signal-processing baseline. The six DTW layers, the
distorted floor, copysynth_tempo and the clean clips are scored with the scorer of run_sp_baseline.py.
H3 stays registered on spk_sim_other: this script prints no supported / not supported label.

Every spk_sim_other must reproduce the value stored by evaluate_cv_aligned.py. Writes per-clip scores to
<data root>/eval/margin_exploratory_test.csv and the tables to results/cv27_sp_baseline/margin_exploratory*.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import summarize_cv_eval as summarize  # noqa: E402
from ablation_tests import holm  # noqa: E402
from dtw_severe_tests import LAYERS, PAIRS, folder, label, paired  # noqa: E402
from evaluate_cv_aligned import SpeakerEncoder  # noqa: E402
from run_sp_baseline import RESULTS, REPRODUCE, Scorer, distorted_paths  # noqa: E402
from src.evaluation.metrics import load_audio_16k  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

FLOOR, COPY, CLEAN = "distorted", "copysynth_tempo", "clean"
SYSTEMS = [FLOOR, *LAYERS, COPY, CLEAN]
METRICS, N_BOOT = ("spk_sim_other", "spk_margin"), 10000


def score(root):
    """Long table: one row per system and clip."""
    eval_dir, paths = root / "eval/test_full", distorted_paths("test", root)
    cached = np.load(eval_dir / "ecapa_clean_test.npz", allow_pickle=False)
    encoder = SpeakerEncoder()
    if str(cached["revision"]) != encoder.revision or set(cached["clip_id"]) != set(paths):
        raise SystemExit("the cached clean embeddings do not match the encoder or the split")
    clean = dict(zip(cached["clip_id"], cached["embedding"]))
    audio = Scorer(list(cached["clip_id"]), cached["client_id"], cached["embedding"], encoder)
    # clean clips: their own cached embedding, scored against the other clips like any system
    embedded = Scorer(list(cached["clip_id"]), cached["client_id"], cached["embedding"], lambda clip: clean[clip])
    frames = []
    for system in SYSTEMS:
        rows = [embedded(clip, clip) if system == CLEAN else audio(clip, load_audio_16k(
            paths[clip] if system == FLOOR else eval_dir / folder(system) / "audio" / f"{clip}_severe.wav")) for clip in paths]
        frame = pd.DataFrame(rows)
        if system != CLEAN:
            stored = pd.read_csv(eval_dir / folder(system) / "per_utterance.csv")
            stored = stored[stored["severity"] == "severe"].set_index("utterance_id")["spk_sim_other"]
            gap = (frame.set_index("utterance_id")["spk_sim_other"] - stored.loc[list(paths)]).abs().max()
            if not gap < REPRODUCE:
                raise SystemExit(f"{folder(system)}: spk_sim_other differs from the stored value by {gap:.2g}")
            print(f"{folder(system)}: stored spk_sim_other reproduced (largest difference {gap:.1g})", flush=True)
        frames.append(frame.assign(system=folder(system)))
    return pd.concat(frames, ignore_index=True)


def main():
    torch.set_num_threads(4)
    root = cv_data_root()
    store = root / "eval/margin_exploratory_test.csv"
    if not store.exists():
        score(root).to_csv(store, index=False)
    scores = pd.read_csv(store)
    frames = {s: scores[scores["system"] == folder(s)].set_index("utterance_id").sort_index() for s in SYSTEMS}
    if any(len(f) != 308 or f.isna().any().any() for f in frames.values()):
        raise SystemExit("incomplete scores")
    clients = frames[FLOOR]["client_id"]

    def mean(values):
        return summarize.cluster_bootstrap(values, clients, N_BOOT, 42)[1:]

    def share(system, ceiling):
        """(system - floor) / (ceiling - floor) on spk_margin."""
        gain = [frames[s]["spk_margin"] - frames[FLOOR]["spk_margin"] for s in (system, ceiling)]
        return summarize.cluster_ratio_bootstrap(*gain, clients, N_BOOT, 42)[1:]

    names = {FLOOR: "floor (distorted input)", COPY: "copysynth (distorted timeline)", CLEAN: "clean clips",
             **{n: f"layer {n}" for n in LAYERS}}
    lines = ["# spk_margin of the DTW layers, severe test clips: exploratory", "",
             "**Exploratory: added after seeing the validation table (Amendment 8).** H3 stays registered on "
             "`spk_sim_other`, and no decision is taken here. 308 clips, 48 speakers, mean [95% CI], speaker-clustered bootstrap.", "",
             "| system | spk_sim_other | spk_margin | share of floor→copysynth | share of floor→clean |", "|---|---|---|---|---|"]
    table = []
    for system in SYSTEMS:
        values = [mean(frames[system][metric]) for metric in METRICS]
        shares = [share(system, c) if system in LAYERS or (system, c) == (COPY, CLEAN) else None for c in (COPY, CLEAN)]
        lines.append(f"| {names[system]} | " + " | ".join(
            [summarize.fmt(*v) for v in values] + [summarize.fmt(*s, digits=2) if s else "–" for s in shares]) + " |")
        record = {"system": folder(system)}
        for name, v in zip((*METRICS, "share_copysynth", "share_clean"), values + shares):
            record.update(zip((name, f"{name}_low", f"{name}_high"), v or (np.nan,) * 3))
        table.append(record)
    comparisons = []
    for title, pairs in (("H3 pairs, shallow minus deep", PAIRS), ("layer minus floor", [(n, FLOOR) for n in LAYERS])):
        lines += ["", f"## {title}", "", "| comparison | spk_margin diff [95% CI] | p Holm | spk_sim_other diff [95% CI], for reference |",
                  "|---|---|---|---|"]
        results = [[paired(frames[b], frames[a], metric, N_BOOT) for metric in reversed(METRICS)] for b, a in pairs]
        for (b, a), (margin, similarity), p in zip(pairs, results, holm([r[0][3] for r in results])):
            lines.append(f"| {label(b)} - {label(a)} | {summarize.fmt(*margin[:3])} | {p:.2g} | {summarize.fmt(*similarity[:3])} |")
            comparisons.append({"set": title, "comparison": f"{label(b)} - {label(a)}", "metric": "spk_margin",
                                "diff": margin[0], "ci_low": margin[1], "ci_high": margin[2], "p": margin[3], "p_holm": float(p)})
    pd.DataFrame(table).to_csv(RESULTS / "margin_exploratory_table.csv", index=False, float_format="%.5f")
    pd.DataFrame(comparisons).to_csv(RESULTS / "margin_exploratory_comparisons.csv", index=False, float_format="%.6g")
    (RESULTS / "margin_exploratory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
