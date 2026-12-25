#!/usr/bin/env python3
"""Pick the Stage 2 layer by the registered validation rule (docs/ablation_plan.md, Amendment 5).

On the 305 severe validation clips: corpus CER per layer (sum of edits / sum of
reference characters); every layer within 0.02 of the lowest is a candidate; the
candidate with the highest mean spk_sim_other wins, an exact tie goes to the lower
layer. Reads only <data root>/eval/val_severe; test results are never opened.

Writes stage2_layer_selection.csv to results/cv27_dtw_runs/.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import cv_data_root  # noqa: E402

LAYERS, CLIPS, MARGIN = [3, 6, 9, 12, 18, 24], 305, 0.02


def select(table):
    """Add ``candidate`` and ``chosen`` to a table with layer, cer and spk_sim_other."""
    table = table.sort_values("layer", ignore_index=True)
    table["candidate"] = table["cer"] <= table["cer"].min() + MARGIN + 1e-12
    best = table[table["candidate"]].sort_values(["spk_sim_other", "layer"], ascending=[False, True]).iloc[0]
    table["chosen"] = table["layer"] == best["layer"]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=None, help="default: <data root>/eval/val_severe")
    parser.add_argument("--out", type=Path, default=ROOT / "results/cv27_dtw_runs/stage2_layer_selection.csv")
    args = parser.parse_args()
    eval_dir = args.eval_dir or cv_data_root() / "eval/val_severe"
    records = []
    for layer in LAYERS:
        folder = eval_dir / f"mapper_dtw_norm_layer{layer:02d}"
        asr, speaker = pd.read_csv(folder / "asr_metrics.csv"), pd.read_csv(folder / "per_utterance.csv")
        for frame in (asr, speaker):
            if len(frame) != CLIPS or set(frame["severity"]) != {"severe"}:
                raise SystemExit(f"{folder}: expected {CLIPS} severe rows, got {len(frame)}")
        if set(asr["utterance_id"]) != set(speaker["utterance_id"]):
            raise SystemExit(f"{folder}: ASR and speaker rows cover different clips")
        records.append({"layer": layer, "clips": len(asr), "cer": asr["cer_edits"].sum() / asr["cer_ref_len"].sum(),
                        "spk_sim_other": speaker["spk_sim_other"].mean()})
    table = select(pd.DataFrame(records))
    table.round(4).to_csv(args.out, index=False)
    print(table.round(4).to_string(index=False))
    print(f"Stage 2 layer: {int(table.loc[table['chosen'], 'layer'].iloc[0])}")


if __name__ == "__main__":
    main()
