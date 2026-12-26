#!/usr/bin/env python3
"""Registered severe-only tests for the six DTW layers (docs/ablation_plan.md, Amendments 4 and 5).

308 severe test clips, 48 speakers, Stage 1 (mapper + UNIVERSAL_V1), native output:

  H3        spk_sim_other, shallow (3, 6) minus deep (18, 24); predicted higher (4 tests)
  H4        CER, deep minus shallow; predicted lower (4 tests)
  H5        CER, layer minus the distorted input (floor); predicted lower (6 tests)
  identity  spk_sim_other, layer minus floor (6 tests; secondary, no predicted direction)

Two-sided Wilcoxon signed-rank on the 48 per-speaker differences (a speaker's CER is
sum of edits / sum of reference characters), Holm within each family at alpha 0.05, 95%
speaker-clustered bootstrap CI (10,000 resamples, seed 42).

Decision: Holm p < 0.05 in the predicted direction is "supported", in the opposite
direction "contradicted" (for identity: "above floor" / "below floor"); anything else is
"not supported" ("no difference shown"). Seed rule of Amendment 4: a significant difference
below 0.02 is "undetermined" until it is re-run with seed 43.

Writes severe_table.csv, severe_tests.csv and severe_results.md to results/cv27_dtw_runs/.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import summarize_cv_eval as summarize  # noqa: E402
from ablation_tests import holm  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

LAYERS, FLOOR, SEED_MARGIN, ALPHA = [3, 6, 9, 12, 18, 24], "distorted", 0.02, 0.05
PAIRS = [(3, 18), (3, 24), (6, 18), (6, 24)]  # (shallow, deep)
CLIPS, SPEAKERS = 308, 48
ROWS = [(FLOOR, "floor (distorted input)"), *((n, f"layer {n}") for n in LAYERS),
        ("copysynth_tempo", "copysynth (distorted timeline)")]
# family: metric, predicted direction of b - a, [(b, a), ...]
FAMILIES = {
    "H3": ("spk_sim_other", "higher", [(shallow, deep) for shallow, deep in PAIRS]),
    "H4": ("cer", "lower", [(deep, shallow) for shallow, deep in PAIRS]),
    "H5": ("cer", "lower", [(layer, FLOOR) for layer in LAYERS]),
    "identity": ("spk_sim_other", None, [(layer, FLOOR) for layer in LAYERS]),
}


def folder(system):
    return f"mapper_dtw_norm_layer{system:02d}" if isinstance(system, int) else system


def label(system):
    return f"L{system}" if isinstance(system, int) else "floor" if system == FLOOR else system


def load_severe(eval_dir, system):
    """Severe rows of one system, indexed by clip, with spk_sim_other and the CER counts."""
    path = eval_dir / folder(system)
    speaker = pd.read_csv(path / "per_utterance.csv", usecols=["utterance_id", "severity", "client_id", "spk_sim_other"])
    asr = pd.read_csv(path / "asr_metrics.csv", usecols=["utterance_id", "severity", "cer_edits", "cer_ref_len"])
    frame = speaker[speaker["severity"] == "severe"].merge(
        asr[asr["severity"] == "severe"], on=["utterance_id", "severity"], validate="one_to_one")
    if len(frame) != CLIPS or frame["client_id"].nunique() != SPEAKERS or frame.isna().any().any():
        raise SystemExit(f"{path}: expected {CLIPS} complete severe rows from {SPEAKERS} speakers, got {len(frame)}")
    return frame.set_index("utterance_id").sort_index()


def paired(b, a, metric, n_boot):
    """b - a on the same clips: (difference, CI low, CI high, Wilcoxon p over speakers)."""
    if not b.index.equals(a.index):
        raise SystemExit("the systems cover different clips")
    clients = a["client_id"]
    if metric == "cer":
        if not (b["cer_ref_len"] == a["cer_ref_len"]).all():
            raise SystemExit("the systems were scored against different references")
        edits = b["cer_edits"] - a["cer_edits"]
        _, diff, low, high = summarize.cluster_ratio_bootstrap(edits, a["cer_ref_len"], clients, n_boot, 42)
        speakers = edits.groupby(clients).sum() / a["cer_ref_len"].groupby(clients).sum()
    else:
        change = b[metric] - a[metric]
        _, diff, low, high = summarize.cluster_bootstrap(change, clients, n_boot, 42)
        speakers = change.groupby(clients).mean()
    return diff, low, high, summarize.safe_wilcoxon(speakers)


def decide(diff, p_holm, predicted):
    if not p_holm < ALPHA:
        return "not supported" if predicted else "no difference shown"
    if abs(diff) < SEED_MARGIN:
        return "undetermined (seed 43)"
    observed = "higher" if diff > 0 else "lower"
    if predicted is None:
        return "above floor" if diff > 0 else "below floor"
    return "supported" if observed == predicted else "contradicted"


def run_tests(frames, n_boot):
    records = []
    for family, (metric, predicted, pairs) in FAMILIES.items():
        rows = []
        for b, a in pairs:
            diff, low, high, p = paired(frames[b], frames[a], metric, n_boot)
            rows.append({"family": family, "comparison": f"{label(b)} - {label(a)}", "metric": metric,
                         "predicted": predicted or "two-sided", "diff": diff, "ci_low": low, "ci_high": high, "p": p})
        for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = float(adjusted)
            row["decision"] = decide(row["diff"], adjusted, predicted)
        records += rows
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=None, help="default: <data root>/eval/test_full")
    parser.add_argument("--out", type=Path, default=ROOT / "results/cv27_dtw_runs")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()
    eval_dir = args.eval_dir or cv_data_root() / "eval/test_full"
    frames = {system: load_severe(eval_dir, system) for system, _ in ROWS}

    table = []
    for system, name in ROWS:
        frame = frames[system]
        cer = summarize.cluster_ratio_bootstrap(frame["cer_edits"], frame["cer_ref_len"], frame["client_id"], args.n_boot, 42)
        spk = summarize.cluster_bootstrap(frame["spk_sim_other"], frame["client_id"], args.n_boot, 42)
        table.append({"system": folder(system), "row": name,
                      **dict(zip(("cer", "cer_low", "cer_high"), cer[1:])),
                      **dict(zip(("spk_sim_other", "spk_low", "spk_high"), spk[1:]))})
    table, tests = pd.DataFrame(table), run_tests(frames, args.n_boot)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(args.out / "severe_table.csv", index=False)
    tests.to_csv(args.out / "severe_tests.csv", index=False, float_format="%.6g")

    lines = ["# DTW layers, severe (primary): registered tests", "",
             f"{CLIPS} severe test clips, {SPEAKERS} speakers, Stage 1 (mapper + UNIVERSAL_V1), native output. "
             "Mean [95% CI], speaker-clustered bootstrap. Method and decision rule: `scripts/dtw_severe_tests.py`.", "",
             "| system | CER (lower is better) | spk_sim_other (higher is better) |", "|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.row} | {summarize.fmt(r.cer, r.cer_low, r.cer_high)} | "
                     f"{summarize.fmt(r.spk_sim_other, r.spk_low, r.spk_high)} |")
    for family, part in tests.groupby("family", sort=False):
        lines += ["", f"## {family}: {part.metric.iloc[0]}, predicted {part.predicted.iloc[0]}", "",
                  "| comparison | diff [95% CI] | p | p Holm | decision |", "|---|---|---|---|---|"]
        lines += [f"| {r.comparison} | {summarize.fmt(r.diff, r.ci_low, r.ci_high)} | {r.p:.2g} | {r.p_holm:.2g} | "
                  f"**{r.decision}** |" for r in part.itertuples()]
    decisions = tests.set_index(["family", "comparison"])["decision"]
    lines += ["", "## Trade-off (needs both H3 and H4 for the pair)", "", "| pair | H3 | H4 | trade-off |", "|---|---|---|---|"]
    for shallow, deep in PAIRS:
        h3, h4 = decisions["H3", f"L{shallow} - L{deep}"], decisions["H4", f"L{deep} - L{shallow}"]
        verdict = "supported" if h3 == h4 == "supported" else "not supported"
        if verdict != "supported" and {h3, h4} <= {"supported", "undetermined (seed 43)"}:
            verdict = "undetermined (seed 43)"
        lines.append(f"| L{shallow} / L{deep} | {h3} | {h4} | **{verdict}** |")
    (args.out / "severe_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
