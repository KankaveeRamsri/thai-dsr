#!/usr/bin/env python3
"""Tests of docs/sp_baseline_plan.md (Amendment 7): layer 3 against the signal-processing baselines.

Test split: families B1-B5 and the wording rule. Validation split: the same numbers for spk_sim_other and
spk_margin, descriptive only (the settings were chosen there). Statistics as in dtw_severe_tests.py.
Until Whisper has scored all four baselines, the test report holds B1-B3 only and says that CER is pending.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import summarize_cv_eval as summarize  # noqa: E402
from ablation_tests import holm  # noqa: E402
from dtw_severe_tests import decide, paired  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

SP, SYSTEMS = ["SP1", "SP2", "SP3"], ["floor", "SP1", "SP2", "SP3", "SP2-voc", "L3"]
FAMILIES = {
    "B1": ("spk_sim_other", "higher", [("L3", s) for s in SP]),
    "B2": ("spk_sim_other", None, [(s, "floor") for s in SP]),
    "B3": ("spk_margin", "higher", [("L3", s) for s in ["floor", *SP]]),
    "B4": ("cer", None, [(s, "floor") for s in SP]),
    "B5": ("cer", None, [("L3", s) for s in SP]),
}
CER_NOTE = ("SP1-SP3 are tuned for spk_sim_other, so their CER is not the best a signal-processing baseline "
            "could reach.")
CLEANER = "the gain may come from cleaner audio"


def wording(tests):
    """The sentence the plan allows, from the B1 and B3 decisions."""
    b1, b3 = (set(tests.loc[tests["family"] == f, "decision"]) for f in ("B1", "B3"))
    if b1 != {"supported"}:
        extra = "; a baseline scores higher than layer 3" if "contradicted" in b1 else ""
        return f"not shown to exceed signal processing (not the same as equal){extra}; {CLEANER}"
    if b3 != {"supported"}:
        return f"more than simple signal processing gives, but {CLEANER}"
    return "more than simple signal processing gives, and closer to the speaker's voice"


def run_tests(frames, n_boot, families=FAMILIES):
    records = []
    for family, (metric, predicted, pairs) in families.items():
        rows = []
        for b, a in pairs:
            diff, low, high, p = paired(frames[b], frames[a], metric, n_boot)
            rows.append({"family": family, "comparison": f"{b} - {a}", "metric": metric, "diff": diff,
                         "ci_low": low, "ci_high": high, "p": p})
        for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
            decision = decide(row["diff"], adjusted, predicted)
            row.update(p_holm=float(adjusted), decision={"above floor": "higher", "below floor": "lower"}.get(decision, decision))
        records += rows
    return pd.DataFrame(records)


def gain_share(frames, system, n_boot, metric="spk_sim_other"):
    """(system - floor) / (L3 - floor) with a speaker-clustered bootstrap CI."""
    floor = frames["floor"]
    return summarize.cluster_ratio_bootstrap(frames[system][metric] - floor[metric], frames["L3"][metric] - floor[metric],
                                             floor["client_id"], n_boot, 42)[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()
    source, out = cv_data_root() / f"eval/sp_baseline_{args.split}", ROOT / "results/cv27_sp_baseline"
    test, frames = args.split == "test", {}
    scored = [(source / s / "asr_metrics.csv").exists() for s in (*SP, "SP2-voc")]
    with_cer = test and all(scored)
    for system in SYSTEMS:
        frame = pd.read_csv(source / system / "per_utterance.csv")
        if with_cer:
            asr = {"L3": "test_full/mapper_dtw_norm_layer03", "floor": "test_full/distorted"}.get(system, f"sp_baseline_test/{system}")
            cer = pd.read_csv(source.parent / asr / "asr_metrics.csv", usecols=["utterance_id", "severity", "cer_edits", "cer_ref_len"])
            frame = frame.merge(cer[cer["severity"] == "severe"], on=["utterance_id", "severity"], validate="one_to_one")
        if len(frame) != (308 if test else 305) or frame.isna().any().any():
            raise SystemExit(f"{system}: incomplete scores")
        frames[system] = frame.set_index("utterance_id").sort_index()

    lines = [f"# Signal-processing baseline, severe, {args.split} split", ""]
    if not test:
        lines += ["**Descriptive only.** The SP settings were chosen on these clips. No claim is made from this table, and "
                  "CER was not measured (it plays no part in the choice).", ""]
    elif not with_cer:
        lines += ["**CER is pending** (B4 and B5): the Whisper run of the four baselines is not finished.", ""]
    lines += ["| system | spk_sim_other [95% CI] | spk_margin [95% CI] | share of the L3 gain |" + (" CER* |" if with_cer else ""),
              "|---|---|---|---|" + ("---|" if with_cer else "")]
    for system, frame in frames.items():
        cells = [summarize.fmt(*summarize.cluster_bootstrap(frame[m], frame["client_id"], args.n_boot, 42)[1:])
                 for m in ("spk_sim_other", "spk_margin")]
        cells.append("–" if system in ("floor", "L3") else summarize.fmt(*gain_share(frames, system, args.n_boot), digits=2))
        if with_cer:
            cells.append(summarize.fmt(*summarize.cluster_ratio_bootstrap(
                frame["cer_edits"], frame["cer_ref_len"], frame["client_id"], args.n_boot, 42)[1:]))
        lines.append(f"| {system} | " + " | ".join(cells) + " |")
    if with_cer:
        lines += ["", f"\\* {CER_NOTE}"]
    tests = run_tests(frames, args.n_boot, FAMILIES if with_cer else {f: FAMILIES[f] for f in ("B1", "B2", "B3")})
    for family, part in tests.groupby("family", sort=False):
        lines += ["", f"## {family}: {part.metric.iloc[0]}", "", *([CER_NOTE, ""] if family in ("B4", "B5") else []),
                  "| comparison | diff [95% CI] | p Holm |" + (" decision |" if test else ""), "|---|---|---|" + ("---|" if test else "")]
        lines += [f"| {r.comparison} | {summarize.fmt(r.diff, r.ci_low, r.ci_high)} | {r.p_holm:.2g} |"
                  + (f" **{r.decision}** |" if test else "") for r in part.itertuples()]
    if test:
        lines += ["", "## Layer 3 minus SP2-voc (descriptive, no decision)", "", "| metric | diff [95% CI] |", "|---|---|"]
        lines += [f"| {m} | {summarize.fmt(*paired(frames['L3'], frames['SP2-voc'], m, args.n_boot)[:3])} |"
                  for m in ("spk_sim_other", "spk_margin")]
        lines += ["", f"**Allowed wording:** layer 3 gives {wording(tests)}."]
    (tests if test else tests.drop(columns="decision")).to_csv(out / f"{args.split}_tests.csv", index=False, float_format="%.6g")
    (out / f"{args.split}_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
