#!/usr/bin/env python3
"""Descriptive non-ASR tables for the six DTW layers (docs/ablation_plan.md, Amendment 4).

Per severity: distorted floor, copy synthesis, tempo (oracle) and dtw runs, as mean with a
speaker-clustered bootstrap 95% CI. No hypothesis is tested here: H3-H5 are decided
together once CER exists. Severe is primary, mild and moderate are secondary.

MEASUREMENT ONLY: stoi/pesq (both variants), F0, V/UV, HNR and mel_l1_clean put the output
on the clean timeline with tempo_segments before scoring. The systems never see it.
spk_sim_other is measured on the native output and needs no timeline. The floor has no mel
to vocode, so its STOI/PESQ exist only as the waveform inverse warp (stoi_wave, pesq_wave),
and its F0, V/UV and HNR also come from that signal.

Writes nonasr_by_severity.csv and nonasr_summary.md to results/cv27_dtw_runs/.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import summarize_cv_eval as summarize  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

LAYERS = [3, 6, 9, 12, 18, 24]
SYSTEMS = [("distorted", "floor (distorted input)"),
           *((f"mapper_dtw_norm_layer{n:02d}", f"dtw layer {n}") for n in LAYERS),
           *((f"mapper_tempo_norm_layer{n:02d}", f"tempo oracle layer {n}") for n in LAYERS if n != 24),
           ("copysynth_tempo", "copysynth (distorted timeline)"), ("copysynth_clean", "copysynth (clean timeline)")]
SEVERITIES = ["severe", "moderate", "mild"]
METRICS = {"stoi_melwarp": "STOI", "pesq_melwarp": "PESQ", "stoi": "STOI wave", "pesq": "PESQ wave",
           "spk_sim_other": "spk_sim_other", "f0_corr": "F0 corr", "f0_rmse_st": "F0 RMSE (st)",
           "vuv_agree": "V/UV agree", "hnr_db": "HNR (dB)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=None, help="default: <data root>/eval/test_full")
    parser.add_argument("--out", type=Path, default=ROOT / "results/cv27_dtw_runs")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--dtw-dir", type=Path, default=None, help="where the dtw folders are (default: --eval-dir)")
    parser.add_argument("--severities", nargs="+", choices=SEVERITIES, default=SEVERITIES)
    args = parser.parse_args()
    eval_dir = args.eval_dir or cv_data_root() / "eval" / "test_full"
    rows, keys, clean_hnr = [], None, {}
    for name, label in SYSTEMS:
        folder = (args.dtw_dir or eval_dir) / name if "_dtw_" in name else eval_dir / name
        df = pd.read_csv(folder / "per_utterance.csv")
        pitch = folder / "pitch_metrics.csv"
        if "f0_corr" not in df.columns:
            df = df.merge(pd.read_csv(pitch), on=["utterance_id", "severity"], validate="one_to_one")
        df = df[df["severity"].isin(args.severities)]
        covered = set(zip(df["utterance_id"], df["severity"]))
        if len(df) != 308 * len(args.severities) or (keys is not None and covered != keys):
            raise SystemExit(f"{name}: {len(df)} rows or different clips")
        keys = covered
        for severity, part in df.groupby("severity"):
            clean_hnr[severity] = part["hnr_clean_db"].mean()
            for metric in METRICS:
                n, mean, low, high = summarize.cluster_bootstrap(part[metric], part["client_id"], args.n_boot, 42)
                rows.append({"system": name, "row": label, "severity": severity, "metric": metric, "n": n,
                             "mean": mean, "ci_low": low, "ci_high": high})
    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out / "nonasr_by_severity.csv", index=False)

    lines = ["# DTW layers: non-ASR metrics on the test set", "",
             "308 clips per severity, 48 speakers. Mean [95% CI], speaker-clustered bootstrap. Descriptive: no "
             "hypothesis (H3-H5) is decided until CER is in.", "",
             "STOI, PESQ, F0, V/UV and HNR use `tempo_segments` to put the output on the clean timeline. This is "
             "**measurement only**; the DTW systems never see it. `spk_sim_other` uses the native output.", "",
             "\"wave\" is the waveform inverse warp, the only STOI/PESQ the floor has. Compare the floor with the "
             "other rows on those columns only. The tempo layer-24 run is invalid (Deviation 3) and left out."]
    for severity in [s for s in SEVERITIES if s in args.severities]:
        role = "primary" if severity == "severe" else "secondary"
        lines += ["", f"## {severity.capitalize()} ({role})", "", f"Clean clips' HNR: {clean_hnr[severity]:.2f} dB.", "",
                  "| system | " + " | ".join(METRICS.values()) + " |", "|" + "---|" * (len(METRICS) + 1)]
        part = table[table["severity"] == severity].set_index(["system", "metric"])
        for name, label in SYSTEMS:
            cells = [part.loc[(name, metric)] for metric in METRICS]
            lines.append(f"| {label} | " + " | ".join(
                "–" if not c["n"] else summarize.fmt(c["mean"], c["ci_low"], c["ci_high"], 3) for c in cells) + " |")
    (args.out / "nonasr_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table[table["severity"] == "severe"].pivot(index="row", columns="metric", values="mean")
          .reindex([label for _, label in SYSTEMS])[list(METRICS)].round(3).to_string())


if __name__ == "__main__":
    main()
