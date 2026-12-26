#!/usr/bin/env python3
"""Severe Stage 1 results on the test clips that the encoder was not fine-tuned on (docs/ablation_plan.md, Amendment 10).

Reads stored per-clip scores only: CER and spk_sim_other through dtw_severe_tests.load_severe, spk_margin from
<data root>/eval/margin_exploratory_test.csv, clip flags from results/cv27_probing/test_in_encoder_train.csv.
Writes unseen_table.csv, unseen_tests.csv and unseen_results.md to results/cv27_dtw_runs/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import summarize_cv_eval as summarize  # noqa: E402
from ablation_tests import holm  # noqa: E402
from dtw_severe_tests import ALPHA, FAMILIES, FLOOR, LAYERS, PAIRS, ROWS, folder, label, load_severe, paired  # noqa: E402
from src.utils.config import cv_data_root  # noqa: E402

OUT, N_BOOT = ROOT / "results/cv27_dtw_runs", 10000
COMPARISONS = {**{name: (metric, pairs) for name, (metric, _, pairs) in FAMILIES.items()},
               "margin, H3 pairs": ("spk_margin", PAIRS), "margin, floor": ("spk_margin", [(n, FLOOR) for n in LAYERS])}
METRICS = ("cer", "spk_sim_other", "spk_margin")


def terms(frame, metric):
    """(numerator, denominator) per clip, so every metric is a ratio of sums."""
    return (frame["cer_edits"], frame["cer_ref_len"]) if metric == "cer" else (frame[metric], pd.Series(1.0, frame.index))


def seen_minus_unseen(b, a, metric, seen):
    """Effect b - a on seen clips minus the effect on unseen clips; 95% CI from resampling all speakers."""
    codes, speakers = pd.factorize(a["client_id"], sort=True)
    k = len(speakers)
    weights = np.random.default_rng(42).multinomial(k, np.full(k, 1.0 / k), size=N_BOOT)
    (top_b, size), (top_a, _) = terms(b, metric), terms(a, metric)
    point, draws = 0.0, 0.0
    for part, sign in ((seen, 1), (~seen, -1)):
        top, bottom = (np.bincount(codes, weights=np.where(part, v, 0), minlength=k) for v in (top_b - top_a, size))
        point, draws = point + sign * top.sum() / bottom.sum(), draws + sign * (weights @ top) / (weights @ bottom)
    return point, *np.percentile(draws, [2.5, 97.5])


def reading(full, full_p, unseen, unseen_p):
    if full_p < ALPHA:
        return "changed" if full * unseen < 0 else "unchanged" if unseen_p < ALPHA else "weaker evidence"
    return "changed" if unseen_p < ALPHA else "unchanged"


def main():
    root = cv_data_root()
    margins = pd.read_csv(root / "eval/margin_exploratory_test.csv").set_index(["system", "utterance_id"])["spk_margin"]
    flags = pd.read_csv(ROOT / "results/cv27_probing/test_in_encoder_train.csv").set_index("clip_id")
    frames = {}
    for system, _ in ROWS:
        frame = load_severe(root / "eval/test_full", system)
        frames[system] = frame.assign(spk_margin=margins.loc[folder(system)].reindex(frame.index))
        if frames[system]["spk_margin"].isna().any():
            raise SystemExit(f"{folder(system)}: spk_margin is missing for some clips")
    index = frames[FLOOR].index
    flags = flags.loc[index]
    seen = flags["in_encoder_train"].to_numpy(bool)
    subsets = {"all": np.ones(len(index), bool), "seen": seen, "unseen": ~seen,
               "unseen, sentence unseen": ~seen & ~flags["sentence_in_encoder_train"].to_numpy(bool),
               "unseen, speaker unseen": ~seen & ~flags["speaker_in_encoder_train"].to_numpy(bool)}

    table = []
    for name, mask in subsets.items():
        for system, row in ROWS:
            part = frames[system][mask]
            for metric in METRICS:
                _, value, low, high = summarize.cluster_ratio_bootstrap(*terms(part, metric), part["client_id"], N_BOOT, 42)
                table.append({"subset": name, "clips": len(part), "speakers": part["client_id"].nunique(), "system": folder(system),
                              "row": row, "metric": metric, "value": value, "ci_low": low, "ci_high": high})
    table = pd.DataFrame(table)

    records = []
    for family, (metric, pairs) in COMPARISONS.items():
        results = {name: [paired(frames[b][subsets[name]], frames[a][subsets[name]], metric, N_BOOT) for b, a in pairs]
                   for name in ("all", "unseen")}
        adjusted = {name: holm([r[3] for r in rows]) for name, rows in results.items()}
        for i, (b, a) in enumerate(pairs):
            full, unseen = results["all"][i], results["unseen"][i]
            gap = seen_minus_unseen(frames[b], frames[a], metric, seen)
            records.append({"family": family, "metric": metric, "comparison": f"{label(b)} - {label(a)}",
                            "all": full[0], "all_low": full[1], "all_high": full[2], "all_p_holm": float(adjusted["all"][i]),
                            "unseen": unseen[0], "unseen_low": unseen[1], "unseen_high": unseen[2],
                            "unseen_p_holm": float(adjusted["unseen"][i]),
                            "seen_minus_unseen": gap[0], "gap_low": gap[1], "gap_high": gap[2],
                            "reading": reading(full[0], adjusted["all"][i], unseen[0], adjusted["unseen"][i])})
    tests = pd.DataFrame(records)

    stored = pd.read_csv(OUT / "severe_tests.csv").set_index(["family", "comparison"])
    ours = tests[tests["family"].isin(FAMILIES)].set_index(["family", "comparison"])
    if (ours["all"] - stored["diff"]).abs().max() > 1e-6 or (ours["all_p_holm"] / stored["p_holm"] - 1).abs().max() > 1e-4:
        raise SystemExit("the full-set results do not reproduce severe_tests.csv")

    table.to_csv(OUT / "unseen_table.csv", index=False, float_format="%.5f")
    tests.to_csv(OUT / "unseen_tests.csv", index=False, float_format="%.6g")
    cell = table.set_index(["subset", "row", "metric"])
    lines = ["# Severe test clips the encoder was not fine-tuned on: sensitivity analysis", "",
             "Amendment 10 of `docs/ablation_plan.md`. Stored Stage 1 outputs and scores, no new inference. Mean [95% CI], "
             "speaker-clustered bootstrap. The registered decisions stay those of the full set."]
    for name in subsets:
        part = table[table["subset"] == name].iloc[0]
        lines += ["", f"## {name}: {part.clips} clips, {part.speakers} speakers", "",
                  "| system | CER | spk_sim_other | spk_margin |", "|---|---|---|---|"]
        lines += [f"| {row} | " + " | ".join(summarize.fmt(*cell.loc[(name, row, m), ["value", "ci_low", "ci_high"]]) for m in METRICS)
                  + " |" for _, row in ROWS]
    for family, part in tests.groupby("family", sort=False):
        lines += ["", f"## {family}: {part.metric.iloc[0]}", "",
                  "| comparison | all 308 | p Holm | unseen 93 | p Holm | seen minus unseen | reading |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.comparison} | {summarize.fmt(r.all, r.all_low, r.all_high)} | {r.all_p_holm:.2g} | "
                  f"{summarize.fmt(r.unseen, r.unseen_low, r.unseen_high)} | {r.unseen_p_holm:.2g} | "
                  f"{summarize.fmt(r.seen_minus_unseen, r.gap_low, r.gap_high)} | {r.reading} |" for r in part.itertuples()]
    lines += ["", "## Post hoc: why the CER of the floor differs between seen and unseen clips", "",
              "Added after the tables above. CER has no upper limit, so a few clips where Whisper writes far too much text can move "
              "a pooled CER. \"Capped\" counts at most as many edits as reference characters per clip.", "",
              "| system | clips with CER > 1.5, seen / unseen | median clip CER, seen / unseen | capped CER, seen / unseen |", "|---|---|---|---|"]
    for system, row in ROWS:
        edits, size = frames[system]["cer_edits"], frames[system]["cer_ref_len"]
        cer, capped, parts = edits / size, np.minimum(edits, size), (seen, ~seen)
        lines.append(f"| {row} | " + " | ".join([" / ".join(str(int((cer[m] > 1.5).sum())) for m in parts),
                                                 " / ".join(f"{np.median(cer[m]):.3f}" for m in parts),
                                                 " / ".join(f"{capped[m].sum() / size[m].sum():.3f}" for m in parts)]) + " |")
    (OUT / "unseen_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
