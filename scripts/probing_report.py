#!/usr/bin/env python3
"""Tables and figure of the layer probes from the saved scores (docs/probing_plan.md, Amendment 9).

Validation speakers only, descriptive. Every score is sum(num) / sum(den) over the 48 speakers, with 95% CIs from
10,000 speaker resamples shared by all scores, so differences are paired. Writes results/cv27_probing/
{probe_scores.csv, probe_results.md, layer_probes.png}.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from run_probing import CONDITIONS, LAYERS, WORK, load_clips  # noqa: E402
from src.evaluation.probes import Bootstrap  # noqa: E402

OUT = ROOT / "results/cv27_probing"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
TARGETS = {"speaker": ("#257de0", "o", "Speaker (2·AUC − 1)"), "f0": ("#f47230", "s", "F0 (R²)"),
           "content": ("#00b894", "D", "Content (1 − CER)")}
CHANCE = {"speaker": 0.5, "f0": 0.0}
CONTENT_NOTE = ("The encoder was fine-tuned with character CTC on Common Voice 7.0 Thai, which holds most of these "
                "clips: content scores do not show how it does on new speech.")
MIN_SPEAKERS = 10


def fmt(interval, digits=2):
    return "{:.{d}f} [{:.{d}f}, {:.{d}f}]".format(*interval, d=digits)


class Scores:
    def __init__(self):
        read = lambda kind: pd.concat([pd.read_csv(WORK / f"scores_{kind}_layer{n:02d}_{fit}.csv")  # noqa: E731
                                       for n in LAYERS for fit in CONDITIONS], ignore_index=True)
        self.speaker, self.f0 = pd.read_csv(WORK / "scores_speaker.csv"), read("f0")
        self.content, self.registered = read("contentfixed"), read("content")     # Deviation 1
        self.names = sorted(load_clips()["val"]["speaker_id"].unique())
        self.boot = Bootstrap(len(self.names))
        inside = pd.read_csv(OUT / "val_in_encoder_train.csv").set_index("clip_id")["in_encoder_train"]
        self.content["seen"] = self.content["clip"].map(inside)

    def separation(self, reader, pairing, k=1, speakers="all", projection=None, value="auc"):
        """Draws of the mean over speakers. The 21-speaker group gets its own resamples."""
        projection = projection or ("none" if reader == "ECAPA" else "LDA")
        s = self.speaker
        s = s[(s.reader == reader) & (s.pairing == pairing) & (s.k == k) & (s.speakers == speakers) & (s.projection == projection)]
        s = s.set_index("speaker")[value].sort_index()
        boot = self.boot if len(s) == len(self.names) else Bootstrap(len(s))
        return boot.draws(s, np.ones(len(s)))

    def ratio(self, frame, num, den):
        sums = frame.groupby("speaker")[[num, den]].sum().reindex(self.names, fill_value=0)
        return 1 - self.boot.draws(sums[num], sums[den])

    def pick(self, kind, layer, report, fit=None):
        frame = getattr(self, kind)
        return frame[(frame.layer == layer) & (frame.report == report) & (frame.fit == (fit or report))]

    def main(self, target, layer, condition, fit=None):
        if target == "speaker":
            return self.separation(f"layer{layer:02d}", f"{condition}-{condition}")
        num, den = ("error", "spread") if target == "f0" else ("edits", "length")
        return self.ratio(self.pick(target, layer, condition, fit), num, den)

    def chance(self, target, layer, condition):
        if target == "content":
            return self.ratio(self.pick("content", layer, condition), "edits_chance", "length_chance")
        return CHANCE[target]


def verdict(clean, severe, clean_chance, severe_chance):
    """The reading rules of the plan."""
    low = lambda draws: Bootstrap.interval(draws)[1]  # noqa: E731
    if not low(clean - clean_chance) > 0:
        return "not linearly readable from this layer"
    if not low(severe - severe_chance) > 0:
        return "not linearly readable after the distortion"
    return "reduced by the distortion" if low(clean - severe) > 0 else "no reduction shown"


def expected(target, draws):
    """The registered pattern: (holds, Spearman or best layer, the difference that decides)."""
    values = np.array([d[0] for d in draws])
    if target == "content":
        best = int(values.argmax())
        difference = Bootstrap.interval(draws[best] - draws[0])
        return LAYERS[best] >= 12 and difference[1] > 0, f"highest at layer {LAYERS[best]}", f"L{LAYERS[best]} − L3", difference
    rank = float(pd.Series(values).corr(pd.Series(range(len(values))), method="spearman"))
    difference = Bootstrap.interval(draws[0] - draws[-1])
    return rank < 0 and difference[1] > 0, f"Spearman {rank:+.2f}", "L3 − L24", difference


def figure(scores, main):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    x, titles = np.arange(len(LAYERS)), {"clean": "Clean input", "severe": "Severe distorted input"}
    for ax, condition in zip(axes, CONDITIONS):
        ax.axhline(0, color=MUTED, linewidth=1)
        for shift, (target, (color, marker, _)) in zip((-0.06, 0, 0.06), TARGETS.items()):
            scale = (lambda d: 2 * d - 1) if target == "speaker" else (lambda d: d)
            points = np.array([Bootstrap.interval(scale(main[target, n, condition])) for n in LAYERS])
            ax.errorbar(x + shift, points[:, 0], yerr=[points[:, 0] - points[:, 1], points[:, 2] - points[:, 0]], fmt="none",
                        ecolor=color, elinewidth=1.3, alpha=0.5, zorder=2)
            ax.plot(x + shift, points[:, 0], color=color, linewidth=2, marker=marker, markersize=8.5, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3)
        chance = [scores.chance("content", n, condition)[0] for n in LAYERS]
        ax.plot(x, chance, color=TARGETS["content"][0], linewidth=1.3, linestyle=":", zorder=1)
        ecapa = 2 * scores.separation("ECAPA", f"{condition}-{condition}")[0] - 1
        ax.axhline(ecapa, color=TARGETS["speaker"][0], linewidth=1.3, linestyle="--", zorder=1)
        ax.set_xticks(x, [str(n) for n in LAYERS])
        ax.set_xlabel("wav2vec2 layer", color=INK)
        ax.set_title(titles[condition], loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_ylim(top=1.02)
    axes[0].set_ylabel("Score (0 = chance, 1 = perfect)", color=INK)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=2, markersize=8, markeredgecolor="white", label=text)
               for c, m, text in TARGETS.values()]
    handles += [plt.Line2D([], [], color=TARGETS["speaker"][0], linestyle="--", linewidth=1.3, label="Speaker, ECAPA on the audio"),
                plt.Line2D([], [], color=TARGETS["content"][0], linestyle=":", linewidth=1.3, label="Content, chance level")]
    fig.suptitle("What a linear probe reads from each layer", x=0.01, y=0.985, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.01, 0.915, "Validation: 305 clips, 48 speakers not used for fitting. Bars: 95% speaker-level bootstrap CI. Compare layers within "
             "one curve, not one curve with another.\nContent: corrected probe (Deviation 1); the encoder was fine-tuned for this task on "
             "69% of these clips, so its level does not carry over to new speech.", fontsize=9.5, color=MUTED, va="center")
    fig.legend(handles=handles, loc="lower left", ncol=5, frameon=False, fontsize=9.5, labelcolor=INK, bbox_to_anchor=(0.003, 0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.91))
    fig.savefig(OUT / "layer_probes.png", dpi=160, facecolor="white")


def main():
    scores, interval = Scores(), Bootstrap.interval
    cells = {(t, n, c): scores.main(t, n, c) for t in TARGETS for n in LAYERS for c in CONDITIONS}
    names, records = {"speaker": "Speaker, AUC", "f0": "F0, R²", "content": "Content, 1 − CER"}, []
    lines = ["# Layer probes: speaker, F0 and content", "",
             "Validation: 305 clips, 48 speakers not used for fitting. Score [95% CI], 10,000 speaker resamples. Descriptive. "
             "Method and reading rules: `docs/probing_plan.md`. **Content comes from the corrected probe (Deviation 1)**; the "
             "registered one did not converge and is listed under secondary scores.", "", "## Main table", "",
             "| target | layer | clean | severe | clean − severe | reading |", "|---|---|---|---|---|---|"]
    for target in TARGETS:
        for n in LAYERS:
            clean, severe = (cells[target, n, c] for c in CONDITIONS)
            text = verdict(clean, severe, *(scores.chance(target, n, c) for c in CONDITIONS))
            lines.append(f"| {names[target]} | {n} | {fmt(interval(clean))} | {fmt(interval(severe))} | {fmt(interval(clean - severe))} | {text} |")
            for condition, draws in zip(CONDITIONS, (clean, severe)):
                chance = scores.chance(target, n, condition)
                records.append({"target": target, "layer": n, "condition": condition, **dict(zip(("score", "low", "high"), interval(draws))),
                                "chance": chance[0] if target == "content" else chance, "reading": text})
    lines += ["", "Chance: 0.5 for the speaker AUC, 0 for F0, and for content the same outputs against other speakers' sentences "
              f"({min(r['chance'] for r in records if r['target'] == 'content'):.2f} to {max(r['chance'] for r in records if r['target'] == 'content'):.2f}). "
              f"{CONTENT_NOTE}", "", "## Expected pattern (written before the run)", "",
              "| target | input | expected | seen | deciding difference | result |", "|---|---|---|---|---|---|"]
    for target in TARGETS:
        for condition in CONDITIONS:
            holds, seen, name, difference = expected(target, [cells[target, n, condition] for n in LAYERS])
            lines.append(f"| {names[target]} | {condition} | {'highest at 12, 18 or 24' if target == 'content' else 'falls with depth'} | {seen} | "
                         f"{name}: {fmt(difference)} | **{'as expected' if holds else 'mismatch'}** |")

    readers = [*(f"layer{n:02d}" for n in LAYERS), "ECAPA"]
    lines += ["", "## Speaker separation (AUC, 0.5 = chance)", "", "One LDA per layer, fitted on clean and severe train clips together.", "",
              "| reader | clean – clean | severe – severe | severe – clean | severe – clean, 2 clips averaged | severe – clean, no LDA |", "|---|---|---|---|---|---|"]
    for r in readers:
        row = [scores.separation(r, p) for p in ("clean-clean", "severe-severe", "severe-clean")] + [scores.separation(r, "severe-clean", 2)]
        lines.append(f"| {r} | " + " | ".join(fmt(interval(d)) for d in row) + " | "
                     + ("–" if r == "ECAPA" else fmt(interval(scores.separation(r, "severe-clean", projection="none")))) + " |")
    lines += ["", "Clips averaged per side, the 21 speakers with 8 clips:", "",
              "| reader | severe – clean, k = 1 | k = 2 | k = 4 | k = 4 − k = 1 | clean – clean, k = 4 |", "|---|---|---|---|---|---|"]
    for r in readers:
        k1, k2, k4 = (scores.separation(r, "severe-clean", k, "8 clips") for k in (1, 2, 4))
        lines.append(f"| {r} | " + " | ".join(fmt(interval(d)) for d in (k1, k2, k4, k4 - k1, scores.separation(r, "clean-clean", 4, "8 clips"))) + " |")
    lines += ["", "Mean cosine gap, own speaker minus others (single clips); not comparable between readers:", "",
              "| reader | clean – clean | severe – severe | severe – clean |", "|---|---|---|---|"]
    lines += [f"| {r} | " + " | ".join(fmt(interval(scores.separation(r, p, value='gap')), 3) for p in ("clean-clean", "severe-severe", "severe-clean")) + " |"
              for r in readers]
    permuted = scores.speaker[scores.speaker.speakers == "permuted"].groupby(["reader", "projection", "pairing"])["auc"].mean()
    lines += ["", f"Check with permuted speakers: AUC {permuted.min():.3f} to {permuted.max():.3f}."]

    lines += ["", "## Secondary scores", "", "| layer | F0 melody only, clean | F0 melody only, severe | F0: fitted on clean, severe input | content: fitted on clean, severe input |",
              "|---|---|---|---|---|"]
    for n in LAYERS:
        row = [scores.ratio(scores.pick("f0", n, c), "error_within", "spread_within") for c in CONDITIONS]
        row += [scores.main(t, n, "severe", "clean") for t in ("f0", "content")]
        lines.append(f"| {n} | " + " | ".join(fmt(interval(d)) for d in row) + " |")
    lines += ["", "Content with the registered probe, which did not converge (Deviation 1):", "",
              "| layer | clean | severe | fitted on clean, severe input |", "|---|---|---|---|"]
    for n in LAYERS:
        row = [scores.ratio(scores.pick("registered", n, *c), "edits", "length") for c in (("clean",), ("severe",), ("severe", "clean"))]
        lines.append(f"| {n} | " + " | ".join(fmt(interval(d)) for d in row) + " |")
    medians = {c: [np.nanmedian(t) if np.isfinite(t).any() else np.nan for t in np.split(
        np.load(WORK / f"val_{c}_f0.npy"), np.load(WORK / f"val_{c}_borders.npy")[1:-1])] for c in CONDITIONS}
    shift = np.subtract(medians["severe"], medians["clean"])
    lines += ["", f"The distortion moves the median F0 of a clip by {np.nanmean(np.abs(shift)):.1f} semitones on average "
              f"(mean {np.nanmean(shift):+.1f}, SD {np.nanstd(shift):.1f}); between the clean clips the SD is {np.nanstd(medians['clean']):.1f}."]

    overlap = pd.read_csv(OUT / "encoder_overlap.csv").set_index("split")
    lines += ["", "## Overlap with the encoder's training data", "", "| split | clips | in its train list | in its dev or test list | sentence in its train list | speakers seen |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {s} | {r.clips} | {r.in_encoder_train} ({r.in_encoder_train / r.clips:.0%}) | {r.in_encoder_dev + r.in_encoder_test} | "
              f"{r.sentence_in_encoder_train} ({r.sentence_in_encoder_train / r.clips:.0%}) | {r.speakers_seen} of {r.speakers} |" for s, r in overlap.iterrows()]
    unseen = scores.content[~scores.content["seen"]]
    count = unseen["speaker"].nunique()
    lines += ["", f"Validation clips outside its train list: {unseen['clip'].nunique()}, from {count} speakers. {CONTENT_NOTE}"]
    if count >= MIN_SPEAKERS:
        lines += ["", "| layer | clean, seen clips | clean, unseen clips | severe, seen clips | severe, unseen clips |", "|---|---|---|---|---|"]
        for n in LAYERS:
            row = []
            for c in CONDITIONS:
                part = scores.pick("content", n, c)
                for seen in (True, False):
                    sums = part[part["seen"] == seen].groupby("speaker")[["edits", "length"]].sum()
                    row.append(1 - Bootstrap(len(sums)).draws(sums["edits"], sums["length"]))
            lines.append(f"| {n} | " + " | ".join(fmt(interval(d)) for d in row) + " |")
    pd.DataFrame(records).to_csv(OUT / "probe_scores.csv", index=False, float_format="%.5f")
    (OUT / "probe_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    figure(scores, cells)


if __name__ == "__main__":
    main()
