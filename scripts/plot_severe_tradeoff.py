#!/usr/bin/env python3
"""spk_sim_other against CER per DTW layer, severe test clips, with 95% CIs.

Reads results/cv27_dtw_runs/severe_table.csv (scripts/dtw_severe_tests.py) and writes
severe_spk_vs_cer.png next to it. Left: all systems. Right: zoom on the layers and floor.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/cv27_dtw_runs"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
STYLE = {"layer": ("#257de0", "o", "DTW layers (mapper + vocoder)"), "floor": ("#f47230", "s", "Floor: distorted input"),
         "copysynth": ("#00b894", "D", "Copy synthesis: vocoder ceiling")}
# label offset in points and alignment, zoom panel
OFFSETS = {"layer 3": (8, 8), "layer 6": (8, 8), "layer 9": (-8, 8), "layer 12": (8, 8), "layer 18": (8, 8),
           "layer 24": (8, 8), "floor": (-8, 8)}


def draw(ax, table):
    for r in table.itertuples():
        color, marker, _ = STYLE[r.kind]
        ax.errorbar(r.cer, r.spk_sim_other, xerr=[[r.cer - r.cer_low], [r.cer_high - r.cer]],
                    yerr=[[r.spk_sim_other - r.spk_low], [r.spk_high - r.spk_sim_other]], fmt="none", ecolor=color,
                    elinewidth=1.2, alpha=0.45, zorder=2)
        ax.plot(r.cer, r.spk_sim_other, marker, color=color, markersize=9, markeredgecolor="white",
                markeredgewidth=1.5, zorder=3)
    ax.set_xlabel("CER (Whisper large-v3), lower is better", color=INK)
    ax.set_ylabel("Speaker similarity (spk_sim_other), higher is better", color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def main():
    table = pd.read_csv(OUT / "severe_table.csv")
    table["kind"] = ["floor" if s == "distorted" else "copysynth" if s.startswith("copysynth") else "layer"
                     for s in table["system"]]
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(12.5, 5.8), width_ratios=[1, 1.45])
    draw(full, table)
    full.set(xlim=(0, 0.9), ylim=(0, 0.65))
    full.set_title("All systems", loc="left", fontsize=11, color=INK)
    near = table[table["kind"] != "copysynth"]
    draw(zoom, near)
    zoom.set(xlim=(0.59, 0.84), ylim=(0.13, 0.30))
    zoom.set_title("Zoom: DTW layers and floor", loc="left", fontsize=11, color=INK)
    for r in near.itertuples():
        name = "floor" if r.kind == "floor" else r.row
        dx, dy = OFFSETS[name]
        zoom.annotate(name, (r.cer, r.spk_sim_other), xytext=(dx, dy), textcoords="offset points", color=INK,
                      fontsize=10, ha="left" if dx > 0 else "right")
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="none", markersize=8, label=text)
               for c, m, text in STYLE.values()]
    fig.suptitle("No DTW layer has a lower CER than the distorted input; shallow layers have higher spk_sim_other",
                 x=0.01, y=0.985, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.01, 0.925, "Severe test set, 308 clips, 48 speakers, Stage 1. Bars: 95% speaker-clustered bootstrap CI. "
             "Better is up and to the left.", fontsize=10, color=MUTED)
    fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=10, labelcolor=INK, bbox_to_anchor=(0.003, 0))
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(OUT / "severe_spk_vs_cer.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
