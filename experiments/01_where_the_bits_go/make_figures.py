"""Two figures for the README, drawn from results.json and time_extra_dev.json.

    .venv/bin/python experiments/01_where_the_bits_go/make_figures.py

figures/reference_rows.png     every compressed reference row of the validation day, bits per message
figures/gaps_under_2500ns.png  how many gaps of each length there are below 2.5 microseconds

Nothing is computed here that is not already in the two json files.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"                      # Track B, Track A


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)


def reference_rows(R):
    name = "panel 2019-12-30 (validation)"
    grid, tool = R["baselines"]["compressed_bpm"][name], R["baselines"]["best_tool"][name]
    sc = R["ladder"]["scopes"][name]
    nice = {"xz-9e": "xz", "7z-ppmd-o32-2g": "7z PPMd", "bzip2-9": "bzip2", "gzip-9": "gzip", "zstd-19": "zstd", "zstd-22-long31": "zstd -22"}
    what = {"csv/together": "CSV", "packed/together": "packed rows", "columns/together": "raw columns, one file",
            "columns/separate": "raw columns, a file each", "delta/together": "delta columns, one file",
            "delta/separate": "delta columns, a file each", "canonA/together": "canonical columns + ids, one file",
            "canonA/separate": "canonical columns + ids, a file each", "canonB/together": "canonical columns, one file",
            "canonB/separate": "canonical columns, a file each"}
    bars = [(f"{label}: {nice[tool[v]]}", grid[v][tool[v]], BLUE if v.startswith("canonB") else ORANGE) for v, label in what.items()]
    toy = [r["track_B_bpm"] for r in R["summary"][name] if r["row"].startswith("toy codec")]
    if toy:
        bars.append(("toy codec of the foundation", toy[0], BLUE))
    bars += [(f"ladder rung {k}", sc["rungs"]["fast"][str(k)]["total"], BLUE) for k in range(4)]
    bars += [("ladder4 (rung 4, a real file)", sc["ladder4"]["bpm_B"], BLUE), ("ladder4 + ids", sc["ladder4"]["bpm_A"], ORANGE)]
    bars.sort(key=lambda b: -b[1])
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(bars) + 1.7), facecolor=SURFACE)
    style(ax)
    y = np.arange(len(bars))[::-1]
    ax.barh(y, [b[1] for b in bars], height=0.55, color=[b[2] for b in bars])
    for yi, (label, v, _) in zip(y, bars):
        ax.text(v + 0.6, yi, f"{v:.1f}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(y, [b[0] for b in bars], fontsize=9, color=INK2)
    ax.set_xlim(0, 72)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("bits per message", color=INK2, fontsize=9)
    native = R["baselines"]["reference"][name]["native_bpm"]
    fig.suptitle("Bits per message of every compressed row, validation day, 24 symbols", x=0.02, ha="left", fontsize=11, color=INK)
    fig.text(0.02, 0.945, f"A native ITCH message is {native:.1f} bits. Tools: the best of six on each representation.", fontsize=9, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(handles, ["Track A: with the real order ids", "Track B: ids relabelled"], frameon=False, fontsize=9,
              loc="lower right", bbox_to_anchor=(1.0, 0.18), labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE / "figures/reference_rows.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def short_gaps(X):
    fine = np.array(X["panel_val_fine_gap_hist_1ns"])[:2500]
    counts = fine.reshape(250, 10).sum(1).astype(float)   # 10 ns bins
    counts[0] -= fine[0]                                  # leave the zero gaps out
    x = np.arange(250) * 10 + 5
    fig, ax = plt.subplots(figsize=(9.5, 3.6), facecolor=SURFACE)
    style(ax)
    ax.fill_between(x, counts, color=BLUE, alpha=0.10, linewidth=0)
    ax.plot(x, counts, color=BLUE, linewidth=2, solid_joinstyle="round")
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 2500)
    ax.set_ylim(0, None)
    ax.set_xticks(range(0, 2501, 250))
    ax.yaxis.set_major_formatter(lambda v, _: f"{int(v / 1000)}K" if v else "0")
    ax.set_xlabel("gap to the previous message of the same symbol, ns (10 ns bins)", color=INK2, fontsize=9)
    first = int(np.flatnonzero(fine[1:])[0]) + 1
    fig.suptitle("Number of gaps of each length below 2.5 microseconds, validation day, 24 symbols", x=0.02, ha="left", fontsize=11, color=INK)
    fig.text(0.02, 0.885, f"The shortest positive gap is {first} ns. Gaps of exactly 0 ({int(fine[0]):,}) are left out.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(HERE / "figures/gaps_under_2500ns.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    reference_rows(json.loads((HERE / "results.json").read_text()))
    short_gaps(json.loads((HERE / "time_extra_dev.json").read_text()))
    print("wrote figures/reference_rows.png and figures/gaps_under_2500ns.png")


if __name__ == "__main__":
    main()
