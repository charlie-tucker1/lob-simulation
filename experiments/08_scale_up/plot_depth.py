# Author: Claude Code, 2026-12-01
"""The long-rollout scorecard for the talk: distance from real (in floors) against the number of messages a model has
already generated, one line per model size, read from experiments/14_long_scorecard/results.json (set "main":
14 stocks, 859 starts, blocks of 400 messages at depths 0, 2,000, 4,000 and 8,000; README.md there defines it).

    ./.venv/bin/python experiments/08_scale_up/plot_depth.py     -> figures/depth_scorecard.png and .json

The sizes take the blue ramp of plot_ladder.py (light = small). One more line, dashed in the second hue, is a model
with the one-number clock repair: better at the start, worse after thousands of messages. These floors are on the
long scorecard's own scale (fewer starts than the 400-message scorecard, so a larger floor): not to be mixed.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "14_long_scorecard" / "results.json"
OUT = HERE / "figures"
PAPER, INK, SOFT, MUTED, GRID = "#FFFFFF", "#111111", "#333333", "#777777", "#E5E7EB"
ORANGE = "#d9730d"
SIZES = [("ladder_M_5d_2p_seed0", "7.6M", "#84b9f3"), ("ladder_L_5d_2p_seed0", "31M", "#519ced"), ("ladder_XL_5d_2p_seed0", "95M", "#257de0"),
         ("ladder_XXL_5d_2p_seed0", "216M", "#1757ac"), ("ladder_H_5d_2p_seed0", "413M", "#0e3d7e")]
REPAIRED = ("ladder_XXL_5d_2p_tiltfit_seed0", "216M, clock repaired")
DEPTHS = ["0", "2000", "4000", "8000"]


def main():
    labels = json.loads(RES.read_text())["labels"]
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=200)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    drawn = {}
    ax.axhline(1.0, color=INK, lw=1.2, zorder=1)
    ax.text(150, 1.03, "a second real sample = 1", color=SOFT, va="bottom", fontsize=17.5)
    xs = [int(d) for d in DEPTHS]
    for lab, name, colour in SIZES:
        if lab not in labels:
            continue
        ys = [labels[lab]["main"][d]["floors"] for d in DEPTHS]
        drawn[name] = {"label": lab, "floors": dict(zip(DEPTHS, ys)), "time_ratio": {d: labels[lab]["main"][d]["time_ratio"] for d in DEPTHS}}
        ax.plot(xs, ys, color=colour, lw=2.4, marker="o", ms=9, mfc=colour, mec=PAPER, mew=1.8, label=name, zorder=4, solid_capstyle="round")
    lab, name = REPAIRED
    if lab in labels:
        ys = [labels[lab]["main"][d]["floors"] for d in DEPTHS]
        drawn[name] = {"label": lab, "floors": dict(zip(DEPTHS, ys)), "time_ratio": {d: labels[lab]["main"][d]["time_ratio"] for d in DEPTHS}}
        ax.plot(xs, ys, color=ORANGE, lw=2.2, ls=(0, (4, 3)), marker="o", ms=9, mfc=PAPER, mec=ORANGE, mew=2.2, label=name, zorder=3)
    ax.set_xlim(-350, 8450)
    ax.set_ylim(0.85, 3.75)
    ax.set_xticks(xs); ax.set_xticklabels(["0", "2,000", "4,000", "8,000"])
    ax.set_xlabel("messages the model has already generated", color=SOFT, labelpad=8)
    ax.set_ylabel("distance from real, in floors", color=SOFT, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=17.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), ncol=2, frameon=False, fontsize=17.5, labelcolor=INK, handlelength=1.4,
              labelspacing=0.35, columnspacing=1.2)
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "depth_scorecard.png", facecolor=PAPER)
    (OUT / "depth_scorecard.json").write_text(json.dumps(drawn, indent=1))
    for k, v in drawn.items():
        print(k, {d: round(x, 2) for d, x in v["floors"].items()}, "time", {d: round(x, 2) for d, x in v["time_ratio"].items()})


if __name__ == "__main__":
    main()
