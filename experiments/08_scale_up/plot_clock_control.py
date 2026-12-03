# Author: Claude Code, 2026-12-01
"""The simulated clock over a long rollout, for the talk: simulated time over real time of each scored block against
the number of messages already generated, for one model under three clock settings (as trained, the constant
one-number repair, the pace controller), read from experiments/14_long_scorecard/results.json (set "main").

    ./.venv/bin/python experiments/08_scale_up/plot_clock_control.py [RUN]   -> figures/clock_control.png and .json

Default RUN: ladder_M_5d_2p (the 7.6M model). The vertical scale is logarithmic: 1 is real pace, 0.25 is four times
fast, 4 is four times slow. The JSON also holds the floors of the same labels, which the slide quotes.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "14_long_scorecard" / "results.json"
OUT = HERE / "figures"
PAPER, INK, SOFT, MUTED, GRID = "#FFFFFF", "#111111", "#333333", "#777777", "#E5E7EB"
BLUE, ORANGE, DARK = "#257de0", "#d9730d", "#0e3d7e"
DEPTHS = ["0", "2000", "4000", "8000"]


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "ladder_M_5d_2p"
    labels = json.loads(RES.read_text())["labels"]
    series = [(f"{run}_seed0", "as trained", BLUE, "-", "o"), (f"{run}_tiltfit_seed0", "constant repair", ORANGE, (0, (4, 3)), "o"),
              (f"{run}_pace_seed0", "pace controller", DARK, "-", "s")]
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=200)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    ax.axhline(1.0, color=INK, lw=1.2, zorder=1)
    ax.text(5900, 0.93, "real pace = 1", color=SOFT, va="top", ha="center", fontsize=17.5)      # under the line, clear of the controller's points
    xs = [int(d) for d in DEPTHS]
    drawn = {"run": run}
    for lab, name, colour, dash, marker in series:
        if lab not in labels:
            continue
        m = labels[lab]["main"]
        ys = [m[d]["time_ratio"] for d in DEPTHS]
        drawn[name] = {"label": lab, "time_ratio": dict(zip(DEPTHS, ys)), "floors": {d: m[d]["floors"] for d in DEPTHS}}
        ax.plot(xs, ys, color=colour, lw=2.4, ls=dash, marker=marker, ms=10, mfc=colour, mec=PAPER, mew=1.8, zorder=4, solid_capstyle="round")
        ax.text(xs[-1] + 180, ys[-1], name, color=INK, va="center", ha="left", fontsize=17.5)
    ax.set_yscale("log")
    ax.set_ylim(0.12, 8.5)
    ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4, 8]); ax.set_yticklabels(["⅛", "¼", "½", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlim(-350, 11900)
    ax.set_xticks(xs); ax.set_xticklabels(["0", "2,000", "4,000", "8,000"])
    ax.set_xlabel("messages the model has already generated", color=SOFT, labelpad=8, x=0.36)
    ax.set_ylabel("simulated time over real time", color=SOFT, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=17.5)
    ax.text(-250, 6.3, "slow", color=MUTED, fontsize=16, va="center"); ax.text(-250, 0.155, "fast", color=MUTED, fontsize=16, va="center")
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "clock_control.png", facecolor=PAPER)
    (OUT / "clock_control.json").write_text(json.dumps(drawn, indent=1))
    for k, v in drawn.items():
        if isinstance(v, dict):
            print(k, {d: round(x, 2) for d, x in v["time_ratio"].items()}, "floors", {d: round(x, 2) for d, x in v["floors"].items()})


if __name__ == "__main__":
    main()
