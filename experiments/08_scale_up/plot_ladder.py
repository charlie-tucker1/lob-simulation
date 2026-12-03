# Author: Claude Code, 2026-12-01
"""The size ladder's learning curves for the talk: validation bits per message against messages seen,
one line per model size, read from the runs' progress.json / result.json under runs/hf/runs/.

    ./.venv/bin/python experiments/08_scale_up/plot_ladder.py            -> figures/ladder_curves.png (+ .json of what was drawn)

Model size is an ordered quantity, so the lines take one hue from light to dark (an ordinal ramp, checked for
contrast on the slides' white background). A second seed is drawn thinner
in its size's colour. Runs that are still training are drawn as far as they have got.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs" / "hf" / "runs"
OUT = HERE / "figures"
PAPER, INK, SOFT, MUTED, GRID = "#FFFFFF", "#111111", "#333333", "#777777", "#E5E7EB"
LADDER = [  # (run, label, colour, second seed)
    ("ladder_M_5d_2p", "M · 7.6M", "#84b9f3", None),
    ("ladder_L_5d_2p", "L · 31M", "#519ced", None),
    ("ladder_XL_5d_2p", "XL · 95M, two seeds", "#257de0", "ladder_XL_5d_2p_s1"),
    ("ladder_XXL_5d_2p", "XXL · 216M", "#1757ac", None),
    ("ladder_H_5d_2p", "H · 413M", "#0e3d7e", None),
]
MESSAGES_PER_STEP = 128 * 128
ONE_PASS = 1_622_521_185


def curve(run):
    for name in ("result.json", "progress.json"):
        f = RUNS / run / name
        if f.exists():
            c = json.loads(f.read_text()).get("curve") or []
            if c:
                return [(p["step"] * MESSAGES_PER_STEP / 1e9, p["val_bpm"]) for p in c], name == "result.json"
    return [], False


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=200)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    drawn = {}
    for run, label, colour, second in LADDER:
        pts, done = curve(run)
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=colour, lw=2.4, solid_capstyle="round", solid_joinstyle="round", label=label, zorder=3)
        if not done:                                   # an open end: the run is still training
            ax.plot(xs[-1], ys[-1], "o", ms=7, mfc=PAPER, mec=colour, mew=2, zorder=4)
        drawn[run] = {"points": len(pts), "finished": done, "last": [round(xs[-1], 3), ys[-1]]}
        if second:
            p2, d2 = curve(second)
            if p2:
                x2, y2 = zip(*p2)
                ax.plot(x2, y2, color=colour, lw=1.3, alpha=0.75, zorder=2)
                drawn[second] = {"points": len(p2), "finished": d2, "last": [round(x2[-1], 3), y2[-1]]}
    ax.axvline(ONE_PASS / 1e9, ymax=0.64, color=MUTED, lw=1, zorder=1)        # stops below the legend
    lo, hi = ax.get_ylim()
    ax.text(ONE_PASS / 1e9 + 0.03, 16.12, "one pass over the data", color=MUTED, va="center", fontsize=17.5)   # in the gap between the M and L curves
    ax.set_xlim(0, 2 * ONE_PASS / 1e9 * 1.01)
    ax.set_xlabel("training messages seen, billions", color=SOFT, labelpad=8)
    ax.set_ylabel("validation bits per message", color=SOFT, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=17.5)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), frameon=False, fontsize=17.5, handlelength=1.2, labelcolor=INK,
                    ncol=2, columnspacing=1.4, handletextpad=0.5, labelspacing=0.35)
    for line in leg.get_lines():
        line.set_linewidth(3)
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "ladder_curves.png", facecolor=PAPER)
    (OUT / "ladder_curves.json").write_text(json.dumps({"drawn": drawn, "y": "val_bpm of each check: validation day, panel spans, "
                                                        "the model's part of the bits (the bits sent raw are not in it)"}, indent=1))
    print("wrote", OUT / "ladder_curves.png", drawn)


if __name__ == "__main__":
    main()
