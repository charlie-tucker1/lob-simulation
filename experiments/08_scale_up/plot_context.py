# Author: Claude Code, 2026-12-01
"""Simulation quality against the attention window for the talk: the 17-stock scorecard distance (in floors) of the
whole-market models trained with 128, 512 and 2,048 messages in view, read from the score files under data/sim12/.

    ./.venv/bin/python experiments/08_scale_up/plot_context.py     -> figures/context_scorecard.png and .json

Same unit, colours and vertical scale as plot_size.py (as trained in blue, with the train-day clock repair in orange),
so the two charts can be read against each other. One line per model size; a size with one window only is a point.
A rollout starts with half a window of real messages in view (64, 256, 1,024), so a longer window also starts from
more real history: `SAME_START` holds the control labels that start every window from 64 real messages, drawn
hollow and dashed.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_size import BLUE, GRID, INK, ORANGE, OUT, PAPER, SOFT, floors

SIZES = [("7.6M parameters", "o", "-", [(128, "ladder_M_5d_2p"), (512, "ctx512_M_5d_2p"), (2048, "ctx2048_M_5d_2p"), (8192, "ctx8192_M_5d_2p")]),
         ("31M parameters", "s", "-", [(128, "ladder_L_5d_2p"), (512, "ctx512_L_5d_2p"), (2048, "ctx2048_L_5d_2p")])]
# the same 7.6M models started from 64 real messages, whatever their window (the 128 model always starts from 64)
SAME_START = [(128, "ladder_M_5d_2p"), (512, "ctx512_M_5d_2p_c64"), (2048, "ctx2048_M_5d_2p_c64")]


def point(stem):
    f = floors(stem)[:2]
    return None if not f else {"run": stem, "floors": sum(x for _, x in f) / len(f), "seeds": [x for _, x in f]}


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=200)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    drawn = {}
    ax.axhline(1.0, color=INK, lw=1.2, zorder=1)
    ax.text(100, 1.03, "a second real sample = 1", color=SOFT, va="bottom", fontsize=17.5)
    for name, marker, dash, runs in SIZES:
        for suffix, colour, what in (("", BLUE, "as trained"), ("_tiltfit", ORANGE, "clock repaired")):
            pts = [(w, point(run + suffix)) for w, run in runs]
            pts = [(w, p) for w, p in pts if p]
            if not pts:
                continue
            drawn[f"{name}, {what}"] = [dict(p, window=w) for w, p in pts]
            sh = 1.0 if name == SIZES[0][0] else 1.09      # the second size sits a little to the right, so points do not hide each other
            for w, p in pts:
                ax.plot([w * sh, w * sh], [min(p["seeds"]), max(p["seeds"])], color=colour, lw=2, solid_capstyle="round", zorder=3)
            ax.plot([w * sh for w, _ in pts], [p["floors"] for _, p in pts], color=colour, lw=2.4, ls=dash, marker=marker, ms=11, mfc=colour,
                    mec=PAPER, mew=2, zorder=4, solid_capstyle="round", label=what if name == SIZES[0][0] else None)
        first = point(runs[0][1])                           # name the size once, left of its as-trained start
        if first:
            ax.text(runs[0][0] * 0.9, first["floors"], name.replace(" parameters", ""), color=SOFT, ha="right", va="center", fontsize=17.5)
    for suffix, colour, what in (("", BLUE, "as trained"), ("_tiltfit", ORANGE, "clock repaired")):
        pts = [(w, point(stem + suffix)) for w, stem in SAME_START]
        pts = [(w, p) for w, p in pts if p]
        if len(pts) < 2:
            continue
        drawn[f"7.6M parameters, started from 64 real messages, {what}"] = [dict(p, window=w) for w, p in pts]
        if suffix:                                          # the repaired control is in the JSON only: its point sits under the as-trained line
            continue
        ax.plot([w for w, _ in pts], [p["floors"] for _, p in pts], color=colour, lw=2, ls=(0, (4, 3)), marker="o", ms=10, mfc=PAPER, mec=colour,
                mew=2.2, zorder=3, label="same start: 64 real messages")
    ax.set_xscale("log")
    ax.set_xlim(60, 13500)
    ax.set_ylim(0.85, 2.8)
    ax.set_xticks([128, 512, 2048, 8192]); ax.set_xticklabels(["128", "512", "2,048", "8,192"])
    ax.minorticks_off()
    ax.set_xlabel("messages the model can see (its window)", color=SOFT, labelpad=8)
    ax.set_ylabel("distance from real, in floors", color=SOFT, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=17.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), frameon=False, fontsize=17.5, labelcolor=INK, handlelength=1.4, labelspacing=0.35)
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "context_scorecard.png", facecolor=PAPER)
    (OUT / "context_scorecard.json").write_text(json.dumps(drawn, indent=1))
    for k, v in drawn.items():
        print(k, [(p["run"], p["window"], round(p["floors"], 3)) for p in v])


if __name__ == "__main__":
    main()
