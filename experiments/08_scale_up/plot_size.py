# Author: Claude Code, 2026-12-01
"""Simulation quality against model size for the talk: the 17-stock scorecard distance (in floors) of every
scored model, read from the scorecard's score files under data/sim12/.

    ./.venv/bin/python experiments/08_scale_up/plot_size.py     -> figures/size_scorecard.png and .json (the numbers drawn)

"In floors": a stock's mean L1 over the 23 statistics divided by the mean L1 of a second real sample of the same
stock (label real_next400), averaged over the 17 stocks; 1.0 would be a simulator as close to the real
continuation as real data is to itself. A point is the mean of the sampler seeds scored so far; the bar through it
spans the seeds. Two series of the whole-market models (as trained; with the one-number clock repair fitted on a
train day) take two validated hues; the 24-stock models are reference points in gray.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent / "data" / "sim12"
OUT = HERE / "figures"
SYMS = ["INTC", "CSCO", "MSFT", "AAPL", "AMZN", "BKNG", "SPY", "QQQ", "SIRI", "NIO", "TLT", "C", "ROKU", "ADBE", "COG", "PTON", "VIAC"]
PAPER, INK, SOFT, MUTED, GRID = "#FFFFFF", "#111111", "#333333", "#777777", "#E5E7EB"
BLUE, ORANGE, GRAY = "#257de0", "#d9730d", "#777777"
WHOLE = [("ladder_M_5d_2p", 7.57e6), ("ladder_L_5d_2p", 31.2e6), ("ladder_XL_5d_2p", 94.8e6), ("ladder_XXL_5d_2p", 215.8e6), ("ladder_H_5d_2p", 412.9e6)]
PANEL = [("S_v2", 2.06e6), ("M_v2c_4x", 7.57e6)]
SECOND_SEED = [("ladder_XL_5d_2p_s1", 94.8e6)]          # a second TRAINING seed of a size: hollow markers, not on the line


def l1(sym, label):
    p = (ROOT / "scores" / label / "scores.json") if sym == "INTC" else (ROOT / "sym" / sym / "scores" / label / "scores.json")
    try:
        return json.loads(p.read_text())["aggregate"]["l1_mean"]
    except Exception:
        return None


def floors(stem):
    """[(seed, mean over the 17 stocks of L1 / floor)] for every seed of `stem` with all 17 stocks scored."""
    out = []
    for k in range(5):
        v = [(l1(s, f"{stem}_seed{k}"), l1(s, "real_next400")) for s in SYMS]
        if all(a is not None and b for a, b in v):
            out.append((k, sum(a / b for a, b in v) / len(v)))
    return out


def series(runs, suffix=""):
    pts = []
    for run, n in runs:
        f = floors(run + suffix)[:2]
        if f:
            vals = [x for _, x in f]
            pts.append({"run": run + suffix, "parameters": n, "floors": sum(vals) / len(vals), "seeds": vals})
    return pts


def draw(ax, pts, colour, label, line=True, marker="o", shift=1.0):
    """`shift` moves a series sideways a little so that points of two series at one size do not hide each other."""
    if not pts:
        return
    xs = [p["parameters"] * shift for p in pts]; ys = [p["floors"] for p in pts]
    for p in pts:                                           # the span of the seeds
        ax.plot([p["parameters"] * shift] * 2, [min(p["seeds"]), max(p["seeds"])], color=colour, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(xs, ys, color=colour, lw=2.4 if line else 0, marker=marker, ms=11, mfc=colour, mec=PAPER, mew=2, label=label, zorder=4,
            solid_capstyle="round")


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=200)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    drawn = {"24 stocks": series(PANEL), "whole market, as trained": series(WHOLE), "whole market, clock repaired": series(WHOLE, "_tiltfit"),
             "24 stocks, clock repaired": series(PANEL[1:], "_tiltfit"),
             "second training seed, as trained": series(SECOND_SEED), "second training seed, clock repaired": series(SECOND_SEED, "_tiltfit")}
    ax.axhline(1.0, color=INK, lw=1.2, zorder=1)
    ax.text(1.75e6, 1.03, "a second real sample = 1", color=SOFT, va="bottom", fontsize=17.5)
    draw(ax, drawn["24 stocks"], GRAY, "24 stocks", line=False, marker="s", shift=0.86)
    draw(ax, drawn["whole market, as trained"], BLUE, "whole market, as trained")
    draw(ax, drawn["whole market, clock repaired"], ORANGE, "whole market, clock repaired")
    draw(ax, drawn["24 stocks, clock repaired"], GRAY, "24 stocks, clock repaired", line=False, marker="D", shift=0.86)
    for key, colour in (("second training seed, as trained", BLUE), ("second training seed, clock repaired", ORANGE)):
        for p in drawn[key]:                                # hollow: the same size trained again from another seed
            ax.plot([p["parameters"] * 1.1], [p["floors"]], marker="o", ms=11, mfc=PAPER, mec=colour, mew=2.4, lw=0, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(1.5e6, 6e8)
    ax.set_ylim(0.85, 2.8)
    ax.set_xticks([2e6, 7.6e6, 31e6, 95e6, 216e6, 413e6]); ax.set_xticklabels(["2M", "7.6M", "31M", "95M", "216M", "413M"])
    ax.minorticks_off()
    ax.set_xlabel("model parameters", color=SOFT, labelpad=8)
    ax.set_ylabel("distance from real, in floors", color=SOFT, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=17.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), frameon=False, fontsize=17.5, labelcolor=INK, handlelength=1.4, labelspacing=0.35)
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "size_scorecard.png", facecolor=PAPER)
    (OUT / "size_scorecard.json").write_text(json.dumps(drawn, indent=1))
    for k, v in drawn.items():
        print(k, [(p["run"], round(p["floors"], 3), [round(x, 3) for x in p["seeds"]]) for p in v])


if __name__ == "__main__":
    main()
