# Author: Claude Code, 2026-12-01
"""The long-rollout scorecard for the talk: distance from real (in floors) against how many messages a model has
already generated, one line per model. Reads experiments/14_long_scorecard/results.json (pull_long.py).

    ./.venv/bin/python experiments/14_long_scorecard/plot_long.py
        -> figures/long_scorecard_main.png   depths 0 to 8,000, the 14 stocks of the main set
           figures/long_scorecard_deep.png   depths 0 to 16,000, the 11 stocks and the starts of the deep set
           figures/long_clock_main.png, long_clock_deep.png   simulated / real market time of the same blocks
           figures/long_scorecard_noclock_{main,deep}.png     floors from the 20 statistics that do not read the clock
           figures/long_scorecard.json       the numbers drawn

Each figure has two panels with one vertical scale: the models as trained, and with the one-number clock
repair fitted on a train day (labels ..._tiltfit). "In floors": per stock the mean L1 of the 23 statistics of
the 400-row block at that depth, divided by the same for a second real sample at the same depth and starts,
averaged over the stocks; 1.0 = as close to the real block as real data is to itself. A point is one sampler
seed (seed 0); if more seeds are scored the point is their mean and a bar spans them.
Style of experiments/08_scale_up/plot_size.py (white, same fonts). The colour names the MODEL here (fixed per
model, so a chart with fewer models keeps the colours); the two panels separate as-trained from repaired.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
PAPER, INK, SOFT, MUTED, GRID = "#FFFFFF", "#111111", "#333333", "#777777", "#E5E7EB"
# run -> (legend name, colour, marker). Fixed order; the palette was checked for colour-blind separation as a set.
MODELS = [("ladder_M_5d_2p", "7.6M, window 128", "#257de0", "o"),
          ("ctx512_M_5d_2p", "7.6M, window 512", "#d9730d", "s"),
          ("ctx2048_M_5d_2p", "7.6M, window 2,048", "#00b894", "D"),
          ("ctx8192_M_5d_2p", "7.6M, window 8,192", "#f2a600", "^"),
          ("ladder_L_5d_2p", "31M, window 128", "#ee7fac", "v"),
          ("ctx2048_L_5d_2p", "31M, window 2,048", "#008a17", "P"),
          ("ladder_XXL_5d_2p", "216M, window 128", "#6a4ce2", "X"),
          ("ladder_H_5d_2p", "413M, window 128", "#ec4647", "*")]
PANELS = [("", "as trained"), ("_tiltfit", "clock repaired")]


def series(res, run, suffix, set_name, key):
    """[(depth, mean over seeds, [per seed])] of one model in one panel."""
    seeds = [res["labels"][f"{run}{suffix}_seed{k}"] for k in range(5) if f"{run}{suffix}_seed{k}" in res["labels"]]
    seeds = [e[set_name] for e in seeds if set_name in e]
    pts = []
    for d in res["sets"][set_name]["depths"]:
        vals = [e[str(d)][key] for e in seeds if str(d) in e and e[str(d)][key] is not None and not e[str(d)]["missing_stocks"]]
        if vals:
            pts.append((d, sum(vals) / len(vals), vals))
    return pts


def figure(res, set_name, key, name, ylabel, log=False):
    depths = res["sets"][set_name]["depths"]
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=200, sharey=True)
    fig.patch.set_facecolor(PAPER)
    drawn, top, low = {}, 1.0, 1.0
    for ax, (suffix, title) in zip(axes, PANELS):
        ax.set_facecolor(PAPER)
        ax.axhline(1.0, color=INK, lw=1.2, zorder=1)
        for run, label, colour, marker in MODELS:
            pts = series(res, run, suffix, set_name, key)
            if not pts:
                continue
            drawn[f"{run}{suffix}"] = [{"depth": d, key: v, "seeds": s} for d, v, s in pts]
            for d, v, s in pts:
                if len(s) > 1:
                    ax.plot([d, d], [min(s), max(s)], color=colour, lw=2, solid_capstyle="round", zorder=3)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=2.4, marker=marker, ms=10, mfc=colour, mec=PAPER, mew=2,
                    label=label, zorder=4, solid_capstyle="round")
            top, low = max(top, max(p[1] for p in pts)), min(low, min(p[1] for p in pts))
        ax.set_title(title, color=INK, fontsize=18, loc="left", pad=10)
        ax.set_xticks(depths)
        ax.set_xticklabels([f"{d:,}" for d in depths])
        ax.set_xlim(-0.04 * depths[-1], 1.04 * depths[-1])
        ax.set_xlabel("messages already generated", color=SOFT, labelpad=8)
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=SOFT, length=0, labelsize=16)
    axes[0].set_ylabel(ylabel, color=SOFT, labelpad=8)
    if log:
        axes[0].set_yscale("log")
        ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if low / 1.6 <= t <= top * 1.6]
        axes[0].set_yticks(ticks); axes[0].set_yticklabels([f"{t:g}" for t in ticks]); axes[0].minorticks_off()
        axes[0].set_ylim(min(low / 1.4, 0.7), max(top * 1.4, 1.4))
        axes[0].text(axes[0].get_xlim()[0], 1.06, "real clock = 1", color=SOFT, va="bottom", fontsize=16)
    else:
        axes[0].set_ylim(0.85, max(2.8, top * 1.08))
        axes[0].text(axes[0].get_xlim()[0], 1.03, "a second real sample = 1", color=SOFT, va="bottom", fontsize=16)
    handles, labels = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    for h, l in zip(h2, l2):
        if l not in labels:
            handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False, fontsize=16, labelcolor=INK, handlelength=1.4,
               columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.6, rect=(0, 0.06 + 0.055 * ((len(labels) + 3) // 4), 1, 1))
    fig.savefig(OUT / name, facecolor=PAPER)
    plt.close(fig)
    return drawn


def main():
    OUT.mkdir(exist_ok=True)
    res = json.loads((HERE / "results.json").read_text())
    out = {"made_from": "experiments/14_long_scorecard/results.json", "results_made": res["made"], "sets": res["sets"], "figures": {}}
    for set_name in res["sets"]:
        out["figures"][f"long_scorecard_{set_name}.png"] = figure(res, set_name, "floors", f"long_scorecard_{set_name}.png", "distance from real, in floors")
        out["figures"][f"long_clock_{set_name}.png"] = figure(res, set_name, "time_ratio", f"long_clock_{set_name}.png",
                                                               "simulated / real market time", log=True)
        out["figures"][f"long_scorecard_noclock_{set_name}.png"] = figure(res, set_name, "floors_without_clock_statistics",
                                                                          f"long_scorecard_noclock_{set_name}.png", "20 clock-free statistics, in floors")
    (OUT / "long_scorecard.json").write_text(json.dumps(out, indent=1))
    for name, drawn in out["figures"].items():
        for k, pts in drawn.items():
            print(name, k, [(p["depth"], round(list(p.values())[1], 3)) for p in pts])


if __name__ == "__main__":
    main()
