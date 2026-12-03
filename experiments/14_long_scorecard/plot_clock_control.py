# Author: Claude Code, 2026-12-01
"""The clock controllers on the long scorecard, one figure per model and set: the distance from real (in floors)
and the clock against the messages already generated, one line per clock setting.

    ./.venv/bin/python experiments/14_long_scorecard/plot_clock_control.py
        -> figures/clock_control_<run>_{main,deep}.png and figures/clock_control.json (the numbers drawn)

Left panel: floors (1.0 = a second real sample). Right panel: simulated / real market time of the block, log scale
(1 = the real clock). Lines: as trained, constant tilt, governor (mean octave), pace controller (elapsed time);
labels <run>_seed0, <run>_tiltfit_seed0, <run>_gov_seed0, <run>_pace_seed0 of results.json. Style and the first two
colours as experiments/08_scale_up/plot_size.py (as trained blue, constant repair orange).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "figures"
PAPER, INK, SOFT, GRID = "#FFFFFF", "#111111", "#333333", "#E5E7EB"
METHODS = [("", "as trained", "#257de0", "o"), ("_tiltfit", "constant tilt", "#d9730d", "s"),
           ("_gov", "governor (mean octave)", "#00b894", "D"), ("_pace", "pace controller (elapsed time)", "#6a4ce2", "X")]



def figure(res, run, title, set_name):
    depths = res["sets"][set_name]["depths"]
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=200)
    fig.patch.set_facecolor(PAPER)
    drawn, lo, hi, top = {}, 1.0, 1.0, 1.0
    for suf, name, colour, marker in METHODS:
        e = res["labels"].get(f"{run}{suf}_seed0", {}).get(set_name)
        if not e:
            continue
        pts = [(d, e[str(d)]["floors"], e[str(d)]["time_ratio"]) for d in depths if str(d) in e and not e[str(d)]["missing_stocks"]]
        drawn[name] = [{"depth": d, "floors": f, "time_ratio": t} for d, f, t in pts]
        for ax, k in ((axes[0], 1), (axes[1], 2)):
            ax.plot([p[0] for p in pts], [p[k] for p in pts], color=colour, lw=2.4, marker=marker, ms=10, mfc=colour, mec=PAPER, mew=2, label=name,
                    zorder=4, solid_capstyle="round")
        top = max(top, max(p[1] for p in pts))
        lo, hi = min(lo, min(p[2] for p in pts)), max(hi, max(p[2] for p in pts))
    for ax, ylabel in ((axes[0], "distance from real, in floors"), (axes[1], "simulated / real market time")):
        ax.set_facecolor(PAPER)
        ax.axhline(1.0, color=INK, lw=1.2, zorder=1)
        ax.set_xticks(depths); ax.set_xticklabels([f"{d:,}" for d in depths])
        ax.set_xlim(-0.04 * depths[-1], 1.04 * depths[-1])
        ax.set_xlabel("messages already generated", color=SOFT, labelpad=8)
        ax.set_ylabel(ylabel, color=SOFT, labelpad=8)
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=SOFT, length=0, labelsize=16)
    axes[0].set_ylim(0.85, max(2.8, top * 1.08))
    axes[0].text(axes[0].get_xlim()[0], 1.03, "a second real sample = 1", color=SOFT, va="bottom", fontsize=16)
    axes[0].set_title(title, color=INK, fontsize=18, loc="left", pad=10)
    axes[1].set_yscale("log")
    ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if lo / 1.6 <= t <= hi * 1.6]
    axes[1].set_yticks(ticks); axes[1].set_yticklabels([f"{t:g}" for t in ticks]); axes[1].minorticks_off()
    axes[1].set_ylim(min(lo / 1.4, 0.7), max(hi * 1.4, 1.4))
    axes[1].text(axes[1].get_xlim()[1], 0.94, "real clock = 1", color=SOFT, va="top", ha="right", fontsize=16)   # under the line: the controllers sit just above it
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=16, labelcolor=INK, handlelength=1.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.6, rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / f"clock_control_{run}_{set_name}.png", facecolor=PAPER)
    plt.close(fig)
    return drawn


def main():
    OUT.mkdir(exist_ok=True)
    res = json.loads((HERE / "results.json").read_text())
    out = {"made_from": "experiments/14_long_scorecard/results.json", "results_made": res["made"], "figures": {}}
    import clock_tables                                    # every run with a pace-controller label, named by size and window
    for run, name in clock_tables.runs_of(res["labels"]):
        title = name.replace("M, window", "M parameters, window")
        for set_name in res["sets"]:
            if not any(set_name in res["labels"].get(f"{run}{suf}_seed0", {}) for suf, *_ in METHODS):
                continue
            d = figure(res, run, title, set_name)
            out["figures"][f"clock_control_{run}_{set_name}.png"] = d
            print(run, set_name, {k: [(p["depth"], round(p["floors"], 2), round(p["time_ratio"], 2)) for p in v] for k, v in d.items()})
    (OUT / "clock_control.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
