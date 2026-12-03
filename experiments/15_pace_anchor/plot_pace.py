# Author: Claude Code, 2026-12-01
"""Plain figures from results/results.json (main set of the long-rollout scorecard; 14 stocks, 859 starts, 2019-12-30):

    figures/pace_clock_as_trained.png     simulated / real market time of a 400-message block, by messages already generated
    figures/pace_floors_as_trained.png    distance from real in floors, the same runs
    figures/pace_clock_repaired.png       the same clock with one number fitted on a train day, or with feedback
    figures/pace_floors_repaired.png      and their floors

    ../../.venv/bin/python plot_pace.py

One line per (run, sampler setting) that has scores. White background; what keeps the lines apart is a fixed
colour and a fixed marker per line (never by rank), a legend, and the line's short name at its end. The numbers
are those of results/tables.md.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
REF = "ctx2048_M_5d_2p"
TRAINED, TILT, OFFSET, GOV = ("as trained", "+ constant tilt fitted on a train day", "+ anchor offset fitted on a train day",
                              "+ anchor governor (feedback through the anchor)")
# (run, sampler setting, short name, legend text, colour, marker): colour and marker belong to the line
AS_TRAINED = [(REF, TRAINED, "ref", "reference: no anchor, no noise", "#666666", "o"),
              ("pace_B", TRAINED, "B", "B: anchor only", "#257de0", "s"),
              ("pace_A", TRAINED, "A", "A: anchor + pace noise (warp)", "#f47230", "^"),
              ("pace_A2", TRAINED, "A2", "A2: anchor + pace noise (every gap shifted)", "#00b894", "D"),
              ("pace_C", TRAINED, "C", "C: pace noise (warp), no anchor", "#f2a600", "v"),
              ("pace_H", TRAINED, "H", "H: anchor, slow gaps' lengths hidden", "#ee7fac", "P"),
              ("pace_H0", TRAINED, "H0", "H0: slow gaps' lengths hidden, no anchor", "#008a17", "X"),
              ("pace_H1", TRAINED, "H1", "H1: anchor, every gap's length hidden", "#6a4ce2", "*"),
              ("pace_G", TRAINED, "G", "G: forward pace as a goal", "#ec4647", "h")]
REPAIRED = [(REF, TILT, "ref+tilt", "reference + constant tilt", "#666666", "o"),
            ("pace_H0", TILT, "H0+tilt", "H0 (no anchor) + constant tilt", "#008a17", "X"),
            ("pace_C", TILT, "C+tilt", "C (no anchor) + constant tilt", "#f2a600", "v"),
            ("pace_B", TILT, "B+tilt", "B (anchor only) + constant tilt", "#257de0", "s"),
            ("pace_B", OFFSET, "B+offset", "B + constant anchor offset", "#f47230", "^"),
            ("pace_B", GOV, "B+governor", "B + anchor governor", "#00b894", "D"),
            ("pace_A2", GOV, "A2+governor", "A2 + anchor governor", "#ee7fac", "P"),
            ("pace_H1", TILT, "H1+tilt", "H1 (every gap's length hidden) + constant tilt", "#6a4ce2", "*")]
DEPTHS = ["0", "2000", "4000", "8000"]


def rows_of(res, run, setting):
    long = res["runs"].get(run, {}).get("long", {})
    for key in (setting, setting + " (as scored here)", setting + " (existing scores of experiments/14_long_scorecard)"):
        if key in long and "main" in long[key]:
            return long[key]["main"]
    return None


def figure(res, lines, key, ylabel, title, out, log=False, level=None):
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150)
    ends = []
    for run, setting, short, text, colour, marker in lines:
        rows = rows_of(res, run, setting)
        if not rows:
            continue
        xs = [int(d) for d in DEPTHS if rows.get(d, {}).get(key)]
        ys = [rows[str(d)][key] for d in xs]
        if not xs:
            continue
        ax.plot(xs, ys, color=colour, marker=marker, markersize=13 if marker == "*" else 8, linewidth=2, markeredgecolor="white", markeredgewidth=1.5,
                label=text, solid_capstyle="round", zorder=2 if run == REF else 3)
        ends.append((ys[-1], xs[-1], short))
    if level is not None:
        ax.axhline(level, color=MUTED, linewidth=1, zorder=1)
    if log:
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10) if lo * 0.9 <= t <= hi * 1.1]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
    ax.set_xticks([int(d) for d in DEPTHS])
    ax.set_xticklabels([f"{int(d):,}" for d in DEPTHS])
    ax.set_xlim(-300, 9600)
    ax.set_xlabel("messages already generated", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    fig.tight_layout()
    # the line's short name at its end (after the layout is fixed), nudged apart where lines end together
    ends.sort()
    last = None
    for y, x, short in ends:
        t = ax.transData.transform((x, y))[1]
        want = t if last is None or t - last >= 15 else last + 15
        last = want
        ax.annotate(short, xy=(x, y), xytext=(8, (want - t) * 72 / fig.dpi), textcoords="offset points", color=INK, fontsize=8, va="center")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    res = json.loads((HERE / "results" / "results.json").read_text())
    sub = "(14 stocks, 859 starts, 2019-12-30)"
    clock = "simulated / real time of the block (1 = the real clock)"
    floors = "distance from real, in floors (1 = a second real sample)"
    fig = HERE / "figures"
    figure(res, AS_TRAINED, "time_ratio", clock, f"Clock of a 400-message block, as trained {sub}", fig / "pace_clock_as_trained.png", log=True, level=1.0)
    figure(res, AS_TRAINED, "floors", floors, f"Long-rollout scorecard, as trained {sub}", fig / "pace_floors_as_trained.png")
    figure(res, REPAIRED, "time_ratio", clock, f"Clock with one train-day number, or with feedback {sub}", fig / "pace_clock_repaired.png", log=True, level=1.0)
    figure(res, REPAIRED, "floors", floors, f"Long-rollout scorecard with those repairs {sub}", fig / "pace_floors_repaired.png")
