# Author: Claude Code, 2026-11-24; revised 2026-11-30; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The scatters of the three rulers against each other, drawn from runs/points.csv and runs/results.json.

Every number on the figure is read from those two files (which analyze.py writes from the result files under
results/); nothing is typed in. One dot per transformer variant: bits per message on the validation day against the
LOB-Bench mean L1 distance on the test day. The baselines have no bits per message, so they are horizontal lines,
and the band is the distance two real days have from each other.

Run after analyze.py:
    ~/venvs/lobfid/bin/python rulers/figure.py                    # registered score, light and dark
    ~/venvs/lobfid/bin/python rulers/figure.py --y l1_mean_fixed  # `returns` repaired (PREREG addendum)
    ~/venvs/lobfid/bin/python rulers/figure.py --y mean_abs_cost_bps               # bits against cost error (ruler 3)
    ~/venvs/lobfid/bin/python rulers/figure.py --x l1_mean --y mean_abs_cost_bps   # LOB-Bench against cost error: the proposal's plot

Colours: three categorical hues that pass an all-pairs colour-vision check on both surfaces (checked 2026-11-24),
and every run also has its own marker shape, so no run is told apart by colour alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent

THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
              "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "band": "#0b0b0b"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835",
             "blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70", "band": "#f0efec"},
}
# run -> (legend text, colour role, marker, filled)
RUNS = {
    "run1": ("base model, the course grid", "blue", "o", True),
    "seed2": ("base model, second seed", "blue", "o", False),
    "long": ("four times the training steps", "orange", "^", True),
    "small": ("small model (2 layers, 128 wide)", "aqua", "s", True),
    "noprefix": ("no book-snapshot prefix", "ink2", "X", True),
}
X_LABEL = {"bits_1b_val": "Bits per message on the validation day, as the variant samples (lower: predicts better)",
           "bits_1a": "Bits per message on the validation day, per checkpoint (lower: predicts better)",
           "l1_mean": "LOB-Bench mean L1, test day (lower: closer to real)",
           "l1_mean_fixed": "LOB-Bench mean L1, repaired (lower: closer to real)"}
Y_LABEL = {"l1_mean": "LOB-Bench mean L1, test day (lower: closer to real)",
           "l1_mean_fixed": "LOB-Bench mean L1, repaired (lower: closer to real)",
           "l1_mean_no_returns": "Mean L1 over 22 statistics (lower: closer to real)",
           "mean_abs_cost_bps": "Mean absolute cost error, bps of the arrival mid"}
COST = "mean_abs_cost_bps"
TITLE = {"bits": "Bits per message against LOB-Bench distance: one dot per simulator",
         "bits_cost": "Bits per message against execution-cost error: one dot per simulator",
         "l1_cost": "LOB-Bench distance against execution-cost error: one dot per simulator"}
WHAT = {"bits": "bits on the validation day, distance on the test day.", "bits_cost": "bits on the validation day, cost error on the test day.",
        "l1_cost": "both on the test day."}
# the registered score needs no note; the other two were added after the scores were seen (PREREG addendum) and say so
Y_NOTE = {"l1_mean": None, "mean_abs_cost_bps": None,
          "l1_mean_fixed": "Not the registered score: the returns statistic is repaired here, a change made after the scores were seen.",
          "l1_mean_no_returns": "Not the registered score: the returns statistic is left out here, a change made after the scores were seen."}
BASELINES = {"zi": "zero-intelligence\nbaseline", "zi-opp": "zero-intelligence,\nadds from the\nopposite best"}
BRACKETS = {"never-refills": "reference: the book\nnever refills", "fully-refills": "reference: the book\nrefills at once"}   # cost axis only
COST_NOTE = ["Lower: the simulated book prices the order more like the real one (cost error = simulated cost minus real cost).",
             "Dashed: the two brackets, reference books that generate nothing; on an error axis they are not bounds."]
CORR = {("bits_1b_val", "l1_mean"): ("correlations", "bits_1b_vs_lobbench"), ("bits_1a", "l1_mean"): ("correlations", "bits_1a_vs_lobbench"),
        ("bits_1b_val", "l1_mean_fixed"): ("returns_repaired", "bits_1b_vs_lobbench"), ("bits_1a", "l1_mean_fixed"): ("returns_repaired", "bits_1a_vs_lobbench"),
        ("bits_1b_val", "l1_mean_no_returns"): ("returns_left_out", "bits_1b_vs_lobbench"), ("bits_1a", "l1_mean_no_returns"): ("returns_left_out", "bits_1a_vs_lobbench"),
        ("bits_1b_val", COST): ("correlations", "bits_1b_vs_cost"), ("l1_mean", COST): ("correlations", "lobbench_vs_cost"),
        ("l1_mean_fixed", COST): ("returns_repaired", "lobbench_vs_cost")}


def _num(v):
    return None if v in ("", None) else float(v)


def load(runs_dir):
    with open(runs_dir / "points.csv", newline="") as f:
        pts = list(csv.DictReader(f))
    return pts, json.loads((runs_dir / "results.json").read_text())


def correlation(res, xk, yk):
    """The checkpoint-clustered correlation over all transformer variants for this pair of columns, as analyze.py wrote it."""
    if (xk, yk) not in CORR:
        return None
    where, label = CORR[(xk, yk)]
    block = res["correlations"] if where == "correlations" else res.get("sensitivity_returns", {}).get("correlations", {}).get(where, {})
    return (block.get(label) or {}).get("all_transformer_variants_checkpoint_clustered")


def draw(pts, res, xk, yk, theme, out_base):
    if xk.startswith("l1") and yk != COST:
        raise SystemExit(f"no figure is defined for {xk} against {yk}")
    t = THEMES[theme]
    plt.rcParams.update({"font.family": ["Adwaita Sans", "Liberation Sans", "DejaVu Sans"], "font.size": 10.5, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10, 5.625), dpi=200)
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    tf = [p for p in pts if p["is_baseline"] == "False" and _num(p[xk]) is not None and _num(p[yk]) is not None]
    xs, ys = [_num(p[xk]) for p in tf], [_num(p[yk]) for p in tf]
    if not tf:
        raise SystemExit(f"no transformer variant has both {xk} and {yk} yet")
    x_lo, x_hi = min(xs), max(xs)
    pad = 0.06 * (x_hi - x_lo or 1.0)
    ax.set_xlim(x_lo - pad, x_hi + pad)

    cost_y = yk == COST
    kind = ("bits_cost" if xk.startswith("bits") else "l1_cost") if cost_y else "bits"
    # the distance two real days have from each other: a band, labelled on the plot (across when LOB-Bench is the x axis)
    fr = None if cost_y else (res.get("real_against_real") or {}).get("l1_mean_fixed" if yk != "l1_mean" else "l1_mean")
    frx = (res.get("real_against_real") or {}).get(xk) if xk.startswith("l1") else None
    if frx and frx.get("n_pairs"):
        ax.axvspan(max(frx["min"], x_lo - pad), min(frx["max"], x_hi + pad), color=t["band"], alpha=0.06, lw=0, zorder=0)
    if fr and fr.get("n_pairs"):
        ax.axhspan(fr["min"], fr["max"], color=t["band"], alpha=0.06, lw=0, zorder=0)
        ax.text(x_hi + pad * 0.8, fr["min"] + 0.004, f"two real days against each other, {fr['n_pairs']} pairs: {fr['min']:.2f} to {fr['max']:.2f}",
                ha="right", va="bottom", fontsize=9, color=t["ink2"], zorder=5)
    # Reference lines, named in the right margin where no dot can sit under the text: the zero-intelligence baselines
    # have no bits per message, so on a bits axis each is a line; the brackets have no LOB-Bench distance and no bits,
    # so on the cost axis each is a dashed line. With LOB-Bench across, the baselines have both coordinates: points.
    margin = []
    lines = ({} if xk.startswith("l1") else dict(BASELINES)) | (BRACKETS if cost_y else {})
    for p in pts:
        if p["variant"] in lines and _num(p[yk]) is not None:
            y = _num(p[yk])
            ax.axhline(y, color=t["muted"], lw=1, zorder=1, linestyle="--" if p["variant"] in BRACKETS else "-")
            margin.append((y, f"{lines[p['variant']]}: {y:.2f}" if cost_y else f"{lines[p['variant']]}: {y:.3f}"))
            ys.append(y)
    if xk.startswith("l1"):
        for p in pts:
            if p["variant"] in BASELINES and _num(p[xk]) is not None and _num(p[yk]) is not None:
                x, y = _num(p[xk]), _num(p[yk])
                ax.scatter([x], [y], marker="D", s=56, facecolors=t["surface"], edgecolors=t["ink"], linewidths=1.6, zorder=4)
                ax.annotate(BASELINES[p["variant"]].replace("\n", " "), (x, y), xytext=(7, 5), textcoords="offset points", fontsize=8.5, color=t["ink2"], zorder=5,
                            bbox={"boxstyle": "round,pad=0.15", "fc": t["surface"], "ec": "none", "alpha": 0.85})
                ys.append(y); x_lo, x_hi = min(x_lo, x), max(x_hi, x)
        pad = 0.06 * (x_hi - x_lo or 1.0)
        ax.set_xlim(x_lo - pad, x_hi + pad)

    handles = []
    for run, (text, role, marker, filled) in RUNS.items():
        sel = [p for p in tf if p["run"] == run]
        if not sel:
            continue
        c = t[role]
        kw = dict(s=70 if marker != "X" else 62, marker=marker, zorder=3)
        if filled:
            ax.scatter([_num(p[xk]) for p in sel], [_num(p[yk]) for p in sel], facecolors=c, edgecolors=t["surface"], linewidths=1.2, **kw)
        else:
            ax.scatter([_num(p[xk]) for p in sel], [_num(p[yk]) for p in sel], facecolors=t["surface"], edgecolors=c, linewidths=2.0, **kw)
        handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=8, markerfacecolor=c if filled else t["surface"],
                              markeredgecolor=t["surface"] if filled else c, markeredgewidth=1.2 if filled else 2.0, label=f"{text} ({len(sel)})"))

    y_lo, y_hi = min(ys + ([fr["min"]] if fr and fr.get("n_pairs") else [])), max(ys)
    if cost_y:
        ax.set_ylim(max(0.0, y_lo - 0.06 * (y_hi - y_lo or 1.0)), y_hi + 0.10 * (y_hi - y_lo or 1.0))
    else:
        ax.set_ylim(max(0.0, y_lo - 0.02), y_hi + 0.035)
    ax.grid(True, color=t["grid"], lw=1, zorder=0); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=9.5)
    ax.set_xlabel(X_LABEL[xk], color=t["ink2"], labelpad=8)
    ax.set_ylabel(Y_LABEL[yk], color=t["ink2"], labelpad=8)

    c = correlation(res, xk, yk)
    runs = sorted({p["run"] for p in tf})
    sub = [f"{len(tf)} transformer variants from {len(runs)} training run{'s' if len(runs) != 1 else ''}; {WHAT[kind]}"]
    if c and c.get("rho") is not None and c.get("ci95"):
        sub.append(f"Spearman rank correlation {c['rho']:+.2f}; 95 % interval {c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f}, resampling the {c['n_clusters']} checkpoints whole.")
    if Y_NOTE[yk]:
        sub.append(Y_NOTE[yk])
    if xk == "l1_mean_fixed":
        sub.append(Y_NOTE["l1_mean_fixed"])
    if cost_y:
        sub += COST_NOTE
    if frx and frx.get("n_pairs"):
        sub.append(f"Shaded: the distance two real days have from each other, {frx['n_pairs']} pairs, {frx['min']:.2f} to {frx['max']:.2f}.")
    fig.text(0.075, 0.958, TITLE[kind], fontsize=14, color=t["ink"], ha="left", va="center")
    for i, line in enumerate(sub):
        fig.text(0.075, 0.915 - 0.036 * i, line, fontsize=10, color=t["ink2"], ha="left", va="center")
    n_rows = (len(handles) + 2) // 3
    top = 0.915 - 0.036 * (len(sub) - 1) - 0.03
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, top), ncol=3, frameon=False, fontsize=9.5, labelcolor=t["ink2"],
               handletextpad=0.3, columnspacing=1.6, borderaxespad=0.0)
    fig.subplots_adjust(left=0.075, right=0.82 if cost_y else 0.845, top=top - 0.04 * n_rows - 0.005, bottom=0.115)

    # margin labels: centred on their line, pushed apart if two lines are closer than the text is tall (a drawn line of
    # 9-point text at line spacing 1.25 is about 1.2 times its nominal height), the stack moved down if it would leave
    # the axes at the top, and a short leader drawn from the line to any label that had to move
    lo, hi = ax.get_ylim()
    per_line = (hi - lo) * (9 * 1.25 * 1.2 / 72) / (fig.get_figheight() * ax.get_position().height)
    placed, floor_y = [], lo
    for y, text in sorted(margin):
        h = per_line * (text.count("\n") + 1)
        centre = max(y, floor_y + h / 2)
        placed.append([y, centre, h, text])
        floor_y = centre + h / 2 + per_line * 0.4
    if placed and placed[-1][1] + placed[-1][2] / 2 > hi:
        shift = placed[-1][1] + placed[-1][2] / 2 - hi
        for q in placed:
            q[1] -= shift
    for y, centre, h, text in placed:
        ax.text(1.012, centre, text, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9, color=t["ink2"], linespacing=1.25)
        if abs(centre - y) > per_line * 0.25:
            ax.plot([1.0, 1.009], [y, centre], transform=ax.get_yaxis_transform(), color=t["muted"], lw=0.8, clip_on=False)
    for ext in ("png", "svg"):
        fig.savefig(f"{out_base}.{ext}", facecolor=t["surface"])
    plt.close(fig)
    return len(tf)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--x", default="bits_1b_val", choices=sorted(X_LABEL))
    ap.add_argument("--y", default="l1_mean", choices=sorted(Y_LABEL))
    a = ap.parse_args(argv)
    runs_dir = pathlib.Path(a.runs)
    pts, res = load(runs_dir)
    for theme in THEMES:
        base = runs_dir / f"fig_{a.x}_vs_{a.y}_{theme}"
        n = draw(pts, res, a.x, a.y, theme, base)
        print(f"{base}.png and .svg: {n} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
