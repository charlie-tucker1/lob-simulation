"""figures.py: three static figures from results.json (the tables in the README hold the same numbers).

Colours are the first slots of a categorical palette checked for colour-blind separation
(blue, orange, aqua, yellow, magenta, in fixed order); every series is also labelled.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
VAL = "2019-12-30"
# the universal model that was chosen on the validation day; the other table size gives the
# same curves to within 0.001 bits per message and would only hide this one
_choice = HERE / "universal_choice.json"
UNI = json.loads(_choice.read_text())["chosen"] if _choice.exists() else "universal22"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
(HERE / "figures").mkdir(exist_ok=True)


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def learning_curve():
    """Left: the level per block. Right: what a primed start saves per block (cold minus primed)."""
    lc = R.get("learning_curve", {}).get(VAL)
    if not lc:
        return
    names = {"cm_cold": "cold", "cm_primed": "primed on the same symbol's 3 train days",
             "cm_" + UNI: "primed on all 24 symbols' train days"}
    series = {m: v for m, v in lc["panel"].items() if m in names}
    nblk = sum(1 for c in lc["panel_symbols_in_block"] if c >= 12)        # blocks that half the symbols reach
    x = [50 * (i + 1) for i in range(nblk)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for k, (m, v) in enumerate(series.items()):
        ax.plot(x, v[:nblk], color=SERIES[k], linewidth=2, label=names.get(m, m))
    ax.set_title("bits per message in each block of 50,000 messages", fontsize=10, loc="left")
    ax.set_xlabel("messages of the day coded so far (thousands)")
    ax.set_ylabel("bits per message (Track B, 24 symbols pooled)")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    ax = axes[1]
    cold = series["cm_cold"]
    for k, (m, v) in enumerate(series.items()):
        if m == "cm_cold":
            continue
        d = [c - p for c, p in zip(cold[:nblk], v[:nblk])]
        ax.plot(x, d, color=SERIES[k], linewidth=2, label=names.get(m, m))
        ax.annotate(f"{d[0]:.3f}", (x[0], d[0]), fontsize=8, color=INK, xytext=(5, 3), textcoords="offset points")
        ax.annotate(f"{d[-1]:.3f}", (x[-1], d[-1]), fontsize=8, color=INK, xytext=(-4, 5), textcoords="offset points", ha="right")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_title("what a primed start saves in each block: cold minus primed", fontsize=10, loc="left")
    ax.set_xlabel("messages of the day coded so far (thousands)")
    ax.set_ylabel("bits per message saved")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.suptitle(f"Learning within a day ({VAL}, validation day): the level per block, and what a primed start saves",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "learning_curve.png", dpi=150)
    plt.close(fig)


def ladder():
    lad = R.get("ladder", {}).get("panel")
    if not lad:
        return
    steps = sorted(lad)
    groups = ["type", "side", "price", "size", "ref"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 2]})
    ax = axes[0]
    vals = [lad[s]["all"]["time"] for s in steps]
    ax.bar(steps, vals, color=SERIES[0], width=0.6)
    for x, v in zip(steps, vals):
        ax.annotate(f"{v:.2f}", (x, v), ha="center", va="bottom", fontsize=8, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.set_ylim(0, max(vals) * 1.12)
    ax.set_title("time gap", fontsize=10, loc="left")
    ax.set_ylabel("bits per message")
    style(ax)
    ax = axes[1]
    bottom = [0.0] * len(steps)
    for k, g in enumerate(groups):
        vals = [lad[s]["all"][g] for s in steps]
        ax.bar(steps, vals, bottom=bottom, color=SERIES[k], width=0.6, label=g, edgecolor=SURFACE, linewidth=1.5)
        for x, b, v in zip(steps, bottom, vals):
            if v > 0.45:
                ax.annotate(f"{v:.2f}", (x, b + v / 2), ha="center", va="center", fontsize=7.5, color=INK)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for x, b in zip(steps, bottom):
        ax.annotate(f"{b:.2f}", (x, b), ha="center", va="bottom", fontsize=8, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.set_ylim(0, max(bottom) * 1.12)
    ax.set_title("everything else (type, side, price, size, which order)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper right")
    style(ax)
    fig.suptitle(f"Information ladder, 24 symbols, {VAL}, Track B, cold: what each kind of context buys", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, "I0 none, I1 same message, I2 history, I3 L2 book, I4 L3 queue and orders, I5 time of day and activity, I6 match model",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "figures" / "ladder.png", dpi=150)
    plt.close(fig)


def per_symbol():
    """What priming saves per symbol: cold minus primed, symbols ordered by size of the day."""
    ps = R.get("per_symbol", {}).get(VAL)
    if not ps:
        return
    color = {"primed": SERIES[1], UNI: SERIES[2]}
    labels = {"primed": "primed on the same symbol's 3 train days", UNI: "primed on all 24 symbols' train days"}
    accs = [a for a in color if all(f"{a}_B" in v for v in ps.values())]
    if not accs:
        return
    syms = sorted(ps, key=lambda s: ps[s]["n"])
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for a in accs:
        ax.scatter(range(len(syms)), [ps[s]["cold_B"] - ps[s][f"{a}_B"] for s in syms], color=color[a], s=46, label=labels[a],
                   edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(syms)))
    ax.set_xticklabels([f"{s}\n{ps[s]['n'] / 1e6:.2f}M" for s in syms], fontsize=7.5)
    ax.set_xlabel("symbol and messages on the day, smallest day first")
    ax.set_ylabel("bits per message saved against cold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"What priming saves per symbol, {VAL} (Track B, real bytes; cold costs 25 to 30 bits per message)",
                 fontsize=12, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "per_symbol.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    learning_curve()
    ladder()
    per_symbol()
    print("figures written:", sorted(p.name for p in (HERE / "figures").glob("*.png")))
