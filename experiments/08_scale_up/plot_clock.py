# Author: Claude Code, 2026-12-01
"""How the simulated clock drifts inside a rollout, for the talk.

    ./.venv/bin/python experiments/08_scale_up/plot_clock.py [label=name ...]   -> figures/clock_drift.png and .json

For every scored rollout (400 generated messages from a real starting point) the messages are cut into blocks of
50. For each block: the median, over a stock's windows, of the market time the generated block spans, divided by
the same median for the real continuation (the 400 real messages after the same start); then the geometric mean
over the 17 stocks. 1 means the simulated clock keeps real pace in that part of the rollout; below 1 it runs fast.
Uses the scorecard's own helpers (experiments/12_sim_scorecard/diag_clock.py) for windows and real streams.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "12_sim_scorecard"))
import diag_clock as D                     # noqa: E402
from common import DATE, sym_root          # noqa: E402

OUT = HERE / "figures"
SYMS = ["INTC", "CSCO", "MSFT", "AAPL", "AMZN", "BKNG", "SPY", "QQQ", "SIRI", "NIO", "TLT", "C", "ROKU", "ADBE", "COG", "PTON", "VIAC"]
PAPER, INK, SOFT, MUTED, GRID = "#FFFFFF", "#111111", "#333333", "#777777", "#E5E7EB"
DEFAULT = [("M_v2c_4x_seed0", "24 stocks, 7.6M", "#777777"),
           ("ladder_M_5d_2p_seed0", "whole market, 7.6M, as trained", "#257de0"),
           ("ladder_M_5d_2p_tiltfit_seed0", "whole market, 7.6M, clock repaired", "#d9730d")]
BLOCK, N = 50, 400


def block_ratio(label):
    """(ratio per block, symbols used): geometric mean over the stocks of generated / real block span."""
    logs = []
    for sym in SYMS:
        f = sym_root(sym) / "gen" / label / "rollouts.npz"
        if not f.exists():
            continue
        stream, windows = D.windows_of(sym, DATE)
        with np.load(f) as z:
            ts, rid = z["ts"].astype(np.float64), z["real_id"]
        by_id = {w["real_id"]: w for w in windows}
        ws = [by_id[int(r)] for r in rid]
        g0 = np.array([w["g0"] for w in ws])
        real = stream["ts"][g0[:, None] + np.arange(N)[None, :]].astype(np.float64)
        t0g = np.array([w["t0_ns"] for w in ws], np.float64)[:, None]
        t0r = stream["ts"][g0 - 1].astype(np.float64)[:, None]
        gen_edges = np.concatenate([t0g, ts[:, BLOCK - 1::BLOCK]], axis=1)       # time at the end of every block
        real_edges = np.concatenate([t0r, real[:, BLOCK - 1::BLOCK]], axis=1)
        gs, rs = np.median(np.diff(gen_edges, axis=1), axis=0), np.median(np.diff(real_edges, axis=1), axis=0)
        logs.append(np.log(np.maximum(gs, 1.0) / np.maximum(rs, 1.0)))
    return (np.exp(np.mean(logs, axis=0)), len(logs)) if logs else (None, 0)


def main():
    OUT.mkdir(exist_ok=True)
    series = DEFAULT
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 18})
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=200)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor(PAPER)
    x = np.arange(BLOCK, N + 1, BLOCK) - BLOCK / 2
    drawn = {}
    ax.axhline(1.0, color=INK, lw=1.2, zorder=1)
    for label, name, colour in series:
        r, n = block_ratio(label)
        if r is None:
            continue
        ax.plot(x, r, color=colour, lw=2.4, marker="o", ms=9, mfc=colour, mec=PAPER, mew=2, label=name, zorder=3, solid_capstyle="round")
        drawn[label] = {"name": name, "symbols": n, "ratio_by_block_of_50": [round(float(v), 4) for v in r]}
    ax.text(8, 1.03, "real pace = 1", color=SOFT, va="bottom", fontsize=17.5)
    ax.set_xlim(0, N); ax.set_ylim(0, 2.6)                 # room above the lines for the legend
    ax.set_xticks(range(0, N + 1, 100))
    ax.set_xlabel("generated message number in the rollout", color=SOFT, labelpad=8)
    ax.set_ylabel("simulated time / real time", color=SOFT, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=17.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=17.5, labelcolor=INK, handlelength=1.4, labelspacing=0.35)
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "clock_drift.png", facecolor=PAPER)
    (OUT / "clock_drift.json").write_text(json.dumps(drawn, indent=1))
    for k, v in drawn.items():
        print(k, v["symbols"], v["ratio_by_block_of_50"])


if __name__ == "__main__":
    main()
