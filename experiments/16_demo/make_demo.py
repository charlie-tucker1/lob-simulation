# Author: Claude Code, 2026-12-01
"""Demo animation for the talk: a real and a simulated limit order book, side by side, from the
same starting moment, advancing by the same number of messages per frame.

    ./.venv/bin/python experiments/16_demo/make_demo.py              # demo.gif, demo.mp4, stills, demo.json
    ./.venv/bin/python experiments/16_demo/make_demo.py --repaired   # the same, plus demo_repaired.gif / .mp4

Nothing is sampled here. The script reads rollouts that the scorecard of experiment 12 already
made (validation day 2019-12-30, INTC, 200 windows, 400 generated messages each):

    copy <label>/INTC/rollouts.npz and sample.json, as experiments/12_sim_scorecard/cloud_sample.py wrote them, to
        experiments/16_demo/scratch/rollouts/<label>/       (<bucket> below is wherever the reader keeps the rollouts)

Which window is shown is decided by a rule, not by eye (select_window): the window whose ratio of
simulated to real elapsed time over the 400 messages is the median of the 200 windows.

Both panels start from the real book at g0 (lobster.DayBook(stream).at(g0)). Frame k shows, on the
left, the book after the real messages g0 .. g0+k-1 and, on the right, the book after the first k
messages of the rollout. A message is one stream message (a replace is ONE message here; the
scorecard's files count it as two rows). The clocks are the timestamps of the last message applied.

The checks of main() must pass before anything is drawn; their outcomes are written to demo.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True                    # read-only outside this folder: no .pyc beside the imports
HERE = Path(__file__).resolve().parent
SCORECARD = HERE.parent / "12_sim_scorecard"
sys.path.insert(0, str(SCORECARD))
sys.path.insert(0, str(HERE.parents[1]))

import common  # noqa: E402
import convert as scorecard_convert  # noqa: E402
import lobster as L  # noqa: E402
from lobzip import book as B  # noqa: E402

SCRATCH = HERE / "scratch"
BUCKET = "<bucket>/sim/out/{label}/INTC/rollouts.npz"
LABEL = "ctx2048_L_5d_2p_seed0"                   # the 31M-parameter model, 2,048-message window, as trained
LABEL_REPAIRED = "ctx2048_L_5d_2p_tiltfit_seed0"  # the same checkpoint sampled with the fitted clock repair
N_MSG = 400
LEVELS = 10
TICK = 100                                        # one cent in price units (dollars x 10,000)
NEEDED = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")
TYPE_NAMES = ("add", "add_with_mpid", "delete", "cancel", "execution", "execution_at_price", "replace")

# the animation
FPS = 15
START_HOLD, END_HOLD = 22, 45                     # frames: the start is held 22/15 s, the last frame 3 s more
W_IN, H_IN, DPI = 10.0, 5.2, 160                  # 1600 x 832 px, shown at 1000 x 520
PAD_TICKS = 3                                     # price rows kept beyond the widest best bid / best ask
MAX_BYTES = 12 * 1000 * 1000
STILLS_ONLY = []                                  # --stills: draw only these frames into scratch/stills and stop
KEEP_FRAMES = []                                  # --keep-frames: leave the png frames in scratch/frames_<name>

PAPER, INK, SOFT, MUTED, GRID = "#FFFFFF", "#111111", "#333333", "#6B6B6B", "#E2E4E8"
BID, ASK = "#1F5FC4", "#d9730d"                   # checked as a pair for colour-blind separation (dataviz validator)
FS_TITLE, FS_SUB, FS_VAL, FS_LAB, FS_CAP = 17, 12, 20, 11, 15


# ----------------------------------------------------------------------------- data

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rollouts(label):
    folder = SCRATCH / "rollouts" / label
    path = folder / "rollouts.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing; copy it from\n  {BUCKET.format(label=label)}")
    with np.load(path) as z:
        roll = {k: z[k] for k in z.files}
    sample = json.loads((folder / "sample.json").read_text())
    if sample["label"] != label or sample["symbol"] != common.SYMBOL or sample["date"] != common.DATE:
        raise SystemExit(f"{folder}/sample.json is not {label} on {common.SYMBOL} {common.DATE}")
    if roll["ts"].shape != (200, N_MSG):
        raise SystemExit(f"{path}: expected 200 rollouts of {N_MSG} messages, found {roll['ts'].shape}")
    return roll, sample, path


def elapsed_table(stream, starts, roll):
    """Per window: elapsed time of the 400 real and of the 400 simulated messages, both counted from
    t0 (the time of the last real message before the start), in ns."""
    by = {w["real_id"]: w for w in starts}
    rows = []
    for j, rid in enumerate(roll["real_id"]):
        w = by[int(rid)]
        g0, t0 = w["g0"], w["t0_ns"]
        assert int(stream["ts"][g0 - 1]) == t0
        rows.append({"real_id": int(rid), "j": j, "g0": g0, "t0_ns": t0, "split_replace": bool(w["split_replace"]),
                     "real_ns": int(stream["ts"][g0 + N_MSG - 1]) - t0, "sim_ns": int(roll["ts"][j, N_MSG - 1]) - t0})
    return rows


RULE = ("Among the 200 INTC windows of 2019-12-30: ratio = simulated elapsed time / real elapsed time over the "
        "400 messages after the start (each from t0 to the timestamp of the 400th message). Take the median of "
        "the 200 ratios; choose the window whose ratio is closest to it, skipping windows with split_replace "
        "true; ties go to the lowest real_id. With 200 windows the median lies midway between the 100th and "
        "101st ratio, so those two are exactly tied and the lower real_id of the two is taken. Exact integer "
        "arithmetic. The rule was fixed beforehand; it was applied to the elapsed times alone, before the book or "
        "the price path of any window was looked at.")


def select_window(table):
    ratio = {w["real_id"]: Fraction(w["sim_ns"], w["real_ns"]) for w in table}
    srt = sorted(ratio.values())
    n = len(srt)
    med = (srt[n // 2 - 1] + srt[n // 2]) / 2 if n % 2 == 0 else srt[n // 2]
    order = sorted((abs(ratio[w["real_id"]] - med), w["real_id"]) for w in table if not w["split_replace"])
    chosen = order[0][1]
    ranked = sorted(table, key=lambda w: (ratio[w["real_id"]], w["real_id"]))
    rank = {w["real_id"]: i + 1 for i, w in enumerate(ranked)}
    tied = [rid for d, rid in order if d == order[0][0]]
    real_rank = {w["real_id"]: i + 1 for i, w in enumerate(sorted(table, key=lambda w: w["real_ns"]))}
    return chosen, {"rule": RULE, "median_ratio": float(med), "chosen_real_id": chosen,
                    "chosen_rank_of_200_by_ratio": rank[chosen], "windows": n,
                    "skipped_split_replace": sum(w["split_replace"] for w in table),
                    "tied_at_the_median": [{"real_id": rid, "ratio": float(ratio[rid]), "rank": rank[rid]} for rid in tied],
                    "note": ("Reading 'the median of 200' as the lower of the two middle windows instead would give "
                             "the other tied window; the two ratios differ in the third decimal."),
                    "chosen_rank_of_200_by_real_elapsed_time": real_rank[chosen]}


def distribution(table):
    r = np.array([w["sim_ns"] / w["real_ns"] for w in table])
    q = lambda a, p: float(np.percentile(a, p))
    real_s = np.array([w["real_ns"] for w in table]) / 1e9
    sim_s = np.array([w["sim_ns"] for w in table]) / 1e9
    return {"windows": len(r), "what": "simulated elapsed / real elapsed over 400 messages, one value per window",
            "percentiles": "numpy.percentile, linear interpolation",
            "min": float(r.min()), "p05": q(r, 5), "q1": q(r, 25), "median": q(r, 50), "q3": q(r, 75), "p95": q(r, 95),
            "max": float(r.max()), "share_of_windows_below_1": float((r < 1).mean()),
            "share_within_0.67_to_1.5": float(((r >= 2 / 3) & (r <= 1.5)).mean()),
            "real_elapsed_s": {"q1": q(real_s, 25), "median": q(real_s, 50), "q3": q(real_s, 75)},
            "sim_elapsed_s": {"q1": q(sim_s, 25), "median": q(sim_s, 50), "q3": q(sim_s, 75)}}


def columns(cont):
    c = lambda k, d: np.ascontiguousarray(cont[k], d)
    return (c("ts", np.int64), c("type", np.uint8), c("side", np.uint8), c("price", np.int64),
            c("size", np.int32), c("order_id", np.int64), c("old_order_id", np.int64))


def snap(b):
    """(2, LEVELS, 2): [side 0 bid / 1 ask, level from the touch, (price, shares)]; a missing level is 0, 0."""
    out = np.zeros((2, LEVELS, 3), np.int64)
    B.snapshot(b, LEVELS, out)
    return out[:, :, :2].copy()


def walk(cont, b0, n=N_MSG):
    """The book after 0, 1, ..., n messages of `cont`, applied one at a time to a copy of b0."""
    cols = columns(cont)
    b = b0.copy()
    states = np.zeros((n + 1, 2, LEVELS, 2), np.int64)
    states[0] = snap(b)
    for k in range(n):
        b, bad = L._apply_kernel(*cols, k, k + 1, b)
        if bad >= 0:
            raise ValueError(f"message {k} cannot be applied to the book")
        states[k + 1] = snap(b)
    return states


def lobster_row(state):
    """One state in the scorecard's book-row layout (40 integers, ask then bid per level, sentinels)."""
    row = np.zeros(4 * LEVELS, np.int64)
    for k in range(LEVELS):
        ap, az = state[1, k]
        bp, bz = state[0, k]
        row[4 * k: 4 * k + 4] = (ap if az > 0 else L.SENT_ASK, az, bp if bz > 0 else L.SENT_BID, bz)
    return row


def side_view(cont, t0, states):
    ts = np.asarray(cont["ts"][:N_MSG], np.int64)
    clock = np.r_[t0, ts]
    bid, ask = states[:, 0, 0, 0], states[:, 1, 0, 0]
    return {"states": states, "clock_ns": clock, "elapsed_ns": clock - t0, "best_bid": bid, "best_ask": ask,
            "mid": (bid + ask) / 2.0}


# ----------------------------------------------------------------------------- checks

def run_checks(stream, win, real, sim, sim_cont, label, b0):
    """Checks 1 to 4 on the books that will be drawn; raises if one fails. Returns the
    outcomes and `ref`: for each panel the book row and the time that each frame must show, taken
    from files this script did not make where they reach (the first_version segment files for the
    real side, convert.py's files for the simulated side) and from lobster.rows_from_stream beyond
    their 400 rows. render() compares the bars and readouts it has drawn with `ref`, frame by frame."""
    g0, rid = win["g0"], win["real_id"]
    out = {}
    file_ns = lambda text: [int(t.split(".")[0]) * 10**9 + int(t.split(".")[1]) for t in text]
    seg_times = lambda part: file_ns([ln.split(",")[0] for ln in common.seg_file(part, "message", rid).read_text().splitlines()])
    ref = {name: {"rows": np.zeros((N_MSG + 1, 4 * LEVELS), np.int64), "ns": np.zeros(N_MSG + 1, np.int64),
                  "frames_from_files": 1} for name in ("real", "sim")}
    row = lambda st: lobster_row(st)

    # (1) both panels start from the real book at g0
    same = bool(np.array_equal(real["states"][0], sim["states"][0]) and np.array_equal(real["states"][0], snap(b0)))
    cond = np.loadtxt(common.seg_file("cond", "orderbook", rid), dtype=np.int64, delimiter=",", ndmin=2)
    seg = bool(np.array_equal(cond[-1], row(real["states"][0])))
    t0_file = seg_times("cond")[-1]
    out["1_start_book"] = {"sim_frame0_equals_real_book_at_g0": same,
                           "equals_last_context_row_of_the_lob_fidelity_segment_file": seg,
                           "t0_equals_the_time_of_that_row": t0_file == win["t0_ns"],
                           "pass": same and seg and t0_file == win["t0_ns"]}
    for v in ref.values():
        v["rows"][0], v["ns"][0] = cond[-1], t0_file

    # (2) the real panel after 400 messages is the real book at g0 + 400 (a fresh walk of the day)
    end = snap(L.DayBook(stream).at(g0 + N_MSG))
    ok2 = bool(np.array_equal(end, real["states"][N_MSG]))
    real_cont = {k: stream[k][g0:g0 + N_MSG] for k in NEEDED}
    msg, books, src, _ = L.rows_from_stream(real_cont, b0)
    seg_real = np.loadtxt(common.seg_file("real", "orderbook", rid), dtype=np.int64, delimiter=",", ndmin=2)
    seg_ns = seg_times("real")
    n = min(len(seg_real), len(src))
    for k, r in enumerate(np.r_[np.nonzero(np.diff(src))[0], len(src) - 1]):       # the last row of each message
        in_file = r < len(seg_real)
        ref["real"]["rows"][k + 1] = seg_real[r] if in_file else books[r]
        ref["real"]["ns"][k + 1] = seg_ns[r] if in_file else msg[r, 0]
        ref["real"]["frames_from_files"] += int(in_file)
    bad = sum(not np.array_equal(seg_real[r], row(real["states"][src[r] + 1])) for r in range(n))
    out["2_real_end_book"] = {"real_frame400_equals_DayBook_at_g0_plus_400": ok2,
                              "segment_file_rows_compared": int(n), "segment_file_rows_differing": int(bad),
                              "real_messages_covered_by_those_rows": int(src[n - 1]) + 1, "pass": ok2 and bad == 0}

    # (3) the simulated books drawn are what convert.py writes for this rollout
    folder = SCRATCH / "convert_check" / label
    if folder.exists():
        shutil.rmtree(folder)
    one = {k: sim_cont[k][None, :] for k in NEEDED}
    one["real_id"] = np.array([rid])
    info = scorecard_convert.convert(one, folder, stream=stream)
    file_times, _, file_books = L.read_pair(folder, rid)
    file_times = file_ns(file_times)
    msg, books, src, _ = L.rows_from_stream(sim_cont, b0)
    bad_file = sum(not np.array_equal(file_books[r], row(sim["states"][src[r] + 1])) for r in range(len(file_books)))
    last_row = np.r_[np.nonzero(np.diff(src))[0], len(src) - 1]            # the last row of each message
    bad_all = sum(not np.array_equal(books[last_row[k]], row(sim["states"][k + 1])) for k in range(N_MSG))
    in_file = int(src[len(file_books) - 1]) + 1
    for k, r in enumerate(last_row):
        ref["sim"]["rows"][k + 1] = file_books[r] if r < len(file_books) else books[r]
        ref["sim"]["ns"][k + 1] = file_times[r] if r < len(file_books) else msg[r, 0]
        ref["sim"]["frames_from_files"] += int(r < len(file_books))
    spot = {}
    for name, k in (("first", 0), ("middle", N_MSG // 2 - 1), ("last", N_MSG - 1)):
        r = int(last_row[k])
        spot_row = file_books[r] if r < len(file_books) else books[r]
        spot[name] = {"message": k + 1, "row": r + 1, "against": "convert.py file" if r < len(file_books) else
                      "lobster.rows_from_stream (row beyond convert.py's cut at 400 rows)",
                      "equal": bool(np.array_equal(spot_row, row(sim["states"][k + 1])))}
    out["3_sim_books_vs_convert"] = {
        "convert_info": info, "file_rows_compared": int(len(file_books)), "file_rows_differing": int(bad_file),
        "messages_covered_by_the_file": in_file, "rollout_rows_in_all": int(len(src)),
        "all_400_messages_against_rows_from_stream_differing": int(bad_all), "spot": spot,
        "pass": bad_file == 0 and bad_all == 0 and all(s["equal"] for s in spot.values())}

    # (4) no crossed or locked book, no empty side, in any frame of either panel
    crossed = {}
    for name, v in (("real", real), ("sim", sim)):
        crossed[name] = int((v["best_bid"] >= v["best_ask"]).sum())
        crossed[name + "_one_sided"] = int(((v["states"][:, 0, 0, 1] == 0) | (v["states"][:, 1, 0, 1] == 0)).sum())
    back = int((np.diff(sim["clock_ns"]) < 0).sum() + (np.diff(real["clock_ns"]) < 0).sum())
    out["4_no_crossed_book"] = {"frames_per_panel": N_MSG + 1, "crossed_or_locked_frames": crossed,
                                "clock_steps_backwards": back, "pass": not any(crossed.values()) and back == 0}
    failed = [k for k, v in out.items() if not v["pass"]]
    if failed:
        raise SystemExit(f"checks failed: {failed}\n{json.dumps(out, indent=1)}")
    return out, ref


# ----------------------------------------------------------------------------- drawing

def clock_text(ns):
    ms = int(ns) // 10**6
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def price_text(p):
    return f"{p / 10000:.2f}"


def ladder_prices(views):
    """The price rows of both panels: from PAD_TICKS below the lowest best bid to PAD_TICKS above the
    highest best ask of either panel. Every row must lie inside the 10 levels of every frame, so
    that an empty row really is an empty price."""
    lo = min(int(v["best_bid"].min()) for v in views) - PAD_TICKS * TICK
    hi = max(int(v["best_ask"].max()) for v in views) + PAD_TICKS * TICK
    for v in views:
        st = v["states"]
        deep_bid = st[:, 0, LEVELS - 1, 0][st[:, 0, LEVELS - 1, 1] > 0]
        deep_ask = st[:, 1, LEVELS - 1, 0][st[:, 1, LEVELS - 1, 1] > 0]
        if (len(deep_bid) and lo < deep_bid.max()) or (len(deep_ask) and hi > deep_ask.min()):
            raise SystemExit("the price rows reach beyond the 10 levels of some frame; lower PAD_TICKS")
    return np.arange(lo, hi + TICK, TICK)


def widths(view, prices):
    """(frames, rows) shares on the bid side and on the ask side at each price row."""
    idx = {int(p): i for i, p in enumerate(prices)}
    n = len(view["states"])
    w = np.zeros((2, n, len(prices)), np.int64)
    for k in range(n):
        for s in range(2):
            for price, size in view["states"][k, s]:
                if size > 0 and int(price) in idx:
                    w[s, k, idx[int(price)]] = size
    return w


def nice_ticks(top, nbins):
    from matplotlib.ticker import MaxNLocator
    t = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(0, top)
    return [float(x) for x in t if x >= 0]


class Demo:
    """The figure, built once; frame(k) moves the artists."""

    def __init__(self, real, sim, start_ns, sub_left, sub_right):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": FS_LAB})
        self.real, self.sim, self.start_ns = real, sim, start_ns
        self.views = (real, sim)
        self.prices = ladder_prices(self.views)
        self.w = [widths(v, self.prices) for v in self.views]
        size_ticks = nice_ticks(max(int(w.max()) for w in self.w), 4)
        self.size_top = size_ticks[-1]
        self.t_top = max(int(v["elapsed_ns"][-1]) for v in self.views) / 1e9
        t_ticks = [t for t in nice_ticks(self.t_top, 5) if t <= self.t_top * 1.04]
        mids = np.concatenate([v["mid"] for v in self.views])
        cents = np.arange(np.ceil(mids.min() / TICK) * TICK, mids.max() + 1, TICK)
        while len(cents) > 3:                              # at most three labelled prices fit the strip's height
            cents = cents[::2]

        fig = Figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=PAPER)
        self.canvas = FigureCanvasAgg(fig)
        self.fig = fig
        fx, fy = lambda x: x / W_IN, lambda y: y / H_IN
        self.panels = []
        for p, (view, title, sub) in enumerate(zip(self.views, ("Real market", "Simulated"), (sub_left, sub_right))):
            x0 = p * W_IN / 2
            left, right = x0 + 0.78, x0 + 4.70
            text = lambda x, y, s, **kw: fig.text(fx(x0 + x), fy(y), s, va="center", ha="left", **kw)
            text(0.25, 5.00, title, fontsize=FS_TITLE, color=INK)
            text(1.80, 4.985, sub, fontsize=FS_SUB, color=MUTED)
            t_clock = text(0.25, 4.685, "", fontsize=FS_VAL, color=INK)
            t_elapsed = text(2.42, 4.685, "", fontsize=FS_VAL, color=INK)
            t_count = text(3.86, 4.685, "", fontsize=FS_VAL, color=INK)
            text(0.25, 4.425, "clock time", fontsize=FS_LAB, color=MUTED)
            text(2.42, 4.425, "since the start", fontsize=FS_LAB, color=MUTED)
            text(3.86, 4.425, "messages", fontsize=FS_LAB, color=MUTED)

            # the book: one row per price, bar length = shares resting at that price
            ax = fig.add_axes([fx(left), fy(2.11), fx(right - left), fy(2.19)], facecolor=PAPER)
            ax.set_xlim(0, self.size_top * 1.27)
            ax.set_ylim(self.prices[0] - 0.5 * TICK, self.prices[-1] + 0.5 * TICK)
            ax.set_yticks(self.prices)
            ax.set_yticklabels([price_text(q) for q in self.prices])
            ax.set_xticks(size_ticks)
            ax.set_xticklabels([f"{int(t):,}" for t in size_ticks])
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right", "bottom"):
                ax.spines[s].set_visible(False)
            ax.spines["left"].set_color("#9A9A9A")
            ax.spines["left"].set_linewidth(0.8)
            ax.tick_params(colors=SOFT, length=0, labelsize=FS_LAB, pad=4)
            zeros = np.zeros(len(self.prices))
            bars = [ax.barh(self.prices, zeros, height=0.74 * TICK, color=c, lw=0, zorder=3) for c in (BID, ASK)]
            for y, colour, name in ((self.prices[-1], ASK, "asks"), (self.prices[0], BID, "bids")):
                ax.plot([self.size_top * 1.085], [y], marker="s", ms=8, color=colour, lw=0, zorder=3)
                ax.text(self.size_top * 1.125, y, name, color=SOFT, fontsize=FS_LAB, va="center_baseline", ha="left")
            tips = [ax.text(0, 0, "", color=SOFT, fontsize=FS_LAB, va="center_baseline", ha="left", zorder=4) for _ in range(2)]

            # the mid-price against seconds since the start: the same time axis in both panels
            fig.text(fx(left), fy(1.66), "mid-price ($) against seconds since the start", fontsize=FS_LAB,
                     color=MUTED, va="center", ha="left")
            ay = fig.add_axes([fx(left), fy(0.78), fx(right - left), fy(0.72)], facecolor=PAPER)
            ay.set_xlim(-0.015 * self.t_top, 1.045 * self.t_top)
            ay.set_ylim(mids.min() - 0.8 * TICK, mids.max() + 0.8 * TICK)
            ay.set_yticks(cents)
            ay.set_yticklabels([price_text(c) for c in cents])
            ay.set_xticks(t_ticks)
            ay.set_xticklabels([f"{t:g} s" for t in t_ticks])
            ay.grid(axis="y", color=GRID, lw=0.8)
            ay.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ay.spines[s].set_visible(False)
            ay.spines["bottom"].set_color("#9A9A9A")
            ay.spines["bottom"].set_linewidth(0.8)
            ay.tick_params(colors=SOFT, length=0, labelsize=FS_LAB, pad=5)
            line, = ay.plot([], [], color=SOFT, lw=2.0, drawstyle="steps-post", solid_joinstyle="round", zorder=3)
            dot, = ay.plot([], [], marker="o", ms=7, mfc=SOFT, mec=PAPER, mew=1.5, lw=0, zorder=4, clip_on=False)
            self.panels.append({"clock": t_clock, "elapsed": t_elapsed, "count": t_count, "bars": bars, "tips": tips,
                                "line": line, "dot": dot, "ladder": ax})
        # the line under both panels: centred on the first and on the last frame; in between left-aligned
        # where a text of the same length would be centred, so that it does not shake as the digits change
        self.caption = fig.text(0.5, fy(0.25), "", fontsize=FS_CAP, color=INK, va="center", ha="left")
        self.caption_mid = fig.text(0.5, fy(0.25), "", fontsize=FS_CAP, color=INK, va="center", ha="center")
        self.final_text = self.caption_text(N_MSG)
        self.caption.set_text(self.caption_text(N_MSG, total=False))
        self.canvas.draw()
        renderer = self.canvas.get_renderer()
        box = self.caption.get_window_extent(renderer)
        self.caption.set_x(0.5 - box.width / (2 * W_IN * DPI))
        for art in self.panels:                            # the unit, on the line of the size axis's last tick label
            last = art["ladder"].get_xticklabels()[-1].get_window_extent(renderer)
            fig.text((last.x1 + 0.3 * FS_LAB * DPI / 72) / (W_IN * DPI), (last.y0 + last.y1) / 2 / (H_IN * DPI), "shares",
                     fontsize=FS_LAB, color=SOFT, va="center", ha="left")
        self.shown = {"price_rows": [price_text(q) for q in self.prices], "size_axis_ticks": size_ticks,
                      "time_axis_ticks_s": t_ticks, "time_axis_end_s": 1.045 * self.t_top,
                      "mid_axis_ticks": [price_text(c) for c in cents]}

    def start_text(self):
        return f"Start, {clock_text(self.start_ns)}: both panels show the same real order book"

    def caption_text(self, k, total=True):
        r, s = self.real["elapsed_ns"][k] / 1e9, self.sim["elapsed_ns"][k] / 1e9
        text = f"After {k} message{'s' if k != 1 else ''}: real {r:.2f} s, simulated {s:.2f} s"
        if k == N_MSG and total:
            text += f" ({s / r:.2f} of the real time)"
        return text

    def drawn(self):
        """Read back from the artists what each panel shows now: ({price: (side, shares)} for every
        bar of non-zero length, the two labelled touch sizes with their prices, the three readouts)."""
        out = []
        for art in self.panels:
            bars = {}
            for s in range(2):
                for rect in art["bars"][s]:
                    if rect.get_width() > 0:
                        price = int(round(rect.get_y() + rect.get_height() / 2))
                        assert price not in bars, "a bid bar and an ask bar on one price row"
                        bars[price] = (s, int(rect.get_width()))
            tips = [(int(round(t.get_position()[1])), t.get_text()) for t in art["tips"]]
            out.append((bars, tips, art["clock"].get_text(), art["elapsed"].get_text(), art["count"].get_text()))
        return out

    def text_problems(self):
        """After a draw: pairs of visible texts whose boxes overlap, and texts that leave the picture.
        A text's box is its glyphs' (the string's own height and descent on its baseline), not the
        font's full line height, which is taller than the digits and would make neighbouring price
        labels look as if they touched. If the baseline cannot be had, the taller line box is used."""
        from matplotlib.text import Text
        r = self.canvas.get_renderer()
        boxes = []
        for t in self.fig.findobj(Text):
            if t.get_visible() and t.get_text().strip():
                e = t.get_window_extent(r)
                y0, y1 = e.y0, e.y1
                try:
                    (_, (_, _, line_descent), _), = t._get_layout(r)[1]
                    _, h, d = r.get_text_width_height_descent(t.get_text(), t.get_fontproperties(), False)
                    y0 = e.y0 + line_descent - d
                    y1 = y0 + h
                except Exception:
                    pass
                boxes.append((t.get_text(), e.x0, y0, e.x1, y1))
        w, h = W_IN * DPI, H_IN * DPI
        bad = [(a[0], "outside the picture") for a in boxes if a[1] < 2 or a[2] < 2 or a[3] > w - 2 or a[4] > h - 2]
        for i, a in enumerate(boxes):
            for c in boxes[i + 1:]:
                if min(a[3], c[3]) - max(a[1], c[1]) > 1 and min(a[4], c[4]) - max(a[2], c[2]) > 1:
                    bad.append((a[0], c[0]))
        return len(boxes), bad

    def frame(self, k):
        """Draw the state after k messages on each side; returns the RGB image (h, w, 3)."""
        for view, w, art in zip(self.views, self.w, self.panels):
            art["clock"].set_text(clock_text(view["clock_ns"][k]))
            art["elapsed"].set_text(f"{view['elapsed_ns'][k] / 1e9:.2f} s")
            art["count"].set_text(f"{k}")
            for s in range(2):
                for rect, width in zip(art["bars"][s], w[s, k]):
                    rect.set_width(width)
                price, size = view["states"][k, s, 0]
                art["tips"][s].set_position((size + 0.018 * self.size_top, price))
                art["tips"][s].set_text(f"{int(size):,}")
            art["line"].set_data(view["elapsed_ns"][:k + 1] / 1e9, view["mid"][:k + 1])
            art["dot"].set_data([view["elapsed_ns"][k] / 1e9], [view["mid"][k]])
        ends = {0: self.start_text(), N_MSG: self.final_text}
        self.caption.set_text("" if k in ends else self.caption_text(k))
        self.caption_mid.set_text(ends.get(k, ""))
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[:, :, :3].copy()


def expected(row, ns, t0, k, lo, hi):
    """What a panel must show for a reference book row and time, in the form of Demo.drawn()."""
    bars = {}
    for lev in range(LEVELS):
        ap, az, bp, bz = (int(v) for v in row[4 * lev: 4 * lev + 4])
        if az > 0 and lo <= ap <= hi:
            bars[ap] = (1, az)
        if bz > 0 and lo <= bp <= hi:
            bars[bp] = (0, bz)
    tips = [(int(row[2]), f"{int(row[3]):,}"), (int(row[0]), f"{int(row[1]):,}")]
    return bars, tips, clock_text(ns), f"{(int(ns) - t0) / 1e9:.2f} s", f"{k}"


def render(demo, stem, ref):
    """Write the frame files of one animation; returns (frames folder, number of frames, layout
    check, drawn-against-reference check)."""
    from PIL import Image
    folder = SCRATCH / f"frames_{stem}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    n = 0
    layout = {"frames_checked": 0, "texts_per_frame": 0, "frames_with_overlapping_or_clipped_text": 0, "examples": []}
    for k in range(N_MSG + 1):
        img = Image.fromarray(demo.frame(k))
        n_texts, bad = demo.text_problems()
        layout["frames_checked"] += 1
        layout["texts_per_frame"] = n_texts
        layout["frames_with_overlapping_or_clipped_text"] += bool(bad)
        if bad and len(layout["examples"]) < 5:
            layout["examples"].append({"messages": k, "texts": bad[:3]})
        for name, got in zip(("real", "sim"), demo.drawn()):
            want = expected(ref[name]["rows"][k], ref[name]["ns"][k], demo.start_ns, k, demo.prices[0], demo.prices[-1])
            if got != want:
                raise SystemExit(f"{stem}: the {name} panel after {k} messages does not show the reference book\n"
                                 f"drawn    {got}\nexpected {want}")
        for _ in range(START_HOLD if k == 0 else 1 + END_HOLD if k == N_MSG else 1):
            img.save(folder / f"f{n:04d}.png", compress_level=1)
            n += 1
        if k == 0:
            img.save(HERE / f"{stem}_first_frame.png", optimize=True)
        if k == N_MSG:
            img.save(HERE / f"{stem}_last_frame.png", optimize=True)
    if layout["frames_with_overlapping_or_clipped_text"]:
        raise SystemExit(f"text overlaps or leaves the picture: {json.dumps(layout, indent=1)}")
    layout["pass"] = True
    drawn = {"what": ("read back from the drawn bars and texts of every frame and compared with reference book rows "
                      "and times: bid and ask shares at every price row, the two labelled touch sizes, clock, seconds "
                      "since the start, message count. Reference: frame 0 the last context row of the first_version "
                      "segment files; real side the segment files' 400 real rows; simulated side the files convert.py "
                      "wrote for this rollout; beyond those files' 400 rows lobster.rows_from_stream"),
             "frames_compared_per_panel": N_MSG + 1, "frames_differing": 0,
             "real_frames_with_reference_from_files": ref["real"]["frames_from_files"],
             "sim_frames_with_reference_from_convert_py_files": ref["sim"]["frames_from_files"], "pass": True}
    return folder, n, layout, drawn


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(map(str, cmd))}\n{r.stderr[-2000:]}")
    return r.stdout


def probe(path):
    out = run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
               "stream=codec_name,pix_fmt,width,height,nb_read_frames,r_frame_rate:format=duration", "-of", "json", path])
    j = json.loads(out)
    s = j["streams"][0]
    return {"bytes": Path(path).stat().st_size, "duration_s": round(float(j["format"]["duration"]), 2),
            "codec": s["codec_name"], "pix_fmt": s["pix_fmt"], "width": s["width"], "height": s["height"],
            "frames": int(s["nb_read_frames"]), "frame_rate": s["r_frame_rate"]}


def encode(folder, stem):
    """demo.gif (one palette for the whole clip, no dithering, loops) and demo.mp4 (H.264, yuv420p).
    Both must stay under 12 MB; the gif steps down in width, the mp4 in bit rate, until they do."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not installed")
    src = ["-framerate", str(FPS), "-i", str(folder / "f%04d.png")]
    files = {}
    gif = HERE / f"{stem}.gif"
    for width in (1600, 1400, 1200, 1000):
        scale = "" if width == int(W_IN * DPI) else f"scale={width}:-2:flags=lanczos,"
        run(["ffmpeg", "-y", "-v", "error", *src, "-vf",
             f"{scale}split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
             "-loop", "0", str(gif)])
        if gif.stat().st_size < MAX_BYTES:
            break
    else:
        raise SystemExit(f"{gif} is still over 12 MB at 1000 px")
    files[gif.name] = probe(gif)
    mp4 = HERE / f"{stem}.mp4"
    # this ffmpeg has no libx264; libopenh264 with the quantiser capped gives clean text (measured on these
    # frames: 58 dB PSNR against the drawn frames at qmax 14, 46 dB with its default rate control)
    for rate, qmax in (("8000k", "14"), ("4000k", "20"), ("2400k", "28")):
        run(["ffmpeg", "-y", "-v", "error", *src, "-vf", "fps=30,format=yuv420p", "-c:v", "libopenh264", "-profile:v", "high",
             "-b:v", rate, "-maxrate", rate, "-qmin", "2", "-qmax", qmax, "-g", "60", "-movflags", "+faststart", str(mp4)])
        if mp4.stat().st_size < MAX_BYTES:
            break
    else:
        raise SystemExit(f"{mp4} is still over 12 MB")
    files[mp4.name] = probe(mp4) | {"encoder": "libopenh264", "bit_rate_cap": rate, "qmax": int(qmax),
                                    "note": "each drawn frame twice (30 frames per second); stops on the last frame"}
    for name in (f"{stem}_first_frame.png", f"{stem}_last_frame.png"):
        files[name] = {"bytes": (HERE / name).stat().st_size, "width": int(W_IN * DPI), "height": int(H_IN * DPI)}
    return files


# ----------------------------------------------------------------------------- one animation

def make(stem, label, stream, starts, day_book_at, win_id=None, sub_right="31M-parameter model"):
    """Select (or take) the window, check, draw, encode. Returns the record for demo.json."""
    roll, sample, npz = load_rollouts(label)
    table = elapsed_table(stream, starts, roll)
    selection = None
    if win_id is None:
        win_id, selection = select_window(table)
    win = next(w for w in table if w["real_id"] == win_id)
    g0, t0, j = win["g0"], win["t0_ns"], win["j"]
    b0 = day_book_at(g0)
    real_cont = {k: stream[k][g0:g0 + N_MSG] for k in NEEDED}
    sim_cont = {k: roll[k][j] for k in NEEDED}
    real = side_view(real_cont, t0, walk(real_cont, b0))
    sim = side_view(sim_cont, t0, walk(sim_cont, b0))
    checks, ref = run_checks(stream, win, real, sim, sim_cont, label, b0)
    common.log(f"{stem}: window {win_id}, checks passed")

    demo = Demo(real, sim, t0, "INTC, 30 December 2019", sub_right)
    if STILLS_ONLY:
        from PIL import Image
        (SCRATCH / "stills").mkdir(parents=True, exist_ok=True)
        for k in STILLS_ONLY:
            Image.fromarray(demo.frame(k)).save(SCRATCH / "stills" / f"{stem}_{k:03d}.png")
        return None
    folder, n_frames, layout, drawn = render(demo, stem, ref)
    checks["3b_drawn_frames_vs_reference"] = drawn
    checks["5_layout"] = layout | {"what": "the bounding boxes of all texts, in every frame: none overlap, none leave the "
                                           "picture; the first, a middle and the last frame were also looked at by eye, "
                                           "as drawn and as decoded from the gif and the mp4"}
    common.log(f"{stem}: {n_frames} frames drawn")
    files = encode(folder, stem)
    if not KEEP_FRAMES:
        shutil.rmtree(folder)                              # 46 MB of png per animation; the script redraws them in 30 s
    ratios = np.array([w["sim_ns"] / w["real_ns"] for w in table])
    ratio = win["sim_ns"] / win["real_ns"]
    kinds = lambda c: {TYPE_NAMES[t]: int(n) for t, n in enumerate(np.bincount(c["type"], minlength=7)) if n}
    rec = {
        "label": label,
        "model": {"parameters": sample["parameters"], "config": sample["config"],
                  "checkpoint_sha256": sample["checkpoint_sha256"], "checkpoint": Path(sample["checkpoint"]).name},
        "sampler": {k: sample[k] for k in ("seed", "temperature", "time_tilt", "time_long_bias", "clock_governor",
                                           "context_messages", "when", "script")},
        "rollouts": {"from": BUCKET.format(label=label), "sha256": sha256(npz), "windows": int(len(roll["real_id"])),
                     "messages_per_rollout": int(roll["ts"].shape[1])},
        "window": {"real_id": win_id, "g0": g0, "t0_ns": t0, "start_clock": clock_text(t0),
                   "split_replace": win["split_replace"], "messages": N_MSG,
                   "real_elapsed_s": win["real_ns"] / 1e9, "sim_elapsed_s": win["sim_ns"] / 1e9,
                   "sim_over_real": ratio, "real_end_clock": clock_text(real["clock_ns"][-1]),
                   "sim_end_clock": clock_text(sim["clock_ns"][-1]),
                   "share_of_the_200_windows_with_a_smaller_ratio": float((ratios < ratio).mean()),
                   "share_of_the_200_windows_with_a_shorter_real_elapsed_time":
                       float(np.mean([w["real_ns"] < win["real_ns"] for w in table])),
                   "real_message_types": kinds(real_cont), "sim_message_types": kinds(sim_cont),
                   "real_best_bid_range": [price_text(real["best_bid"].min()), price_text(real["best_bid"].max())],
                   "sim_best_bid_range": [price_text(sim["best_bid"].min()), price_text(sim["best_bid"].max())],
                   "real_mid_changes": int((np.diff(real["mid"]) != 0).sum()),
                   "sim_mid_changes": int((np.diff(sim["mid"]) != 0).sum())},
        "ratio_over_the_200_windows": distribution(table),
        "shown": {"first_frame_text": demo.start_text(), "last_frame_text": demo.final_text,
                  "last_frame_readouts": {"real": {"clock": clock_text(real["clock_ns"][-1]),
                                                   "since_start": f"{win['real_ns'] / 1e9:.2f} s", "messages": N_MSG},
                                          "simulated": {"clock": clock_text(sim["clock_ns"][-1]),
                                                        "since_start": f"{win['sim_ns'] / 1e9:.2f} s", "messages": N_MSG}},
                  "panel_subtitles": ["INTC, 30 December 2019", sub_right], **demo.shown},
        "animation": {"frames_per_second": FPS, "frames": n_frames, "seconds": round(n_frames / FPS, 2),
                      "start_hold_frames": START_HOLD, "end_hold_frames": END_HOLD, "messages_per_frame": 1,
                      "pixels": [int(W_IN * DPI), int(H_IN * DPI)], "gif_loops": True},
        "files": files,
        "checks": checks,
    }
    if selection is not None:
        rec["selection"] = selection
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repaired", action="store_true", help="also make demo_repaired.* for the same window")
    ap.add_argument("--stills", default="", help="layout test: comma-separated message counts to draw, nothing else is written")
    ap.add_argument("--keep-frames", action="store_true", help="keep the png frames under scratch/ after encoding")
    a = ap.parse_args()
    STILLS_ONLY.extend(int(k) for k in a.stills.split(",") if k)
    KEEP_FRAMES.extend([True] if a.keep_frames else [])
    t_start = time.time()
    stream = common.real_stream()
    starts = common.load_starts()["windows"]
    assert common.DATE == "2019-12-30" and len(starts) == 200

    def day_book_at(g):                                   # a fresh walk each time: positions need not increase
        return L.DayBook(stream).at(g)

    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "experiments/16_demo/make_demo.py",
           "symbol": common.SYMBOL, "date": common.DATE,
           "how_to_read": ("Both panels start from the real book at g0 and advance by ONE MESSAGE per frame on each "
                           "side: equal message counts, not equal wall-clock time. A message is a stream message "
                           "(a replace is one message; the scorecard's files count it as two rows, so its 400 rows "
                           "are slightly fewer messages). Elapsed time runs from t0, the time of the last real "
                           "message before the start, to the timestamp of the last message applied. Clock readouts "
                           "are cut (not rounded) to the millisecond; elapsed seconds are rounded to 0.01 s."),
           "colours": {"bids": BID, "asks": ASK}}
    first = make("demo", LABEL, stream, starts, day_book_at)
    if STILLS_ONLY:
        if a.repaired:
            make("demo_repaired", LABEL_REPAIRED, stream, starts, day_book_at, win_id=select_window(
                elapsed_table(stream, starts, load_rollouts(LABEL)[0]))[0], sub_right="31M-parameter model, clock repaired")
        return
    out.update(first)
    if a.repaired:
        rec = make("demo_repaired", LABEL_REPAIRED, stream, starts, day_book_at, win_id=out["window"]["real_id"],
                   sub_right="31M-parameter model, clock repaired")
        rec["note"] = ("Same window as demo.gif (chosen by the rule on the as-trained label, not on this one). "
                       "See window.share_of_the_200_windows_with_a_smaller_ratio for where this window sits in "
                       "the repaired label's own distribution.")
        out["repaired"] = rec
    out["seconds_to_make"] = round(time.time() - t_start, 1)
    common.write_json(HERE / "demo.json", out)
    common.log(f"wrote {HERE / 'demo.json'} in {out['seconds_to_make']} s")


if __name__ == "__main__":
    main()
