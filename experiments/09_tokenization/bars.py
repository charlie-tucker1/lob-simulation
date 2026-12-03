"""Stage B, test 6 (CPU part): closed bars of four kinds as a coarse context stream.

    bars.py thresholds         the bit-bar threshold per symbol, from the TRAIN days -> runs/bar_thresholds.json
    bars.py build WORKERS      bar tables for the 96 train and validation symbol-days -> data/tok09/bars/
    bars.py pool               the pooled train arrays -> data/tok09/pool/bar_<kind>.npy, bartable_<kind>.npy

Four kinds of bar, each with 390 bars per train day on average (the number used for the clock features):

    time     a bar every 57,600 s / 390 = 147.7 s of the 04:00 to 20:00 day
    volume   every `volume` shares traded          (threshold of clocks.py, train days)
    dollar   every `dollar` dollars traded         (threshold of clocks.py, train days)
    bits     every B bits of the counting model's codelength ("ladder4": the sum of a message's groups minus
             the raw time bits the tokenizer leaves unmodelled); B = the symbol's mean train-day total / 390.
             The stored arrays under data/codelengths/ladder4 cover the train days of INTC only, so the bits
             are computed here with lobzip.budget.ladder.cost (same settings; equal to the stored array on
             INTC 2019-12-30). The counting model is adaptive and has a decoder, so a decoder can follow
             this clock.

A bar closes at the first message whose running total reaches the next multiple of the threshold. A closed
bar is summarised by six small integers (0 is kept for "no bar"):

    0  return: mid after the closing message minus mid after the previous bar's closing message, in half
       ticks, clipped to -60..60, plus 61
    1  duration: bit length of the nanoseconds between the two closing messages, plus 1
    2  shares traded in the bar (lc1 code)
    3  signed volume: 1 + round(8 + 8 x (buys - sells) / shares), 9 if nothing traded
    4  messages in the bar (lc1)
    5  spread after the closing message, in ticks (lc1; 0 if the book has one side)

For every row r of a day in TokData's layout (row 0 = start of day, row r = message r-1), nb[r] is the number
of bars closed by the messages in rows 1..r (messages 0..r-1): what a decoder has when it predicts message r.
A model is given the last 32 of them for the FIRST row of a window, so the bar positions hold nothing later
than the window's first input.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BIG, PAIRS96, PANEL3, RUNS, load_stream, no_test_day, write_json
from clocks import BARS_PER_DAY, load_thresholds
from lobzip import data
from lobzip._jit import alloc
from lobzip.book import (ERR_FULL, best_price, book_add, book_find, book_reduce, book_remove, book_replace,
                         grow_book, new_book)
from lobzip.data import T_C, T_D, T_E, T_F, T_U, TICK
from lobzip.nn import prep, tokens as T

KINDS = ("time", "volume", "dollar", "bits")
N_BAR, N_BARF = 32, 6
BAR_DIR = BIG / "bars"
POOL = BIG / "pool"
BIT_THRESHOLDS = RUNS / "bar_thresholds.json"
DAY_START, DAY_NS = 14_400 * 10**9, 57_600 * 10**9
_lc1 = np.vectorize(lambda v: T.lc1.py_func(int(v)), otypes=[np.int64])


@alloc
def touch_kernel(ts, typ, side, price, size, oid, old_oid, mid2, spread):
    """mid2[i] (best bid tick + best ask tick, 0 if a side is empty) and spread[i] after message i."""
    b = new_book(4096)
    for i in range(len(ts)):
        t = typ[i]
        if t <= T_F:
            slot = book_add(b, oid[i], side[i], price[i], size[i], i, ts[i])
            if slot == ERR_FULL:
                b = grow_book(b)
                slot = book_add(b, oid[i], side[i], price[i], size[i], i, ts[i])
            if slot < 0:
                return i
        else:
            slot = book_find(b, old_oid[i] if t == T_U else oid[i])
            if slot < 0:
                return i
            if t == T_D:
                book_remove(b, slot)
            elif t == T_U:
                new = book_replace(b, slot, oid[i], price[i], size[i], i, ts[i])
                if new == ERR_FULL:
                    b = grow_book(b)
                    new = book_replace(b, slot, oid[i], price[i], size[i], i, ts[i])
                if new < 0:
                    return i
            elif book_reduce(b, slot, size[i]) < 0:
                return i
        bb = best_price(b, 0)
        ba = best_price(b, 1)
        if bb > 0 and ba > 0:
            mid2[i] = bb // TICK + ba // TICK
            spread[i] = ba // TICK - bb // TICK
    return -1


def message_bits(sym, date, stream=None):
    """Bits per message of the counting model ("ladder4": lobzip.budget.ladder.cost, rung 4, Track B,
    limits 64 and 256, which reproduces data/codelengths/ladder4 exactly) without the raw time bits the
    tokenizer leaves unmodelled. float64 (n,). Computed from the stream, so train days need no stored array."""
    from lobzip.budget import ladder
    stream = load_stream(sym, date) if stream is None else stream
    bits, _ = ladder.cost(stream, 4, "B", 64, 256)
    raw_time = np.asarray(prep.load_tokens(sym, no_test_day(date))["rawbits"][:, T.G_TIME], np.float64)
    return bits.sum(1, dtype=np.float64) - raw_time


def bit_threshold(sym):
    return sym, float(np.mean([message_bits(sym, d).sum() for d in data.TRAIN_DATES]) / BARS_PER_DAY)


def lc1(v):
    v = np.asarray(v, np.int64)
    return _lc1(v) if v.size else v


def bars_of(sym, date, thr, bit_thr):
    """{kind: (nb int32 (n+1,), table uint8 (bars, 6))} for one symbol-day."""
    s = load_stream(sym, date)
    n = len(s["ts"])
    mid2, spread = np.zeros(n, np.int64), np.zeros(n, np.int64)
    assert touch_kernel(s["ts"], s["type"], s["side"], s["price"], s["size"], s["order_id"], s["old_order_id"], mid2, spread) < 0
    trade = (s["type"] == T_E) | (s["type"] == T_C)
    sh = np.where(trade, s["size"], 0).astype(np.int64)
    signed = np.where(s["side"] == 1, sh, -sh)
    dollars = sh * s["price"] // 10000
    # carry the last defined mid forward (a one-sided book keeps the previous mid)
    last = np.maximum.accumulate(np.where(mid2 > 0, np.arange(n), 0))
    mid_ff = mid2[last]
    clock = {"time": ((s["ts"] - DAY_START).astype(np.float64), DAY_NS / BARS_PER_DAY),
             "volume": (np.cumsum(sh).astype(np.float64), thr["volume"]),
             "dollar": (np.cumsum(dollars).astype(np.float64), thr["dollar"]),
             "bits": (np.cumsum(message_bits(sym, date, s)), bit_thr)}
    csh, csg = np.cumsum(sh), np.cumsum(signed)
    out = {}
    for kind, (cum, t) in clock.items():
        k = np.floor(np.maximum(cum, 0.0) / t).astype(np.int64)
        close = np.flatnonzero(np.diff(np.concatenate([[0], k])) > 0)          # messages that close a bar
        nb = np.zeros(n + 1, np.int32)
        nb[1:] = np.searchsorted(close, np.arange(n), side="right")             # closed by messages 0..r-1
        prev = np.concatenate([[-1], close[:-1]])
        at = lambda a, i, first: np.where(i >= 0, a[np.maximum(i, 0)], first)
        vol = csh[close] - at(csh, prev, 0)
        sg = csg[close] - at(csg, prev, 0)
        table = np.zeros((len(close), N_BARF), np.uint8)
        m1, m0 = mid_ff[close], at(mid_ff, prev, 0)                              # 0 = no two-sided book yet
        table[:, 0] = np.where((m1 > 0) & (m0 > 0), np.clip(m1 - m0, -60, 60), 0) + 61
        dur = s["ts"][close] - at(s["ts"], prev, DAY_START)
        table[:, 1] = np.floor(np.log2(np.maximum(dur, 1))).astype(np.int64) + 2
        table[:, 2] = lc1(vol)
        table[:, 3] = np.where(vol > 0, 1 + np.rint(8 + 8 * sg / np.maximum(vol, 1)), 9)
        table[:, 4] = lc1(close - prev)
        table[:, 5] = np.where(mid2[close] > 0, lc1(spread[close]), 0)
        out[kind] = (nb, table)
    return out


def build_one(args):
    sym, date = args
    thr = load_thresholds()[sym]
    bit_thr = json.loads(BIT_THRESHOLDS.read_text())["per_symbol"][sym]
    d = BAR_DIR / sym / date
    d.mkdir(parents=True, exist_ok=True)
    counts = {}
    for kind, (nb, table) in bars_of(sym, date, thr, bit_thr).items():
        np.save(d / f"{kind}_nb.npy", nb)
        np.save(d / f"{kind}_table.npy", table)
        counts[kind] = len(table)
    return sym, date, counts


def load_bars(sym, date, kind):
    d = BAR_DIR / sym / date
    return np.load(d / f"{kind}_nb.npy"), np.load(d / f"{kind}_table.npy")


def padded(nb, table, offset=0):
    """Index of the first of the 32 bar rows for every row of a day, and the day's table with 32 empty
    rows in front (so that the 32 rows always exist)."""
    return (offset + nb).astype(np.int64), np.concatenate([np.zeros((N_BAR, N_BARF), np.uint8), table])


def build_pool():
    """Per pooled row the index of its 32 bar rows; one table for all 72 train days."""
    for kind in KINDS:
        idx, tables, off = [], [], 0
        for sym, date in PANEL3:
            i, t = padded(*load_bars(sym, date, kind), offset=off)
            idx.append(i)
            tables.append(t)
            off += len(t)
        np.save(POOL / f"bar_{kind}.npy", np.concatenate(idx))
        np.save(POOL / f"bartable_{kind}.npy", np.concatenate(tables))
        print("pool bars", kind, off, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "thresholds":
        with ProcessPoolExecutor(4) as ex:
            per = dict(ex.map(bit_threshold, data.PANEL))
        write_json(BIT_THRESHOLDS, {"bars_per_train_day": BARS_PER_DAY, "fitted_on": list(data.TRAIN_DATES),
                                    "unit": "bits of ladder4 without raw time bits", "per_symbol": per})
        print(per)
    elif sys.argv[1] == "build":
        rows = []
        with ProcessPoolExecutor(min(int(sys.argv[2]), 4)) as ex:
            for sym, date, counts in ex.map(build_one, PAIRS96):
                rows.append({"symbol": sym, "date": date, "bars": counts})
                print(sym, date, counts, flush=True)
        write_json(RUNS / "bar_build.json", {"rows": rows})
    else:
        build_pool()
