"""Test 5: clocks as model inputs (CPU). Volume, dollar and imbalance bars and directional-change
state, all as functions of messages already coded, plus the two coordinates for test 5b.

    clocks.py thresholds          per-symbol bar thresholds from the TRAIN days -> runs/clock_thresholds.json
    clocks.py build WORKERS       clock.npy and pos.npy for the 96 train and validation symbol-days,
                                  under data/tok09/clock/<SYMBOL>/<DATE>/

Nothing here costs bits: a decoder that has the earlier messages can compute every number. The
thresholds are side information fitted on the three train days only (three numbers per symbol).

clock[i], uint8 (n, 16): the state BEFORE message i, i.e. a function of messages 0..i-1. "now" is
the time of message i-1: the time of message i is not known before it is decoded. 0 = undefined.

    col  meaning
    0    shares traded in the last second                (lc1 code: exact below 16, then 8 steps per octave)
    1    shares traded in the last 60 seconds            (lc1)
    2    dollars traded in the last second               (lc1)
    3    dollars traded in the last 60 seconds           (lc1)
    4    messages in the last second                     (lc1)
    5    time since the last trade                       (bit length of the nanoseconds, plus 1)
    6    time since the mid price last changed           (bit length of the nanoseconds, plus 1)
    7    how full the current volume bar is              (1..16: sixteenths of the symbol's share threshold)
    8    how full the current dollar bar is              (1..16)
    9    the imbalance-bar statistic theta               (1..17: 9 = balanced; +-8 = at the threshold)
    10   directional-change state at 1 tick: mode        (1 = up, 2 = down)
    11   ... distance of the mid from the extreme since the last turn, in half ticks (lc1)
    12, 13   the same at 2 ticks
    14, 15   the same at 4 ticks

Definitions. A trade is an E or a C message (shares = its size; dollars = size x its price; an E
trades at the resting order's price, which the stream carries). The aggressor buys when the
resting order is an ask. Bars restart every day. A volume (dollar) bar closes whenever the shares
(dollars) traded since the last close reach the symbol's threshold; the excess is carried into
the next bar. theta is the signed traded volume (buys minus sells) since the last imbalance-bar
close, and an imbalance bar closes when |theta| reaches the symbol's imbalance threshold (a fixed
threshold per symbol, not the running expectation of the book this idea comes from). The
thresholds are set so that a train day has 390 bars of each kind on average (390 = the minutes of
a regular session; no other value was tried).
Directional change at d ticks: the mode starts "up" at the first two-sided book; in up mode the
extreme is the highest mid since the last turn, and a mid at least d ticks below it turns the
mode to "down" (and so on, mirrored).

pos[i], float64 (n, 2): coordinates of message i ITSELF for rotary positions (test 5b): its time in
seconds since midnight, and the shares traded up to and including it, in volume bars.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BIG, PAIRS96, RUNS, load_stream, write_json
from lobzip import data
from lobzip._jit import alloc, hot
from lobzip.book import (ERR_FULL, best_price, book_add, book_find, book_reduce, book_remove,
                         book_replace, grow_book, new_book)
from lobzip.data import T_C, T_D, T_E, T_F, T_U, TICK
from lobzip.nn.tokens import bitlen, lc1

N_CLOCK = 16
BARS_PER_DAY = 390
DC_TICKS = (1, 2, 4)
CLOCK_DIR = BIG / "clock"
THRESHOLDS = RUNS / "clock_thresholds.json"
SEC = 1_000_000_000
BIG_INT = 2 ** 31 - 1


@hot
def _fill(v, thr):
    """1..16: sixteenths of a threshold already traded."""
    k = int(16.0 * v / thr)
    return 1 + min(max(k, 0), 15)


@alloc
def clock_kernel(ts, typ, side, price, size, oid, old_oid, thr, clock, pos, bars):
    """One replay of a symbol-day. thr = (shares per volume bar, dollars per dollar bar, imbalance
    threshold). bars[0..2] receive the number of volume, dollar and imbalance bars closed.
    Returns -1 or the first message that does not fit the book."""
    n = len(ts)
    b = new_book(4096)
    tr_ts = np.empty(n, np.int64)                   # the day's trades so far: time, shares, dollars
    tr_sh = np.empty(n, np.int64)
    tr_dl = np.empty(n, np.int64)
    nt = 0
    lo1 = 0                                         # first trade inside the last second / last 60 s
    lo60 = 0
    sh1 = 0
    sh60 = 0
    dl1 = 0
    dl60 = 0
    j1 = 0                                          # first message inside the last second
    last_trade = -1
    last_mid = -1
    volbar = 0.0
    dolbar = 0.0
    theta = 0.0
    cumvol = 0
    mid2 = 0                                        # best bid tick + best ask tick (twice the mid), 0 = none yet
    mode = np.zeros(3, np.int64)
    ext = np.zeros(3, np.int64)
    for i in range(n):
        now = ts[i - 1] if i > 0 else 0
        while lo1 < nt and tr_ts[lo1] <= now - SEC:
            sh1 -= tr_sh[lo1]
            dl1 -= tr_dl[lo1]
            lo1 += 1
        while lo60 < nt and tr_ts[lo60] <= now - 60 * SEC:
            sh60 -= tr_sh[lo60]
            dl60 -= tr_dl[lo60]
            lo60 += 1
        while j1 < i and ts[j1] <= now - SEC:
            j1 += 1
        clock[i, 0] = lc1(min(sh1, BIG_INT))
        clock[i, 1] = lc1(min(sh60, BIG_INT))
        clock[i, 2] = lc1(min(dl1, BIG_INT))
        clock[i, 3] = lc1(min(dl60, BIG_INT))
        clock[i, 4] = lc1(i - j1)
        clock[i, 5] = 0 if last_trade < 0 else bitlen(now - last_trade) + 1
        clock[i, 6] = 0 if last_mid < 0 else bitlen(now - last_mid) + 1
        clock[i, 7] = _fill(volbar, thr[0])
        clock[i, 8] = _fill(dolbar, thr[1])
        clock[i, 9] = 1 + min(max(int(np.floor(8.5 + 8.0 * theta / thr[2])), 0), 16)
        for j in range(3):
            clock[i, 10 + 2 * j] = mode[j]
            clock[i, 11 + 2 * j] = lc1(abs(mid2 - ext[j])) if mode[j] > 0 else 0
        # ---- message i happens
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
        if t == T_E or t == T_C:
            sh = size[i]
            dl = sh * price[i] // 10000
            tr_ts[nt] = ts[i]
            tr_sh[nt] = sh
            tr_dl[nt] = dl
            nt += 1
            sh1 += sh
            sh60 += sh
            dl1 += dl
            dl60 += dl
            last_trade = ts[i]
            cumvol += sh
            volbar += sh
            while volbar >= thr[0]:
                volbar -= thr[0]
                bars[0] += 1
            dolbar += dl
            while dolbar >= thr[1]:
                dolbar -= thr[1]
                bars[1] += 1
            theta += sh if side[i] == 1 else -sh     # resting ask hit = a buy
            if abs(theta) >= thr[2]:
                theta = 0.0
                bars[2] += 1
        bb = best_price(b, 0)
        ba = best_price(b, 1)
        if bb > 0 and ba > 0:
            m = bb // TICK + ba // TICK
            if m != mid2:
                mid2 = m
                last_mid = ts[i]
                for j in range(3):
                    d2 = 2 * DC_TICKS[j]             # the threshold in half ticks
                    if mode[j] == 0:
                        mode[j] = 1
                        ext[j] = m
                    elif mode[j] == 1:
                        if m > ext[j]:
                            ext[j] = m
                        elif m <= ext[j] - d2:
                            mode[j] = 2
                            ext[j] = m
                    else:
                        if m < ext[j]:
                            ext[j] = m
                        elif m >= ext[j] + d2:
                            mode[j] = 1
                            ext[j] = m
        pos[i, 0] = ts[i] / 1e9
        pos[i, 1] = cumvol / thr[0]
    return -1


@hot
def imbalance_bars(signed, thr):
    """Number of imbalance bars a day's signed trades close at threshold thr."""
    theta = 0.0
    k = 0
    for v in signed:
        theta += v
        if abs(theta) >= thr:
            theta = 0.0
            k += 1
    return k


def trades_of(stream):
    """(signed shares, dollars) of a symbol-day's trades."""
    tr = (stream["type"] == T_E) | (stream["type"] == T_C)
    sh = stream["size"][tr].astype(np.int64)
    dl = sh * stream["price"][tr] // 10000
    return np.where(stream["side"][tr] == 1, sh, -sh).astype(np.float64), dl


def thresholds_one(sym):
    days = [trades_of(load_stream(sym, d)) for d in data.TRAIN_DATES]       # train days only
    shares = float(np.mean([np.abs(s).sum() for s, _ in days]))
    dollars = float(np.mean([d.sum() for _, d in days]))
    lo, hi = 1.0, shares                                                   # bisect the imbalance threshold
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if np.mean([imbalance_bars(s, mid) for s, _ in days]) >= BARS_PER_DAY:
            lo = mid
        else:
            hi = mid
    return sym, {"volume": shares / BARS_PER_DAY, "dollar": dollars / BARS_PER_DAY, "imbalance": lo,
                 "train_shares_per_day": shares, "train_dollars_per_day": dollars,
                 "train_imbalance_bars_per_day": float(np.mean([imbalance_bars(s, lo) for s, _ in days]))}


def load_thresholds():
    import json
    return json.loads(THRESHOLDS.read_text())["per_symbol"]


def clock_arrays(stream, thr):
    """(clock uint8 (n, 16), pos float64 (n, 2), bars closed) for a stream; thr = one symbol's entry."""
    n = len(stream["ts"])
    clock = np.zeros((n, N_CLOCK), np.uint8)
    pos = np.zeros((n, 2), np.float64)
    bars = np.zeros(3, np.int64)
    t = np.array([thr["volume"], thr["dollar"], thr["imbalance"]], np.float64)
    bad = clock_kernel(stream["ts"], stream["type"], stream["side"], stream["price"], stream["size"],
                       stream["order_id"], stream["old_order_id"], t, clock, pos, bars)
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be applied to the book")
    return clock, pos, bars


def build_one(args):
    sym, date = args
    out = CLOCK_DIR / sym / date
    clock, pos, bars = clock_arrays(load_stream(sym, date), load_thresholds()[sym])
    out.mkdir(parents=True, exist_ok=True)
    for name, a in (("clock", clock), ("pos", pos)):
        np.save(out / f"{name}.tmp.npy", a)
        (out / f"{name}.tmp.npy").rename(out / f"{name}.npy")
    return sym, date, len(clock), bars.tolist()


def load_clock(sym, date, mmap=True):
    d = CLOCK_DIR / sym / date
    return {k: np.load(d / f"{k}.npy", mmap_mode="r" if mmap else None) for k in ("clock", "pos")}


if __name__ == "__main__":
    if sys.argv[1] == "thresholds":
        with ProcessPoolExecutor(4) as ex:
            per = dict(ex.map(thresholds_one, data.PANEL))
        write_json(THRESHOLDS, {"bars_per_train_day": BARS_PER_DAY, "fitted_on": list(data.TRAIN_DATES), "per_symbol": per})
        for s, v in per.items():
            print(s, {k: round(x, 1) for k, x in v.items()})
    else:
        workers = min(int(sys.argv[2]), 4)
        rows = []
        with ProcessPoolExecutor(workers) as ex:
            for sym, date, n, bars in ex.map(build_one, PAIRS96):
                rows.append({"symbol": sym, "date": date, "n": n, "bars_volume_dollar_imbalance": bars})
                print(sym, date, n, bars, flush=True)
        write_json(RUNS / "clock_build.json", {"rows": rows})
