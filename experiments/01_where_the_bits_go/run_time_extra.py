"""Item 4, two additions: the zero-gap flag on its own, and the shape of the shortest gaps.

    .venv/bin/python experiments/01_where_the_bits_go/run_time_extra.py [workers]

Development days only (24 symbols on the validation day, INTC on the three train days);
writes time_extra_dev.json. Added after the ladder was frozen, so it does not touch
lobzip/budget/ladder.py: the ladder codes "zero gap" as symbol 0 of its octave tree and never
prices the flag separately.

1. The flag and the octave as two separate decisions, each a prequential codelength with the
   count cells of lobzip/budget/kt.py:
       flag    1 bit: is the gap zero                      (one cell per context)
       octave  floor(log2(gap)) of a positive gap, 0..63    (one 6-bit tree per context)
   under four contexts: none; the message type; (type, previous type, class of the previous
   gap), which is about what ladder rung 2 uses; and the same plus one bit the ladder does not
   use, "the previous message moved the best bid or ask". "joint" is the ladder's own layout,
   one tree over 0 = zero gap, k + 1 = octave k, for comparison.
   The gap is coded AFTER the type here, as in the ladder.
2. Gaps below 4096 ns, counted at 1 ns: the smallest positive gap, where the mass sits, the
   last decimal digit of the gap, and which pairs of message types share a timestamp.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from lobzip import data  # noqa: E402
from lobzip.budget import touch_changed  # noqa: E402
from lobzip.budget.kt import combine, plugin_entropy, tree_cost  # noqa: E402

LIMITS = {"kt": 0, "fast": 256}          # 256 is the ladder's forgetting limit for time
FINE = 4096                              # gaps below this many ns are counted one by one


def floor_log2(x):
    """floor(log2(x)) for positive integers (exact, no floating point)."""
    x = np.asarray(x, dtype=np.int64)
    out = np.zeros(x.shape, np.int64)
    for shift in (32, 16, 8, 4, 2, 1):
        big = (x >> shift) > 0
        out += np.where(big, shift, 0)
        x = np.where(big, x >> shift, x)
    return out


def gap_class(dt, k):
    """The 8 classes of lobzip.budget.ladder._dt_class: zero, then octave bands."""
    cls = 1 + np.searchsorted([10, 14, 17], k, side="right") + np.searchsorted([20, 24, 30], k, side="right")
    return np.where(dt > 0, cls, 0)


def one(job):
    symbol, date = job
    s = data.load_stream(symbol, date)
    ts, typ = s["ts"], s["type"].astype(np.int64)
    n = len(ts)
    dt = np.diff(ts, prepend=np.int64(0))                     # first entry: ns since midnight, as in canon["dt"]
    pos = dt > 0
    k = floor_log2(np.maximum(dt, 1))
    flag = (~pos).astype(np.int64)
    joint = np.where(pos, k + 1, 0)
    t1 = np.r_[7, typ[:-1]]
    dc1 = np.r_[0, gap_class(dt, k)[:-1]]
    moved1 = np.r_[0, touch_changed(s)[:-1].astype(np.int64)]     # did the previous message move the touch
    contexts = {"none": np.zeros(n, np.int64), "type": typ, "type+prev_type+prev_gap_class": combine(typ, t1, dc1),
                "type+prev_type+prev_gap_class+prev_moved_touch": combine(typ, t1, dc1, moved1)}
    res = {"symbol": symbol, "date": date, "n": n, "split": {}}
    for cname, ctx in contexts.items():
        res["split"][cname] = {"plugin_flag_bits": n * plugin_entropy(flag, ctx),
                               "plugin_octave_bits": int(pos.sum()) * plugin_entropy(k[pos], ctx[pos])}
        for lname, limit in LIMITS.items():
            res["split"][cname][lname] = {
                "flag_bits": float(tree_cost(flag, ctx, nbits=1, limit=limit).sum()),
                "octave_bits": float(tree_cost(k[pos], ctx[pos], nbits=6, limit=limit).sum()),
                "joint_bits": float(tree_cost(joint, ctx, nbits=6, limit=limit).sum())}
    # ---- the shortest gaps (the first "gap" is the time since midnight and is left out)
    g = dt[1:]
    fine = np.bincount(g[g < FINE], minlength=FINE)
    z = np.flatnonzero(g == 0)                                # g[j] is the gap before message j + 1
    pairs = np.bincount(typ[z] * 7 + typ[z + 1], minlength=49)
    sub_us = g[(g > 0) & (g < 1000)]
    res["short"] = {"gaps": n - 1, "zero": int((g == 0).sum()), "min_positive_ns": int(g[g > 0].min()),
                    "below_1us": int(len(sub_us)), "below_128ns": int(((g > 0) & (g < 128)).sum()),
                    "last_digit_below_1us": np.bincount(sub_us % 10, minlength=10).tolist(),
                    "last_digit_all_positive": np.bincount(g[g > 0] % 10, minlength=10).tolist(),
                    "zero_gap_pairs": pairs.tolist()}
    return res, fine


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(sym, data.VAL_DATE) for sym in data.PANEL] + [("INTC", d) for d in data.TRAIN_DATES]
    t0 = time.time()
    one(("SIRI", data.TRAIN_DATES[0]))                        # compile before forking
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(one, jobs))
    val = [(r, f) for r, f in results if r["date"] == data.VAL_DATE]
    fine = np.sum([f for _, f in val], axis=0)
    out = {"wall_seconds": round(time.time() - t0, 1), "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "limits": LIMITS, "rows": [r for r, _ in results],
           "panel_val_fine_gap_hist_1ns": fine.tolist()}
    (HERE / "time_extra_dev.json").write_text(json.dumps(out))
    print(f"time extra: {len(results)} symbol-days, {out['wall_seconds']} s wall")


if __name__ == "__main__":
    main()
