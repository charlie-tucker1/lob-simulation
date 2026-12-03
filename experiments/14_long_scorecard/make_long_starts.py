# Author: Claude Code, 2026-12-01
"""The starting points of the long-rollout scorecard: starts_long.json.

    ./.venv/bin/python experiments/14_long_scorecard/make_long_starts.py

Reads the validation-day pack of the 17 scorecard stocks (data/sim12/cloud/streams_2019-12-30.pack;
the validation day 2019-12-30 only) and writes experiments/14_long_scorecard/starts_long.json.

The rule, per stock (everything is counted in stream MESSAGES; a replace is one message, two rows):
  span      the messages with a time in [09:45, 15:45), from message HISTORY + 1 on at the earliest, so
            that every start has HISTORY = 4,096 real messages before it (half of the longest window, 8,192)
  main      n = min(CAP, messages // 8,800) starts, start k at message k * (messages // n) of the span.
            8,800 = 8,000 (deepest depth of the main set) + 400 (the scored block) + 400 (the second real
            sample behind it, the floor). Starts are at least 8,800 messages apart: no real message is
            used by two starts.
  deep      the starts with an even k that have 16,800 real messages after them inside the span
            (16,000 + 400 + 400); they are at least 17,600 apart.
  A stock is in the main set with at least MIN_WINDOWS = 20 starts, and in the deep set with at
  least 20 deep starts. The sets are fixed here, once, for every model and every depth.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from lobzip.scale import wide

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATE = "2019-12-30"                                   # the validation day; no other day is read
PACK_DIR = ROOT / "data" / "sim12" / "cloud"
SYMBOLS = "INTC CSCO MSFT AAPL AMZN BKNG SPY QQQ SIRI NIO TLT C ROKU ADBE COG PTON VIAC".split()
T_LO, T_HI = 35_100 * 10**9, 56_700 * 10**9           # 09:45 to 15:45, as the 400-message scorecard
BLOCK = 400                                           # rows of a scored block
HISTORY = 4096
CAP, MIN_WINDOWS = 100, 20
DEPTHS_MAIN = [0, 2000, 4000, 8000]
DEPTHS_DEEP = [0, 2000, 4000, 8000, 12000, 16000]
SPAN_MAIN = DEPTHS_MAIN[-1] + 2 * BLOCK
SPAN_DEEP = DEPTHS_DEEP[-1] + 2 * BLOCK


def plan(ts):
    lo = max(int(np.searchsorted(ts, T_LO)), HISTORY + 1)
    hi = int(np.searchsorted(ts, T_HI))
    m = hi - lo
    n = min(CAP, m // SPAN_MAIN)
    if n < 1:
        return lo, hi, 0, 0, []
    stride = m // n
    wins = []
    for k in range(n):
        g0 = lo + k * stride
        wins.append({"real_id": k + 1, "g0": g0, "t0_ns": int(ts[g0 - 1]), "deep": bool(k % 2 == 0 and g0 + SPAN_DEEP <= hi)})
    return lo, hi, n, stride, wins


if __name__ == "__main__":
    pack = wide.Pack(DATE, PACK_DIR)
    out = {"date": DATE, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "make_long_starts.py",
           "pack_sha256": pack.index["pack_sha256"], "block_rows": BLOCK, "history_messages": HISTORY,
           "cap_per_stock": CAP, "min_windows": MIN_WINDOWS,
           "rule": "span = messages in [09:45, 15:45) from message 4,097 on; n = min(100, span // 8,800) starts, start k at "
                   "message k * (span // n); deep = even k with 16,800 messages left in the span; a stock needs 20 starts "
                   "(main set) or 20 deep starts (deep set)",
           "sets": {"main": {"depths": DEPTHS_MAIN, "messages_per_rollout": DEPTHS_MAIN[-1] + BLOCK, "real_messages_needed": SPAN_MAIN, "symbols": {}},
                    "deep": {"depths": DEPTHS_DEEP, "messages_per_rollout": DEPTHS_DEEP[-1] + BLOCK, "real_messages_needed": SPAN_DEEP, "symbols": {}}},
           "excluded": {}, "symbols": {}}
    for s in SYMBOLS:
        ts = pack.read(s)["ts"]
        lo, hi, n, stride, wins = plan(ts)
        n_deep = sum(w["deep"] for w in wins)
        if n < MIN_WINDOWS:
            out["excluded"][s] = {"possible_starts": n, "messages_in_span": hi - lo}
            continue
        if n_deep < MIN_WINDOWS:
            for w in wins:
                w["deep"] = False
            n_deep = 0
        out["symbols"][s] = {"stream_messages": int(len(ts)), "span_first_message": lo, "span_end_message": hi, "messages_in_span": hi - lo,
                             "n_windows": n, "n_deep": n_deep, "stride_messages": stride, "windows": wins}
        out["sets"]["main"]["symbols"][s] = n
        if n_deep:
            out["sets"]["deep"]["symbols"][s] = n_deep
        print(f"{s:5s} span {hi - lo:8d} messages  starts {n:3d} (stride {stride})  deep {n_deep:3d}")
    for k, v in out["sets"].items():
        v["n_symbols"], v["n_windows"] = len(v["symbols"]), sum(v["symbols"].values())
        print(f"{k}: {v['n_symbols']} stocks, {v['n_windows']} starts, depths {v['depths']}")
    print("excluded:", out["excluded"])
    (HERE / "starts_long.json").write_text(json.dumps(out))
