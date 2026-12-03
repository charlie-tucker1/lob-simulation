# Author: Claude Code, 2026-12-01
"""Long starts on the TRAIN day 2019-10-30 for choosing clock-controller settings: starts_train.json.

    ./.venv/bin/python experiments/14_long_scorecard/make_train_starts.py

The rule of make_long_starts.py (starts_long.json), applied to the train-day pack of the fit bundle
(data/sim12/cloud/streams_2019-10-30.pack: INTC, AAPL, AMZN, SPY). No validation-day file is read here, and
nothing of this file is used for a score: cloud_sample_clock.py --tune reads it, and refuses any other day.
"""
from __future__ import annotations

import json
import time

from lobzip.scale import wide

import make_long_starts as M

DATE = "2019-10-30"

if __name__ == "__main__":
    pack = wide.Pack(DATE, M.PACK_DIR)
    out = {"date": DATE, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "make_train_starts.py", "pack_sha256": pack.index["pack_sha256"],
           "rule": "as starts_long.json: span = messages in [09:45, 15:45) from message 4,097 on; n = min(100, span // 8,800) starts, "
                   "start k at message k * (span // n)", "symbols": {}}
    for s in pack.symbols:
        ts = pack.read(s)["ts"]
        lo, hi, n, stride, wins = M.plan(ts)
        out["symbols"][s] = {"stream_messages": int(len(ts)), "span_first_message": lo, "span_end_message": hi, "n_windows": n,
                             "stride_messages": stride, "windows": wins}
        print(f"{s:5s} span {hi - lo:8d} messages  starts {n:3d} (stride {stride})")
    (M.HERE / "starts_train.json").write_text(json.dumps(out))
