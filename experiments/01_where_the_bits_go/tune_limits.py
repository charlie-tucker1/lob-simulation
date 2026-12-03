"""How the forgetting limits of "ladder4" were chosen: a sweep on six TRAIN symbol-days.

    .venv/bin/python experiments/01_where_the_bits_go/tune_limits.py [workers]

A count cell halves both of its counts once it has seen more than `limit` bits (kt.py), so a
small limit follows a drifting source and limit 0 never forgets. The ladder has two limits:
one for the type and the time gap, one for every other field. This script costs rung 4 on six
symbol-days of the three train days under a few settings and writes tuning_train.json. The
validation and test days are not read. The setting (64, 256) was picked from the same sweep
when the ladder was built; this script re-runs it so that the numbers are on disk.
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
from lobzip.budget import GROUPS, ladder  # noqa: E402

DAYS = [("INTC", "2019-07-30"), ("AMZN", "2019-08-30"), ("SIRI", "2019-10-30"), ("SPY", "2019-08-30"),
        ("TSLA", "2019-07-30"), ("BAC", "2019-10-30")]
# (limit for side, price, size, ref, misc; limit for type and time)
SETTINGS = [(0, 0), (8192, 8192), (1024, 1024), (400, 400), (150, 150), (64, 64), (24, 24),
            (64, 256), (64, 512), (96, 256), (48, 512)]


def one(job):
    symbol, date = job
    assert date in data.TRAIN_DATES
    s = data.load_stream(symbol, date)
    out = {}
    for limit, limit_t in SETTINGS:
        bits, _ = ladder.cost(s, 4, "B", limit, limit_t)
        out[f"{limit},{limit_t}"] = bits.sum(0, dtype=np.float64).tolist()
    return symbol, date, len(s["ts"]), out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    t0 = time.time()
    one(("SIRI", "2019-10-30"))                             # compile before forking
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, DAYS))
    n = sum(r[2] for r in rows)
    pooled = {}
    for limit, limit_t in SETTINGS:
        key = f"{limit},{limit_t}"
        bits = np.sum([r[3][key] for r in rows], axis=0) / n
        pooled[key] = {"limit": limit, "limit_type_and_time": limit_t, "total": float(bits.sum()),
                       "bpm": dict(zip(GROUPS, bits.tolist()))}
    out = {"symbol_days": [list(d) for d in DAYS], "messages": n, "rung": 4, "track": "B",
           "accounting": "ideal codelength, cold", "pooled": pooled,
           "per_symbol_day_total": {f"{r[0]} {r[1]}": {k: sum(v) / r[2] for k, v in r[3].items()} for r in rows},
           "wall_seconds": round(time.time() - t0, 1), "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (HERE / "tuning_train.json").write_text(json.dumps(out, indent=1))
    for key, v in pooled.items():
        print(f"limits ({key:>9}): {v['total']:.3f} bpm")


if __name__ == "__main__":
    main()
