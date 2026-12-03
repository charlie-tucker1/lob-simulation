"""The entropy ladder on every symbol-day of a scope, and the real rung-4 codec.

    .venv/bin/python experiments/01_where_the_bits_go/run_ladder.py dev  [workers]
    .venv/bin/python experiments/01_where_the_bits_go/run_ladder.py test [workers]

dev  = all 24 symbols on the validation day + INTC on the three train days.
test = all 24 symbols on the test day (run once, with the design frozen).

Per symbol-day, written to ladder_<scope>.json:
  - for both count settings ("kt": never forget; "fast": forgetting limit 64, and 256 for type
    and time) and every rung 0..4: total bits per field group, for all messages, for the
    regular session, per event class and for the messages that move the best bid or ask
  - the split of the time bits (octave / adaptive mantissa / raw mantissa) and, for "kt",
    the plug-in entropies of the same decisions (not codelengths)
  - "ladder4" = rung 4 with the "fast" counts as a REAL file: bytes, exact decode (Track B
    and Track A), and that its ideal codelength matches the file
  - the same model on timestamps truncated to 1 microsecond and 1 millisecond (LOSSY)
and the per-message codelengths data/codelengths/ladder4/<SYMBOL>/<date>.npy (Track B; the id
column is 0) and data/codelengths/ladder4A/... (Track A: the same plus the id bits).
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

from lobzip import book, data  # noqa: E402
from lobzip.budget import CLASS_OF_TYPE, CLASSES, GROUPS, ladder, regular_session  # noqa: E402

CONFIGS = {"kt": (0, 0), "fast": (64, 256)}      # name -> (limit, limit for type and time)
BEST = ("fast", 4)                               # "ladder4"
CODELENGTHS = ROOT / "data/codelengths"


def sums(bits, masks):
    """Total bits per field group under each mask."""
    return {name: bits[m].sum(0, dtype=np.float64).tolist() for name, m in masks.items()}


def one(job):
    symbol, date = job
    t0 = time.time()
    s = data.load_stream(symbol, date)
    c = book.encode_canonical(s)
    n = len(s["ts"])
    rth = regular_session(s["ts"])
    cls = CLASS_OF_TYPE[s["type"]]
    res = {"symbol": symbol, "date": date, "n": n, "ladder": {}}
    masks = None
    for name, (limit, limit_t) in CONFIGS.items():
        res["ladder"][name] = {}
        for rung in ladder.RUNGS:
            det = {}
            bits, chg = ladder.cost(s, rung, "B", limit, limit_t, canon=c, details=det)
            if masks is None:
                touch = chg.astype(bool)
                masks = {"all": np.ones(n, bool), "rth": rth, "touch": touch, "touch_rth": touch & rth}
                masks.update({f"class_{k}": cls == i for i, k in enumerate(CLASSES)})
                res["counts"] = {k: int(m.sum()) for k, m in masks.items()}
            rec = sums(bits, masks)
            rec["time_parts"] = det["time_parts_bits"]
            if limit == 0:
                rec["plugin"] = det["plugin_bits"]
            res["ladder"][name][str(rung)] = rec
            if (name, rung) == BEST:
                best_bits = bits
    # ---- ladder4 as a real codec, both tracks
    limit, limit_t = CONFIGS[BEST[0]]
    real = {}
    for track in "BA":
        blob, bits, _ = ladder.compress(s, BEST[1], track, limit, limit_t, canon=c, return_bits=True)
        back = ladder.decompress(blob, track, limit, limit_t)
        want = book.relabel_ids(s) if track == "B" else s
        real[track] = {"bytes": len(blob), "ideal_bytes": float(bits.sum(dtype=np.float64) / 8),
                       "decoded_exactly": bool(book.streams_equal(want, back)),
                       "group_bits": bits.sum(0, dtype=np.float64).tolist()}
        if track == "B":
            real[track]["same_as_cost_pass"] = bool(np.array_equal(bits, best_bits))
        out = CODELENGTHS / ("ladder4" if track == "B" else "ladder4A") / symbol
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / f"{date}.npy", bits)
    res["ladder4"] = real
    # ---- LOSSY: the same model on truncated timestamps
    res["lossy"] = {}
    for label, unit in (("1us", 1_000), ("1ms", 1_000_000)):
        s2 = dict(s)
        s2["ts"] = s["ts"] // unit
        bits, _ = ladder.cost(s2, BEST[1], "B", limit, limit_t, unit=unit)
        res["lossy"][label] = {"all": bits.sum(0, dtype=np.float64).tolist(),
                               "rth": bits[rth].sum(0, dtype=np.float64).tolist()}
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    scope = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    if scope == "dev":
        jobs = [(sym, data.VAL_DATE) for sym in data.PANEL] + [("INTC", d) for d in data.TRAIN_DATES]
    elif scope == "test":
        jobs = [(sym, data.TEST_DATE) for sym in data.PANEL]
    else:
        raise SystemExit("scope must be dev or test")
    t0 = time.time()
    one(("SIRI", data.VAL_DATE if scope == "dev" else data.TRAIN_DATES[0]))   # compile before forking
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, jobs))
    out = {"scope": scope, "groups": GROUPS, "classes": CLASSES, "configs": CONFIGS, "best": BEST,
           "wall_seconds": round(time.time() - t0, 1), "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rows": rows}
    (HERE / f"ladder_{scope}.json").write_text(json.dumps(out))
    bad = [(r["symbol"], r["date"]) for r in rows
           if not (r["ladder4"]["B"]["decoded_exactly"] and r["ladder4"]["A"]["decoded_exactly"])]
    n = sum(r["n"] for r in rows if r["date"] != data.TRAIN_DATES[0] or scope != "dev")
    print(f"{scope}: {len(rows)} symbol-days, {out['wall_seconds']} s wall, not decoded exactly: {bad}")
    for d in sorted({r["date"] for r in rows}):
        rr = [r for r in rows if r["date"] == d]
        nn = sum(r["n"] for r in rr)
        print(d, len(rr), "symbols", nn, "messages; ladder4 Track B",
              round(8 * sum(r["ladder4"]["B"]["bytes"] for r in rr) / nn, 4), "bpm (real bytes); Track A",
              round(8 * sum(r["ladder4"]["A"]["bytes"] for r in rr) / nn, 4))


if __name__ == "__main__":
    main()
