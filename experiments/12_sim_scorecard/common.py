# Author: Claude Code, 2026-12-01
"""Paths and small helpers shared by the scripts of experiment 12 (the simulation scorecard)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data" / "sim12"                      # every output of this experiment
SYMBOL, DATE = "INTC", "2019-12-30"                # the validation day; the test day is never read
LOBFID = Path(os.environ.get("LOBFID", ROOT / "first_version"))  # the first version (LOB-Bench wrapper, INTC windows); READ-ONLY
SEGMENTS = LOBFID / "data" / "segments" / DATE
SEG_MANIFEST = LOBFID / "data" / "manifests" / f"segments-{DATE}.json"
N_CONTEXT_ROWS, N_ROWS = 100, 400                  # rows of a window: real context, then generated
T_LO, T_HI = 35_100 * 10**9, 56_700 * 10**9        # 09:45 to 15:45, the part of the day the windows come from
STREAM_KEYS = ("ts", "type", "side", "price", "size", "remaining", "printable", "order_id",
               "old_order_id", "mpid")


def load_starts():
    return json.loads((HERE / "starts.json").read_text())


def real_stream():
    """The validation day's INTC stream with order ids renumbered 1, 2, 3, ... in order of
    appearance (the numbering the models and the stream indices of starts.json use; the indices
    are the same in the original numbering)."""
    from lobzip import book, data
    return book.relabel_ids(data.load_stream(SYMBOL, DATE))


def seg_file(part, kind, real_id):
    return SEGMENTS / part / f"{SYMBOL}_{DATE}_{kind}_real_id_{int(real_id):05d}.csv"


def write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def update_results(key, value, name=None):
    """results.json holds every reported number. update_results(key, value) sets one top-level
    key; update_results(section, value, name) sets results[section][name]. A lock file keeps two
    scripts that finish together from losing each other's entry."""
    import fcntl
    path = HERE / "results.json"
    with open(HERE / ".results.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        res = json.loads(path.read_text()) if path.exists() else {}
        if name is None:
            res[key] = value
        else:
            res.setdefault(key, {})[name] = value
        write_json(path, res)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ----------------------------------------------------------------------------- more symbols
# Added 2026-12-01 08:00 (the scorecard beyond INTC). INTC keeps every path and every key of
# results.json it had: its windows are starts.json, its real rows are the first_version segment
# files, its outputs are data/sim12/{gen,scores,bench}/<label>. Any other symbol SYM has
#   starts/SYM.json                         its windows (make_starts.py --symbols SYM)
#   data/sim12/sym/SYM/ref/{cond,real}/     its real rows, written by this experiment's converter
#   data/sim12/sym/SYM/{gen,scores,bench}/<label>/
#   results.json: by_symbol.SYM.{windows,scores.<label>,samples.<label>}
PACK_DIR = OUT / "packs"                           # streams of symbols outside the panel (make_pack.py)


def sym_root(symbol):
    return OUT if symbol == SYMBOL else OUT / "sym" / symbol


def starts_path(symbol):
    return HERE / "starts.json" if symbol == SYMBOL else HERE / "starts" / f"{symbol}.json"


def load_starts_of(symbol):
    return json.loads(starts_path(symbol).read_text())


def raw_stream_of(symbol):
    """The validation day's stream of any symbol, original order ids: a panel symbol from the
    stream cache, any other from this experiment's pack of the raw day file."""
    from lobzip import data
    if symbol in data.PANEL:
        return data.load_stream(symbol, DATE)
    from lobzip.scale import wide
    return wide.Pack(DATE, PACK_DIR).read(symbol)


def real_stream_of(symbol):
    """The same with order ids renumbered 1, 2, 3, ... (what the models and the stream indices use)."""
    from lobzip import book
    return book.relabel_ids(raw_stream_of(symbol))


def ref_file(symbol, part, kind, real_id):
    """The real rows of a window: part 'cond' (100 context rows) or 'real' (the 400 that followed)."""
    if symbol == SYMBOL:
        return seg_file(part, kind, real_id)
    return sym_root(symbol) / "ref" / part / f"{symbol}_{DATE}_{kind}_real_id_{int(real_id):05d}.csv"


def update_results_at(keys, value):
    """results[keys[0]][keys[1]]... = value, under the same lock as update_results."""
    import fcntl
    path = HERE / "results.json"
    with open(HERE / ".results.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        res = json.loads(path.read_text()) if path.exists() else {}
        d = res
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
        write_json(path, res)
