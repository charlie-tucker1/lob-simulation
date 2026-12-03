"""lobzip.budget: where the bits go.

Shared definitions for the per-field bit budget (experiment 01_where_the_bits_go):

    GROUPS        the eight field groups every phase-2 experiment reports, in the fixed order
    CLASSES       the five event classes
    columns.py    the byte representations handed to gzip, xz, zstd, ... (rows, columns, deltas,
                  book-relative canonical columns) and the inverse of the canonical one
    kt.py         adaptive-count (Krichevsky-Trofimov) probability cells and the binary codes
                  built on them; prequential codelengths of whole arrays
    ladder.py     the entropy ladder: one online model with five context "rungs", written once
                  and run as cost-only pass, real encoder or real decoder

The field groups (the contract shared by the phase-2 experiments):

    time    dt, the gap to the previous message of the symbol
    type    the message type
    side    the side of a NEW order (A, F)
    price   the price of A, F, the new price of U, the execution price of C (with the sub-cent part)
    size    every share count
    ref     everything that says WHICH resting order a D, X, E, C or U refers to: its side,
            its level, its place in the queue
    misc    mpid (F) and printable (C)
    id      new order ids (Track A only; zero in Track B)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

GROUPS = ("time", "type", "side", "price", "size", "ref", "misc", "id")
G_TIME, G_TYPE, G_SIDE, G_PRICE, G_SIZE, G_REF, G_MISC, G_ID = range(8)

CLASSES = ("add", "delete", "cancel", "exec", "replace")
# stream type code (A F D X E C U) -> event class
CLASS_OF_TYPE = np.array([0, 0, 1, 2, 3, 3, 4], dtype=np.int64)

# Bytes of each native ITCH message that the benchmark codes (BENCHMARK.md section 6, second
# row): the message minus stock locate, tracking number, stock symbol and match number.
CODED_FIELD_BYTES = np.array([24, 28, 15, 19, 19, 24, 31], dtype=np.int64)

RTH_START = 34_200 * 10**9      # 09:30:00 in ns since midnight
RTH_END = 57_600 * 10**9        # 16:00:00


def regular_session(ts) -> np.ndarray:
    """True for messages stamped 09:30:00 <= ts < 16:00:00."""
    return (ts >= RTH_START) & (ts < RTH_END)


def touch_changed(stream) -> np.ndarray:
    """True for the messages that change the best bid or the best ask PRICE.

    The book before message i+1 is the book after message i, so one pass of book_features is
    enough. After the last message the book is whatever is left (empty on all panel days)."""
    from .. import book

    best = book.book_features(stream, K=1)["best"]
    after = np.zeros_like(best)
    after[:-1] = best[1:]
    last = book.replay(stream)
    after[-1] = (book.best_bid(last), book.best_ask(last))
    return (after != best).any(axis=1)


def guard_cache(py_file: str, deps) -> None:
    """Delete the numba cache of `py_file` when one of the files in `deps` has changed.

    numba's on-disk cache only looks at the file a function is defined in. lobzip._jit adds a
    hash of lobzip/*.py to that, which covers the top-level modules but not this subpackage.
    ladder.py calls the functions of kt.py, so it calls this at import with deps=[kt.py]."""
    me = Path(py_file).resolve()
    h = hashlib.sha256()
    for d in deps:
        h.update(Path(d).read_bytes())
    stamp = me.parent / "__pycache__" / (me.stem + ".deps")
    if stamp.exists() and stamp.read_text() == h.hexdigest():
        return
    stamp.parent.mkdir(exist_ok=True)
    for f in stamp.parent.glob(me.stem + ".*.nb[ci]"):
        f.unlink(missing_ok=True)
    stamp.write_text(h.hexdigest())
