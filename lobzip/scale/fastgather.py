"""Copy training windows out of a big (memory-mapped) array with a few threads and no
interpreter lock.

    g = Gatherer(threads=8)
    out = g(src, idx)              out[w, j] = src[idx[w, j]]   (src 2-D, idx an index matrix)
    g.close()

Why. A training batch is some hundred windows at random places of a pool that may be far
larger than main memory. Every window then costs a handful of page faults, and a fault on a
page that is not in memory waits for the disk. `src[idx]` in the training thread does them one
after the other: the disk sees one request at a time and the training loop stands still while
it waits. Here the batch is cut into `threads` pieces and each piece is copied by its own
thread with a compiled loop that does not hold the interpreter lock, so the disk gets several
requests at once and the main thread keeps feeding the GPU.

Measured on the laptop (2026-11-19, experiments/08_scale_up/runs/loader_rates.json): with the
pool's pages dropped from the page cache the threads fetch about three times the messages per
second of one thread; with every page already mapped a single thread is the fastest way and
the threads cost little. (A first version used numba's `prange`; starting its thread team for
every array of every batch cost more than the copy itself.)

The result is the array `src[idx]` would give (tests/test_scale_up.py).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def _take_windows(src, start, out):
    """out[w] = src[start[w] : start[w] + length]: one block copy per window."""
    length = out.shape[1]
    for w in range(start.shape[0]):
        out[w] = src[start[w]:start[w] + length]


@njit(nogil=True, cache=True)
def _take_rows(src, idx, out):
    """out[w, j] = src[idx[w, j]] for any index matrix."""
    for w in range(idx.shape[0]):
        for j in range(idx.shape[1]):
            out[w, j] = src[idx[w, j]]


class Gatherer:
    def __init__(self, threads: int = 8):
        self.threads = max(int(threads), 1)
        self.pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None

    def __call__(self, src, idx):
        idx = np.ascontiguousarray(idx, np.int64)
        out = np.empty(idx.shape + (src.shape[1],), src.dtype)
        # training windows are runs of consecutive rows: copy each as one block
        runs = idx.shape[1] > 1 and bool((idx[:, 1:] - idx[:, :-1] == 1).all())
        start = np.ascontiguousarray(idx[:, 0])

        def piece(k):
            lo, hi = cuts[k], cuts[k + 1]
            if runs:
                _take_windows(src, start[lo:hi], out[lo:hi])
            else:
                _take_rows(src, idx[lo:hi], out[lo:hi])

        n = min(self.threads, len(idx))
        cuts = [len(idx) * k // max(n, 1) for k in range(n + 1)]
        if self.pool is None or n < 2:
            cuts = [0, len(idx)]
            piece(0)
        else:
            list(self.pool.map(piece, range(n)))
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None


def gather_rows(src, idx, threads: int = 1):
    """src[idx] as a new array, copied by `threads` threads (a one-off Gatherer)."""
    g = Gatherer(threads)
    try:
        return g(src, idx)
    finally:
        g.close()
