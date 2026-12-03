"""lobzip-cm: the Python side of the context-mixing codec.

    from lobzip import cm, data
    s = data.load_stream("INTC", "2019-12-30")
    blob = cm.compress(s, track="B")                 # bytes; nothing else is needed to decode
    out = cm.decompress(blob, track="B")             # equals book.relabel_ids(s)

File format (11 bytes of header, counted in every size reported):
    b"LC"            magic
    1 byte           bit 0: track (0 = B, 1 = A); bits 1-7: format version
    4 bytes          number of messages (little endian)
    4 bytes          CRC-32 of the decoded stream's ten columns
    rest             the arithmetic code

Three accountings:
    cold     compress(stream, track): the model starts empty and learns while coding.
    primed   compress(stream, track, primed_state=st): encoder and decoder both start from the
             learned tables in `st` (built by prime()); `st` itself is not changed.
A State holds everything: the learned tables (T, W), the book and the message history. It can
be copied, saved and loaded, which is all the generation API needs.
"""
from __future__ import annotations

import zlib

import numpy as np

from lobzip import book, data
from . import mix, model
from .mix import (P_ADAPT, P_APMMIX, P_APMRATE, P_CONF, P_DIAG, P_GEN, P_HITS, P_LADDER, P_LIMIT, P_LR,
                  P_LR2, P_LRBOOST, P_MANT, P_MODE, P_NAPM, P_NOMIX, P_NSEL, P_PTR, P_TBITS, P_TRACK)

MAGIC = b"LC"
VERSION = 1
HEADER = 11

# The frozen design. Every entry can be overridden through `params` (ablations, ladder).
DEFAULTS = {
    "tbits": 22,        # log2 buckets of the hashed cell table (16 cells of 4 bytes per bucket)
    "lr": 600,          # mixer learning rate x 65536
    "lr2": 100,         # final-mixer learning rate x 65536
    "lrboost": 16,      # a fresh weight row learns (1 + lrboost) times faster
    "limit": 127,       # cell count limit: adaptation rate floor 1 / (limit + 1.5)
    "w0": 0.1,          # initial mixer weight
    "nsel": 3,          # first-layer mixers (1 = single mixer, no second layer)
    "napm": 2,          # SSE / APM stages
    "apmmix": 1,
    "apmrate": 7,
    "conf": 1,          # weight column by count bucket
    "ladder": 6,        # information level (see model.py)
    "ptr": 1,           # pointer stage for order references (needs ladder >= 4)
    "hits": 1,          # "same price as the last add / delete" decisions
    "mant": 4,          # leading mantissa bits of a time gap that are modelled (the rest cost 1 bit each)
    "nomix": 0,
    "diag": 0,
    "single": None,     # {field number: context index}: code each field with that context alone
    "mask": None,       # {field number: bit mask}: restrict a field's contexts
}

_COLS = (("ts", np.int64), ("type", np.uint8), ("side", np.uint8), ("price", np.int64),
         ("size", np.int32), ("remaining", np.int32), ("printable", np.uint8),
         ("order_id", np.int64), ("old_order_id", np.int64), ("mpid", np.uint32))


class State:
    """All arrays of the codec. T and W are what the model has learned; Z holds parameters and
    the message history; b, om and aux are the book and its per-order side tables."""

    __slots__ = ("T", "W", "Z", "F", "b", "om", "aux", "params")

    def copy(self) -> "State":
        s = State()
        for k in ("T", "W", "Z", "F", "b", "om", "aux"):
            setattr(s, k, getattr(self, k).copy())
        s.params = dict(self.params)
        return s

    def learned_bytes(self) -> int:
        """Size of the learned tables (what a primed decoder must be given)."""
        return self.T.nbytes + self.W.nbytes


def new_state(params=None, track="B") -> State:
    """A fresh model with an empty book."""
    p = dict(DEFAULTS)
    p.update(params or {})
    s = State()
    s.params = p
    s.T = np.zeros(16 << p["tbits"], np.uint32)
    W = np.zeros(mix.W_SIZE, np.int32)
    rows = W[:mix.W_FIN].reshape(-1, mix.ROW)
    rows[:, :mix.BIASCOL] = int(round(p["w0"] * 65536))
    W[mix.W_FIN:mix.W_A1] = 65536 // p["nsel"]
    apm = np.clip(np.round(65536 / (1 + np.exp(-(np.arange(33) - 16) * 128 / 256.0))), 1, 65535) * 64
    W[mix.W_A1:].reshape(-1, 33)[:] = apm.astype(np.int32)
    s.W = W
    s.Z = np.zeros(mix.Z_SIZE, np.int64)
    s.F = np.zeros(mix.F_SIZE, np.float64)
    _set_params(s, p, track)
    reset_day(s)
    return s


def _set_params(s: State, p: dict, track: str) -> None:
    Z = s.Z
    Z[P_TBITS] = p["tbits"]
    Z[P_LR] = p["lr"]
    Z[P_LR2] = p["lr2"]
    Z[P_LRBOOST] = p["lrboost"]
    Z[P_LIMIT] = p["limit"]
    Z[P_NSEL] = p["nsel"]
    Z[P_NAPM] = p["napm"]
    Z[P_APMMIX] = p["apmmix"]
    Z[P_APMRATE] = p["apmrate"]
    Z[P_CONF] = p["conf"]
    Z[P_LADDER] = p["ladder"]
    Z[P_PTR] = 1 if (p["ptr"] and p["ladder"] >= 4) else 0
    Z[P_HITS] = 1 if (p["hits"] and p["ladder"] >= 2) else 0
    Z[P_MANT] = min(max(int(p["mant"]), 0), 4)
    Z[P_NOMIX] = p["nomix"]
    Z[P_DIAG] = p["diag"]
    Z[P_ADAPT] = 1
    Z[P_GEN] = 0
    Z[P_TRACK] = 1 if track == "A" else 0
    Z[mix.Z_MASK:mix.Z_MASK + mix.NFIELD] = (1 << mix.NCTX) - 1
    for f, m in (p["mask"] or {}).items():
        Z[mix.Z_MASK + int(f)] = int(m)
    for f, j in (p["single"] or {}).items():
        Z[mix.Z_MASK + int(f)] = 1 << int(j)
    if p["single"] is not None:
        Z[P_NOMIX] = 1


def reset_day(s: State) -> None:
    """Empty book and empty message history; the learned tables are kept."""
    s.b = book.new_book(4096)
    s.om = np.zeros(int(s.b[book.M_MAX_ORDERS]), np.int32)
    s.aux = np.zeros(model.AUX_SIZE, np.int32)
    s.aux[:model.RING] = -1
    Z = s.Z
    Z[mix.Z_S:] = 0
    Z[model.S_T:model.S_T + 6] = model.T_NONE
    Z[model.S_MM_PTR] = -1
    Z[model.S_REC_SLOT] = -1
    Z[model.S_LREF_A] = -100
    Z[model.S_LRL:model.S_LRL + 14] = -1
    Z[mix.N_RESET] = 0
    Z[mix.N_NEW] = 0
    Z[mix.N_DEC] = 0
    s.F[:] = 0


def _columns(stream, n=None):
    """The ten stream columns as contiguous, writable arrays of the kernel's dtypes."""
    out = []
    for name, dt in _COLS:
        a = np.ascontiguousarray(stream[name], dtype=dt) if n is None else np.zeros(n, dt)
        if not a.flags.writeable:
            a = a.copy()
        out.append(a)
    return out


def _run(s: State, mode: int, cols, n: int, buf: np.ndarray):
    """Call the kernel. Returns (bits per message and group, bytes used)."""
    s.Z[P_MODE] = mode
    bits = np.zeros((n, 8), np.float32)
    s.b, s.om, status, nbytes = model.run(n, s.b, s.om, s.aux, s.T, s.W, s.Z, s.F, buf, *cols, bits)
    if status >= 0:
        raise ValueError(f"message {status} cannot be {'decoded' if mode == 2 else 'coded'}")
    return bits, int(nbytes)


def _start(primed_state, params, track) -> State:
    if primed_state is None:
        return new_state(params, track)
    s = primed_state.copy()
    s.Z[P_TRACK] = 1 if track == "A" else 0
    s.Z[P_ADAPT] = 1
    s.Z[P_GEN] = 0
    reset_day(s)
    return s


def stream_crc(stream) -> int:
    """CRC-32 over the ten coded columns."""
    c = 0
    for name, dt in _COLS:
        c = zlib.crc32(np.ascontiguousarray(stream[name], dtype=dt).tobytes(), c)
    return c


def compress(stream, track="B", primed_state=None, params=None, return_info=False):
    """One symbol-day stream -> bytes. Track "B" codes the stream up to a relabelling of order
    ids (the decoder returns book.relabel_ids(stream)), track "A" codes the ids too."""
    cols = _columns(stream)
    n = len(cols[0])
    if n >= 1 << 32:
        raise ValueError("too many messages for the 4-byte count")
    for cap in (16 * n + 4096, 80 * n + 4096):               # the second size cannot overflow
        s = _start(primed_state, params, track)
        buf = np.zeros(cap, np.uint8)
        bits, nbytes = _run(s, 1, cols, n, buf)
        if nbytes >= 0:
            break
    else:
        raise RuntimeError("encoder buffer too small")
    target = stream if track == "A" else book.relabel_ids(stream)
    head = MAGIC + bytes([(VERSION << 1) | (1 if track == "A" else 0)])
    blob = head + n.to_bytes(4, "little") + stream_crc(target).to_bytes(4, "little") + buf[:nbytes].tobytes()
    if return_info:
        return blob, {"bits": bits, "state": s}
    return blob


def decompress(blob: bytes, track="B", primed_state=None, params=None, return_info=False):
    """Inverse of compress, from the bytes alone (plus the same primed state, if one was used).
    Raises ValueError if the data is not a lobzip-cm file of this track or fails its checksum."""
    if len(blob) < HEADER or blob[:2] != MAGIC or blob[2] >> 1 != VERSION:
        raise ValueError("not a lobzip-cm file of this version")
    if (blob[2] & 1) != (1 if track == "A" else 0):
        raise ValueError("file was written for the other track")
    n = int.from_bytes(blob[3:7], "little")
    crc = int.from_bytes(blob[7:11], "little")
    buf = np.frombuffer(blob, np.uint8, offset=HEADER).copy()
    try:
        cols = _columns(None, n)                     # n comes from the file: a damaged count can ask for 185 GB
    except MemoryError:
        raise ValueError(f"cannot hold {n:,} messages: the count in the header is damaged") from None
    s = _start(primed_state, params, track)
    try:
        bits, _ = _run(s, 2, cols, n, buf)
    except MemoryError:
        raise ValueError(f"cannot hold {n:,} messages: the count in the header is damaged") from None
    out = {name: a for (name, _), a in zip(_COLS, cols)}
    if stream_crc(out) != crc:
        raise ValueError("checksum mismatch: the file is damaged or was written with another model state")
    if return_info:
        return out, {"bits": bits, "state": s}
    return out


def codelengths(stream, track="B", state=None, params=None, reset=True):
    """Ideal codelength of every message, split by field group: float32 (n, 8) in the order
    time, type, side, price, size, ref, misc, id. No file is written; the model learns exactly
    as it does when compressing, so the sum is the compressed size to within about a byte.

    state=None starts cold. Otherwise `state` is used and CHANGED (it keeps learning), which is
    how prime() works; pass state.copy() to keep the original.
    """
    cols = _columns(stream)
    n = len(cols[0])
    s = new_state(params, track) if state is None else state
    if state is not None and reset:
        s.Z[P_TRACK] = 1 if track == "A" else 0
        reset_day(s)
    bits, _ = _run(s, 0, cols, n, np.zeros(1, np.uint8))
    return bits, s


def prime(streams, track="B", params=None, state=None) -> State:
    """Learn from a sequence of symbol-day streams, coded in the order given (each from an
    empty book). The result can be passed to compress / decompress as primed_state."""
    s = new_state(params, track) if state is None else state
    for stream in streams:
        codelengths(stream, track, state=s)
    return s


def save_state(s: State, path) -> None:
    """Write the learned tables and parameters (not the book: a primed state starts a day)."""
    keys = sorted(s.params)
    np.savez(path, T=s.T, W=s.W, Z=s.Z,
             params=np.array([repr((k, s.params[k])) for k in keys]))


def load_state(path) -> State:
    with np.load(path) as f:
        params = dict(eval(x) for x in f["params"])         # written by save_state above
        s = new_state(params)
        s.T = f["T"]
        s.W = f["W"]
        s.Z[:mix.Z_S] = f["Z"][:mix.Z_S]
    reset_day(s)
    return s


def field_bits(s: State) -> dict:
    """Total bits and decisions per model field since the last reset_day (from the F array)."""
    out = {}
    for f, name in enumerate(model.FIELD_NAMES):
        out[name] = (float(s.F[mix.F_FIELD + f]), int(s.F[mix.F_NDEC + f]))
    return out


def solo_bits(s: State) -> np.ndarray:
    """With params diag=1: bits each context alone would have spent, (fields, NCTX)."""
    return s.F[mix.F_SOLO:mix.F_SOLO + mix.NFIELD * mix.NCTX].reshape(mix.NFIELD, mix.NCTX).copy()
