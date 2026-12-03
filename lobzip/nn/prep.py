"""Token caches on disk, and the arrays a model trains on.

    load_tokens("INTC", "2019-12-30")   -> dict of memory-mapped arrays (built on first use)
    TokData([("INTC", d) for d in ...]) -> the days joined, with one "start of day" row before each

Cache: data/nn_tokens/<SYMBOL>/<date>/{tok,feat,ctx,rawbits,chg}.npy. rawv (the raw remainders)
is not stored: it is only needed to rebuild a stream, and tokenize() gives it in a second.

Schema v2 (tokens2.py) has its own folder, data/nn_tokens_v2/<variant>/<SYMBOL>/<date>/ with
tok.npy and rawbits.npy only: feat, ctx and chg do not depend on the schema and are read from the
v1 cache (build_tokens2 checks that they are the same arrays before it writes anything).
`variant` names the switches: "p", "pcl", ... (tokens2.variant_name). Pass it to load_tokens or
TokData; without it everything here is v1, as before.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from lobzip import data
from . import tokens as T

CACHE = data.DATA_DIR / "nn_tokens"          # ROOT/data/nn_tokens unless $LOBZIP_DATA_DIR is set
CACHE2 = data.DATA_DIR / "nn_tokens_v2"      # schema v2: tok and rawbits per variant, refx under "common"
_PARTS = ("tok", "feat", "ctx", "rawbits", "chg")
_SHARED = ("feat", "ctx", "chg")             # the parts every schema reads from the v1 cache


def build_tokens(symbol, date):
    """Tokenize one symbol-day and store it. Returns the number of messages."""
    out = CACHE / symbol / date
    out.mkdir(parents=True, exist_ok=True)
    z = T.tokenize(data.load_stream(symbol, date))
    z["rawbits"] = z["rawbits"].astype(np.uint8)        # whole numbers of bits, at most 40
    for k in _PARTS:
        np.save(out / f"{k}.npy.tmp.npy", z[k])
        (out / f"{k}.npy.tmp.npy").rename(out / f"{k}.npy")
    return len(z["tok"])


def _save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path) + ".tmp.npy", array)
    Path(str(path) + ".tmp.npy").rename(path)


def build_tokens2(symbol, date, variants=("pcl",)):
    """Tokenize one symbol-day with schema v2, once per variant, and store tok and rawbits.
    Also stores refx (the same for every variant). Returns the number of messages.

    The v1 cache is never written. It is read and compared: the features a v2 model will be
    fed from it must be the ones this tokenization produces."""
    from . import tokens2 as T2
    z1 = T.tokenize(data.load_stream(symbol, date))
    cached = load_tokens(symbol, date)
    for k in ("tok",) + _SHARED:
        if not np.array_equal(cached[k], z1[k]):
            raise ValueError(f"the v1 cache of {symbol} {date} ({k}) is not what tokenize() gives")
    for name in variants:
        z = T2.from_v1(z1, T2.variant_flags(name))
        _save(CACHE2 / name / symbol / date / "tok.npy", z["tok"])
        _save(CACHE2 / name / symbol / date / "rawbits.npy", z["rawbits"].astype(np.uint8))
        _save(CACHE2 / "common" / symbol / date / "refx.npy", z["refx"])
    return len(z1["tok"])


def load_tokens(symbol, date, mmap=True, variant=None):
    """The cached arrays of one symbol-day. variant=None: schema v1. Otherwise schema v2 with
    those switches: tok and rawbits are v2's, refx is added, feat / ctx / chg are v1's files."""
    mode = "r" if mmap else None
    out = CACHE / symbol / date
    if not all((out / f"{k}.npy").exists() for k in _PARTS):
        build_tokens(symbol, date)
    if variant is None:
        return {k: np.load(out / f"{k}.npy", mmap_mode=mode) for k in _PARTS}
    out2 = CACHE2 / variant / symbol / date
    refx = CACHE2 / "common" / symbol / date / "refx.npy"
    if not ((out2 / "tok.npy").exists() and (out2 / "rawbits.npy").exists() and refx.exists()):
        build_tokens2(symbol, date, (variant,))
    z = {k: np.load(out / f"{k}.npy", mmap_mode=mode) for k in _SHARED}
    z.update({k: np.load(out2 / f"{k}.npy", mmap_mode=mode) for k in ("tok", "rawbits")})
    z["refx"] = np.load(refx, mmap_mode=mode)
    return z


def _build_one(args):
    return args, build_tokens(*args)


def build_many(pairs, workers=8):
    """Tokenize several symbol-days in parallel processes (skips the ones already cached)."""
    from concurrent.futures import ProcessPoolExecutor
    todo = [p for p in pairs if not all((CACHE / p[0] / p[1] / f"{k}.npy").exists() for k in _PARTS)]
    if not todo:
        return
    with ProcessPoolExecutor(workers) as ex:
        for (sym, date), n in ex.map(_build_one, todo):
            print(f"tokenized {sym} {date}: {n} messages", flush=True)


class TokData:
    """Several symbol-days as three big arrays, each day preceded by one start-of-day row.

    Row r of a day holds message r-1; row 0 is the start-of-day row (tokens all inactive).
    A model input at a row is (the message in that row, the state BEFORE the next message),
    and its target is the next row, so a window never has to look across a day boundary.
    """

    def __init__(self, pairs, symbols=None, parts=None, variant=None, extra=()):
        """pairs: (symbol, date) list, read from the cache; or pass `parts`, a list of dicts with
        tok / feat / ctx arrays made by tokens.tokenize, one per entry of `pairs`.
        variant: read schema v2 tokens with these switches from the cache (None = v1).
        extra: names of further per-message arrays of each part ("refx", "clock", "pos") to
        carry along in `self.extra` for a model that asks for them; a start-of-day row holds
        -1 for refx and 0 for the others."""
        import torch
        self.pairs = list(pairs)
        if parts is None:
            parts = [load_tokens(s, d, variant=variant) for s, d in self.pairs]
        lens = np.array([len(p["tok"]) + 1 for p in parts])
        self.start = np.concatenate([[0], np.cumsum(lens)[:-1]])
        self.rows = lens                                     # rows per day, start row included
        total = int(lens.sum())
        tok = np.full((total, parts[0]["tok"].shape[1]), -1, np.int16)     # 19 slots (v1) or 23 (v2)
        feat = np.zeros((total, T.N_FEAT), np.uint8)
        ctx = np.zeros((total, T.N_CTX), np.uint8)
        for p, s0 in zip(parts, self.start):
            n = len(p["tok"])
            tok[s0 + 1:s0 + 1 + n] = p["tok"]
            feat[s0 + 1:s0 + 1 + n] = p["feat"]
            ctx[s0 + 1:s0 + 1 + n] = p["ctx"]
        self.tok, self.feat, self.ctx = torch.from_numpy(tok), torch.from_numpy(feat), torch.from_numpy(ctx)
        self.extra = {}
        for k in extra:
            first = np.asarray(parts[0][k])
            a = np.full((total,) + first.shape[1:], -1 if k == "refx" else 0, first.dtype)
            for p, s0 in zip(parts, self.start):
                a[s0 + 1:s0 + 1 + len(p["tok"])] = p[k]
            self.extra[k] = torch.from_numpy(a)
        symbols = list(data.PANEL) if symbols is None else symbols
        self.sym = np.array([symbols.index(s) for s, _ in self.pairs])
        self.n_messages = int(total - len(parts))

    def to(self, device):
        self.tok, self.feat, self.ctx = self.tok.to(device), self.feat.to(device), self.ctx.to(device)
        self.extra = {k: a.to(device) for k, a in self.extra.items()}
        return self

    def windows(self, day, r0, n_ctx):
        """Rows for windows of one day starting at local rows r0 (1-D array). Returns the row
        index matrix (len(r0), n_ctx + 1), clipped to the day, and a mask of real rows."""
        idx = r0[:, None] + np.arange(n_ctx + 1)[None, :]
        ok = idx < self.rows[day]
        return self.start[day] + np.minimum(idx, self.rows[day] - 1), ok

    def sample(self, batch, n_ctx, rng):
        """Random training windows: days in proportion to their length, any start row."""
        day = rng.choice(len(self.rows), size=batch, p=self.rows / self.rows.sum())
        r0 = (rng.random(batch) * (self.rows[day] - n_ctx)).astype(np.int64)
        idx = self.start[day][:, None] + r0[:, None] + np.arange(n_ctx + 1)[None, :]
        return idx, self.sym[day]
