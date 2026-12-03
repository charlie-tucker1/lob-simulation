"""Many tokenized symbol-days as three memory-mapped arrays.

    build_pool(pairs, name)            write data/scale/pools/<name>/{tok,feat,ctx}.npy once
    td = PoolData(name)                all days of the pool
    td = PoolData(name, keep=pairs)    a subset of its days (same files, nothing copied)
    td = PoolData(name, every=8)       one block of 8192 rows in eight, of every day

PoolData offers what lobzip.nn.train and lobzip.nn.evaluate use of lobzip.nn.prep.TokData:
`tok`, `feat`, `ctx` (CPU tensors over the mapped files), `start`, `rows`, `sym`, `pairs`,
`n_messages`, `sample`, `windows`, `extra`. Row layout is TokData's: each day is one start-of-day
row (tokens all inactive) followed by its messages, so a window never crosses a day boundary.

Token schema (lobzip.nn.schema). A pool holds the tokens of ONE schema: v1 (19 slots, the
default, lobzip.nn.tokens) or v2 with the switches its `variant` names (23 slots,
lobzip.nn.tokens2, e.g. "pcl"). `feat` and `ctx` are the same arrays in both. The pool's
meta.json says which; one without a word about it is v1 (every pool made before experiment 09).

    build_pool(pairs, name, variant="pcl")     the same from the v2 caches (data/nn_tokens_v2)
    td = PoolData(name, pos="count")           also offers the extra input of a model with
                                               Config.pos = "count" (see RowCount)

Why: lobzip.nn.prep.TokData copies every day into main memory when it is created. For the
three train days of the whole panel that is 11.9 GB and many seconds, paid by every job. The
GPU is shared through a lock and a training run is cut into short jobs, so start-up has to be
cheap. A mapped file costs nothing to open; the pages a job touches come from the page cache.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lobzip import data
from lobzip.nn import prep
from lobzip.nn import schema as _schema
from lobzip.nn import tokens as T

POOLS = data.DATA_DIR / "scale" / "pools"    # ROOT/data/scale/pools unless $LOBZIP_DATA_DIR is set
_SHAPES = (("tok", np.int16, T.N_SLOTS), ("feat", np.uint8, T.N_FEAT), ("ctx", np.uint8, T.N_CTX))    # schema v1


def shapes(schema="v1"):
    """(file, dtype, columns) of a pool's three arrays. Only the token array depends on the
    schema (19 slots for v1, 23 for v2); feat and ctx are the same in both."""
    if schema == "v1":
        return _SHAPES
    return (("tok", np.int16, _schema.get(schema).n_slots),) + _SHAPES[1:]


def check_schema(schema, variant):
    """Raise ValueError unless (schema, variant) names a tokenization: v1 has no variant, v2
    needs one made of the letters p, c, l (lobzip.nn.tokens2.variant_flags)."""
    if schema == "v1":
        if variant:
            raise ValueError(f"schema v1 has no variant (got {variant!r})")
    elif schema == "v2":
        from lobzip.nn import tokens2
        tokens2.variant_flags(variant)
    else:
        raise ValueError(f"unknown token schema {schema!r} (known: v1, v2)")


def schema_of(meta):
    """(schema, variant) of a pool from its meta.json. lobzip.scale.widepool writes them into
    the pool's "layout", build_pool below next to the list of days; a pool that says nothing
    was made before there was a second schema and is v1."""
    where = meta.get("layout", meta)
    return where.get("schema", "v1"), where.get("variant", "")


def build_pool(pairs, name, log=print, variant=None):
    """Concatenate the token caches of `pairs` [(symbol, date), ...] into one pool on disk.
    variant=None: the v1 caches; otherwise the v2 caches with those switches (as
    lobzip.nn.prep.load_tokens). Skipped if the pool exists with the same list of days and
    the same schema."""
    out = POOLS / name
    pairs = [tuple(p) for p in pairs]
    schema = "v1" if variant is None else "v2"
    meta_file = out / "meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if [tuple(p) for p in meta["pairs"]] == pairs and schema_of(meta) == (schema, variant or ""):
            return out
    out.mkdir(parents=True, exist_ok=True)
    if variant is None:                                    # called as it always was (tests stub it with two arguments)
        parts = [prep.load_tokens(s, d) for s, d in pairs]
    else:
        parts = [prep.load_tokens(s, d, variant=variant) for s, d in pairs]
    lens = [len(p["tok"]) + 1 for p in parts]
    total = int(sum(lens))
    maps = {k: np.lib.format.open_memmap(out / f"{k}.tmp.npy", mode="w+", dtype=dt, shape=(total, w))
            for k, dt, w in shapes(schema)}
    row = 0
    for (s, d), p, n in zip(pairs, parts, lens):
        maps["tok"][row] = -1                              # the start-of-day row: nothing active
        maps["feat"][row] = 0
        maps["ctx"][row] = 0
        for k, _, _ in _SHAPES:
            maps[k][row + 1:row + n] = p[k]
        row += n
        log(f"pool {name}: {s} {d} {n - 1:,} messages")
    for k, _, _ in _SHAPES:
        maps[k].flush()
        del maps[k]
        (out / f"{k}.tmp.npy").rename(out / f"{k}.npy")
    meta = {"pairs": pairs, "rows": lens, "total_rows": total}
    if schema != "v1":                                     # a v1 pool's file stays as it always was
        meta.update(schema=schema, variant=variant)
    meta_file.write_text(json.dumps(meta))
    return out


class RowCount:
    """The extra input of a model with rotary positions by message count (Config.pos =
    "count"): for every row of a pool its number within its day, 0 for the start-of-day row
    and k for the day's k-th message. This is experiment 09's `pos_count`.

    Nothing is stored: a row's number is its place in the pool minus the place of its day's
    first row. The object answers the two ways lobzip.nn.evaluate.gather_extra reads an extra
    input, `a.numpy()[idx]` with a numpy index and `a[i]` with a torch index, and gives
    float64 as experiment 09's array did."""

    def __init__(self, day_start):
        import torch
        self.day_start = np.sort(np.asarray(day_start, np.int64))
        self.on_device = torch.from_numpy(self.day_start)

    def numpy(self):
        return self

    def to(self, device):
        self.on_device = self.on_device.to(device)
        return self

    def __getitem__(self, idx):
        if isinstance(idx, np.ndarray):
            first = self.day_start[np.searchsorted(self.day_start, idx, side="right") - 1]
            return (idx - first).astype(np.float64)
        import torch
        first = self.on_device[torch.searchsorted(self.on_device, idx, right=True) - 1]
        return (idx - first).double()


class PoolData:
    """The days of a pool (or some of them, or a fraction of every day) in TokData's layout,
    memory-mapped.

    keep: a list of (symbol, date): only those days.
    every, block: keep one block of `block` rows out of every `every` blocks of each day (the
    blocks numbered 0, every, 2 * every, ...), i.e. about 1/every of the messages, spread
    evenly over the day and over all symbols. Training windows then lie inside a kept block.
    With every=1 (the default) a day is one segment, exactly as in TokData.
    pos: the position kind of the model that will read the pool (Config.pos). "index" (the
    default) needs nothing. "count" puts a RowCount into `extra` under "pos", from where
    lobzip.nn.evaluate and lobzip.scale.trainer hand it to the model. The clocks of experiment
    09 ("time", "volume") are not carried by a pool.
    `schema`, `variant`: what the pool's tokens are (read from its meta.json).
    pace=True: also offer the pool's pace anchor (pace.npy, one byte per row) in `extra` under "clock", the
    input of a model with Config.n_clock = 1 (experiments/15_pace_anchor).
    """

    def __init__(self, name, keep=None, symbols=None, every=1, block=8192, pos="index", pace=False):
        import torch
        meta = json.loads((POOLS / name / "meta.json").read_text())
        self.schema, self.variant = schema_of(meta)
        all_pairs = [tuple(p) for p in meta["pairs"]]
        lens = np.array(meta["rows"], np.int64)
        # a pool written by lobzip.scale.widepool records where each day starts (a day that
        # could not be tokenized leaves a gap); older pools are simply packed end to end
        start = (np.array(meta["starts"], np.int64) if "starts" in meta
                 else np.concatenate([[0], np.cumsum(lens)[:-1]]))
        if keep is None:
            sel = np.arange(len(all_pairs))
        else:
            where = {p: i for i, p in enumerate(all_pairs)}
            sel = np.array([where[tuple(p)] for p in keep])
        if symbols is None:                         # symbol numbers: the pool's own list, else the panel
            symbols = meta.get("symbols") or list(data.PANEL)
        number = {s: k for k, s in reversed(list(enumerate(symbols)))}
        self.name, self.dir, self.meta = name, POOLS / name, meta
        self.pairs, seg_start, seg_rows, seg_sym = [], [], [], []
        for i in sel:
            s0, n = int(start[i]), int(lens[i])
            if every == 1:
                cuts = [(0, n)]
            else:                                   # a short last block is kept only if a window fits
                cuts = [(lo, min(lo + block, n)) for lo in range(0, n, every * block)]
                cuts = [(lo, hi) for lo, hi in cuts if hi - lo > 256]
            for lo, hi in cuts:
                self.pairs.append(all_pairs[i])
                seg_start.append(s0 + lo)
                seg_rows.append(hi - lo)
                seg_sym.append(number[all_pairs[i][0]])
        self.start = np.array(seg_start, np.int64)
        self.rows = np.array(seg_rows, np.int64)
        self.sym = np.array(seg_sym)
        # mode "c": pages are shared with the page cache and never written back; torch only
        # needs the array to be writable in principle
        arr = {k: np.load(POOLS / name / f"{k}.npy", mmap_mode="c") for k, _, _ in _SHAPES}
        if arr["tok"].shape[1] != _schema.get(self.schema).n_slots:
            raise ValueError(f"pool {name}: tok.npy has {arr['tok'].shape[1]} columns, schema {self.schema} has "
                             f"{_schema.get(self.schema).n_slots} slots")
        self.tok, self.feat, self.ctx = (torch.from_numpy(arr[k]) for k in ("tok", "feat", "ctx"))
        if pos not in ("index", "count"):
            raise ValueError(f"a pool can feed positions by 'index' or 'count', not {pos!r}")
        # extra model inputs, as TokData.extra: empty unless the model asks for the message count
        self.extra = {"pos": RowCount(start)} if pos == "count" else {}
        if pace:                                    # experiments/15_pace_anchor: the pace anchor as the model's one clock feature
            file = "pacef.npy" if pace == "forward" else "pace.npy"      # "forward": the goal (lobzip.nn.pace.goal_codes)
            if not (POOLS / name / file).exists():
                raise ValueError(f"pool {name} was built without the pace anchor (widepool.build_pool(..., pace={pace!r}))")
            self.extra["clock"] = torch.from_numpy(np.load(POOLS / name / file, mmap_mode="c"))
        # rows that can be a training target: every row of a segment but its first
        self.n_messages = int(self.rows.sum() - len(self.rows))

    def to(self, device):
        """Copy the three arrays to `device` (a pool that fits on the GPU trains without
        touching the disk again). The mapped files stay as they are."""
        self.tok, self.feat, self.ctx = self.tok.to(device), self.feat.to(device), self.ctx.to(device)
        self.extra = {k: a.to(device) for k, a in self.extra.items()}
        return self

    def extras(self, day):
        """What turns slot bits of one day into group bits and tables: {"typ", "chg", "ts",
        "rawbits"} per message. Only pools built with extras=True have them (and only with
        every=1, where a segment is a whole day)."""
        lo, hi = int(self.start[day]) + 1, int(self.start[day] + self.rows[day])
        out = {k: np.load(self.dir / f"{k}.npy", mmap_mode="r")[lo:hi] for k in ("chg", "ts", "rawbits")}
        out["typ"] = np.asarray(np.load(self.dir / "tok.npy", mmap_mode="r")[lo:hi, 0])
        return out

    def windows(self, day, r0, n_ctx):
        idx = r0[:, None] + np.arange(n_ctx + 1)[None, :]
        ok = idx < self.rows[day]
        return self.start[day] + np.minimum(idx, self.rows[day] - 1), ok

    def too_short(self, n_ctx):
        """What `sample` never draws at this window length: the segments with fewer than
        n_ctx + 1 rows (a symbol-day with fewer than n_ctx messages) and their messages.
        Returns {"segments", "of_segments", "messages", "of_messages"}."""
        short = self.rows <= n_ctx
        return {"segments": int(short.sum()), "of_segments": int(len(self.rows)),
                "messages": int((self.rows[short] - 1).sum()), "of_messages": int(self.n_messages)}

    def sample(self, batch, n_ctx, rng):
        """Random training windows: segments in proportion to their length, any start row
        (the same rule as TokData.sample, where a segment is a day)."""
        # A segment needs more than n_ctx rows to hold one window. A shorter one (a symbol-day with
        # fewer than n_ctx messages: 3 % of the whole-market symbol-days, under 0.01 % of the
        # messages) is never drawn: before 2026-12-01 its window ran into the neighbouring
        # symbol-day and its inactive start row, which the loss cannot take. When every segment is
        # long enough the weights, and so the windows, are exactly what they were.
        w = self.rows if int(self.rows.min()) > n_ctx else np.where(self.rows > n_ctx, self.rows, 0)
        if not w.sum():
            raise ValueError(f"no segment of this pool holds a window of {n_ctx} messages")
        day = rng.choice(len(self.rows), size=batch, p=w / w.sum())
        r0 = (rng.random(batch) * (self.rows[day] - n_ctx)).astype(np.int64)
        idx = self.start[day][:, None] + r0[:, None] + np.arange(n_ctx + 1)[None, :]
        return idx, self.sym[day]
