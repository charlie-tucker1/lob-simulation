"""Tokenize packed streams straight into a memory-mapped pool.

    build_pool(name, pairs, pack_dir, mpid_vocab, workers=8)     -> data/scale/pools/<name>/
    td = lobzip.scale.pool.PoolData(name)                        read it (the usual class)

    build_pool(..., schema="v2", variant="pcl")                  the same pool in token schema v2

lobzip.scale.pool.build_pool copies per-day token caches (data/nn_tokens) into a pool, so the
tokens exist twice. At 208 bytes per message (216 with schema v2) a wide universe has no room
for that: 2,000 symbols on six days are about 300 GB once. Here the pool files are created at
their final size first; then worker processes each read one symbol-day from a pack
(lobzip.scale.wide), tokenize it and write its rows into their place in the mapped files.
Nothing else is stored.

Token schema: v1 (lobzip.nn.tokens, the default) or v2 (lobzip.nn.tokens2) with the switches
`variant` names, e.g. "pcl". A v2 row is the v1 row recoded, so the worker tokenizes as v1 and
then calls tokens2.from_v1; `feat`, `ctx` and `chg` are v1's arrays in both. `tokenize` below
is the one place where a stream becomes tokens.

The row layout is PoolData's: one start-of-day row, then the messages of the day. A
symbol-day that cannot be tokenized is left out of the pool's list of days and reported in
meta.json under "failed" (its rows stay unused).

extras=True also writes what scoring needs per message: `rawbits` (bits not modelled, per
reporting group), `chg` (the message moved the best bid or ask), `ts`. Used for the
validation days.
"""
from __future__ import annotations

import json
import time

import numpy as np

from lobzip.nn import schema as _schema
from lobzip.nn import tokens as T
from lobzip.scale import pool as P
from lobzip.scale import wide

_EXTRA = (("rawbits", np.uint8, 8), ("chg", np.bool_, 0), ("ts", np.int64, 0))
_packs = {}                                    # per process: (pack_dir, date) -> Pack


def _pack(pack_dir, date):
    key = (str(pack_dir), date)
    if key not in _packs:
        _packs[key] = wide.Pack(date, pack_dir)
    return _packs[key]


def token_layout(schema="v1", variant=""):
    """What a pool depends on in the tokenizer: the schema, its switches and the array shapes.
    A pool made with another layout is rebuilt."""
    sch = _schema.get(schema)
    return {"n_slots": sch.n_slots, "n_feat": T.N_FEAT, "n_ctx": T.N_CTX, "vocab": list(sch.vocab),
            "bytes_per_message": bytes_per_message(schema=schema), "schema": schema, "variant": variant}


def same_layout(stored, wanted):
    """Is a pool with the layout `stored` (from its meta.json) what `wanted` asks for? A pool
    written before the layout named its schema is v1."""
    return {"schema": "v1", "variant": "", **stored} == wanted


def bytes_per_message(extras=False, schema="v1"):
    """Pool bytes per message, from the array shapes (not a constant written down somewhere):
    208 for v1, 216 for v2 (four more int16 slots)."""
    n = sum(np.dtype(dt).itemsize * w for _, dt, w in P.shapes(schema))
    if extras:
        n += sum(np.dtype(dt).itemsize * max(w, 1) for _, dt, w in _EXTRA)
    return n


def tokenize(stream, vocab, schema="v1", variant=""):
    """One stream as the arrays of a pool: lobzip.nn.tokens.tokenize, and for schema v2 its
    rows recoded with the switches `variant` names (this is lobzip.nn.tokens2.tokenize2).
    Raises ValueError for a stream the tokenizer or the recoding does not accept."""
    z = T.tokenize(stream, vocab)
    if schema == "v1":
        return z
    from lobzip.nn import tokens2
    return tokens2.from_v1(z, tokens2.variant_flags(variant), vocab)


def _tokenize_into(job):
    """Worker: one symbol-day into its rows. Returns (symbol, date, messages, error, seconds)."""
    out, pack_dir, sym, date, row0, n, vocab, extras, schema, variant = job[:10]
    pace = len(job) > 10 and job[10]                      # experiments/15_pace_anchor: also write the pace anchor
    t0 = time.perf_counter()
    s = _pack(pack_dir, date).read(sym)
    try:
        z = tokenize(s, vocab, schema, variant)
    except ValueError as exc:
        return sym, date, 0, str(exc), time.perf_counter() - t0
    for k, _, _ in P._SHAPES:
        m = np.load(out / f"{k}.npy", mmap_mode="r+")
        m[row0] = -1 if k == "tok" else 0                 # the start-of-day row: nothing active
        m[row0 + 1:row0 + 1 + n] = z[k]
        m.flush()
        del m
    if extras:
        z["ts"] = s["ts"]
        for k, _, _ in _EXTRA:
            m = np.load(out / f"{k}.npy", mmap_mode="r+")
            m[row0 + 1:row0 + 1 + n] = z[k]
            m.flush()
            del m
    if pace:                                              # one byte per row, aligned like feat (0 on the start-of-day row)
        from lobzip.nn.pace import anchor_codes, goal_codes
        m = np.load(out / pace_file(pace), mmap_mode="r+")
        m[row0] = 0
        m[row0 + 1:row0 + 1 + n, 0] = goal_codes(s["ts"]) if pace == "forward" else anchor_codes(s["ts"])
        m.flush()
        del m
    return sym, date, n, None, time.perf_counter() - t0


def pace_file(pace):
    """The pool file of a pace feature: pace.npy (True: the trailing anchor) or pacef.npy ("forward": the goal)."""
    return "pacef.npy" if pace == "forward" else "pace.npy"


def build_pool(name, pairs, pack_dir, mpid_vocab, workers=8, extras=False, symbols=None, log=print,
               schema="v1", variant="", pace=False):
    """Write the pool `name` from the packs in `pack_dir`. Returns the meta dict.

    pairs: [(symbol, date), ...] in the order the days get in the pool. symbols: the list that
    gives a symbol its number (default: the symbols in order of first appearance).
    schema, variant: the token schema of the pool ("v1" and "", or "v2" and its switches).
    Skipped when the pool exists and was made from the same days, vocabulary and token layout
    (schema and variant are part of the layout); otherwise it is written again.
    pace=True (experiments/15_pace_anchor) also writes pace.npy, the pace anchor of every row
    (lobzip.nn.pace.anchor_codes); the other files and, without it, meta.json are what they were.
    pace="forward" writes pacef.npy instead, the forward pace (lobzip.nn.pace.goal_codes).
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    P.check_schema(schema, variant)
    pairs = [tuple(p) for p in pairs]
    vocab = np.ascontiguousarray(mpid_vocab, np.int64)
    out = P.POOLS / name
    request = {"requested": [list(p) for p in pairs], "mpid_vocab": vocab.tolist(),
               "layout": token_layout(schema, variant), "extras": bool(extras)}
    if pace:
        request["pace"] = pace
    meta_file = out / "meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if all(meta.get(k) == v for k, v in request.items() if k != "layout") and \
                same_layout(meta.get("layout", {}), request["layout"]):
            return meta
    out.mkdir(parents=True, exist_ok=True)
    meta_file.unlink(missing_ok=True)                     # no meta.json = no pool, while it is being written
    t0 = time.time()
    lens = np.array([_pack(pack_dir, d).n(s) + 1 for s, d in pairs], np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    total = int(lens.sum())
    shapes = list(P.shapes(schema)) + (list(_EXTRA) if extras else []) + ([(pace_file(pace)[:-4], np.uint8, 1)] if pace else [])
    for k, dt, w in shapes:                               # created at full size; the file system keeps it sparse
        np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=dt, shape=(total, w) if w else (total,)).flush()
    jobs = [(out, str(pack_dir), s, d, int(r0), int(n - 1), vocab, extras, schema, variant) + ((pace,) if pace else ())
            for (s, d), r0, n in zip(pairs, starts, lens)]
    _tokenize_into(jobs[int(np.argmin(lens))])            # compile once before the workers start
    jobs.sort(key=lambda j: -j[5])                        # big days first: the pool of workers stays busy
    done, failed, cpu_sec = {}, {}, 0.0
    # "spawn": the caller may already hold a CUDA context, which a forked child must not inherit
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for k, (sym, date, n, err, sec) in enumerate(ex.map(_tokenize_into, jobs, chunksize=1)):
            cpu_sec += sec
            if err is None:
                done[(sym, date)] = n
            else:
                failed[f"{sym} {date}"] = err
                log(f"pool {name}: {sym} {date} cannot be tokenized ({err}); left out")
            if (k + 1) % 500 == 0:
                log(f"pool {name}: {k + 1:,} of {len(jobs):,} symbol-days, {time.time() - t0:.0f} s")
    kept = [i for i, p in enumerate(pairs) if p in done]
    n_messages = int(sum(done.values()))
    meta = {**request, "pairs": [list(pairs[i]) for i in kept], "rows": [int(lens[i]) for i in kept],
            "starts": [int(starts[i]) for i in kept], "total_rows": total,
            "symbols": list(symbols) if symbols is not None else list(dict.fromkeys(s for s, _ in pairs)),
            "n_messages": n_messages, "failed": failed,
            "seconds": round(time.time() - t0, 1), "worker_cpu_seconds": round(cpu_sec, 1), "workers": workers,
            "messages_per_cpu_second": round(n_messages / max(cpu_sec, 1e-9)),
            "bytes": int(total * (bytes_per_message(extras, schema) + (1 if pace else 0)))}
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(meta_file)
    log(f"pool {name}: {len(kept):,} symbol-days, {n_messages:,} messages, {meta['bytes'] / 1e9:.1f} GB, "
        f"{meta['seconds']:.0f} s with {workers} workers ({meta['messages_per_cpu_second']:,} messages per CPU second); "
        f"{len(failed)} left out")
    return meta
