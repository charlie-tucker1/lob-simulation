"""run.py: every measurement of experiment 02_lobzip_cm (the context-mixing codec lobzip.cm).

    python run.py cold      --dates D [D ...] [--tracks A B]    encode cold, write the files
    python run.py primed    --dates D [D ...] [--tracks A B]    prime on the symbol's train days, encode
    python run.py universal --dates D [D ...] --track B --tbits 22   prime on all symbols' train days, encode
    python run.py decode    --acc cold|primed|universal22|universal24 --dates ... --tracks ...
    python run.py ladder    [--symbols ...]                     information ladder, validation day
    python run.py ablate    [--symbols ...] [--set machinery|rates]
    python run.py refs      --dates D ...                       xz on packed records, toy codec
    python run.py speed                                         messages per second, one process
    python run.py generate                                      sampling: validity and a first sanity look

Every task writes one small JSON "part" under data/cm/parts/<stage>/ and is skipped when its
part exists, so an interrupted run continues where it stopped. report.py turns the parts into
results.json and tables.md. Encoding and decoding are separate invocations of this script, so
the decoder is never the process that encoded: it sees only the file on disk (and, for the
primed accountings, the saved model state).

Day roles: the train days and the validation day 2019-12-30 are used freely. The test day
2020-01-30 is only ever passed in --dates by hand, once, after FROZEN.json has been written.
"""
from __future__ import annotations

import argparse
import json
import lzma
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from lobzip import book, cm, data, toycodec
from lobzip.cm import _jit as cm_jit
from lobzip.cm import gen

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BIG = ROOT / "data" / "cm"                       # files, states, parts: large, not tracked
PARTS = BIG / "parts"
CL = ROOT / "data" / "codelengths"
CLASSES = ("add", "delete", "cancel", "exec", "replace")
TYPE_CLASS = np.array([0, 0, 1, 2, 3, 3, 4], np.uint8)       # A F D X E C U
OPEN_NS, CLOSE_NS = 34_200 * 10**9, 57_600 * 10**9             # 09:30 and 16:00
EVAL_DATES = (data.VAL_DATE, data.TEST_DATE)


# ----------------------------------------------------------------------------- small helpers
def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def write_bytes(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(blob)
    tmp.replace(path)


def masks(sym, date, stream=None):
    """Per message: event class, 'changes the best bid or ask', 'inside 09:30-16:00'. Cached."""
    path = BIG / "masks" / date / f"{sym}.npz"
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    s = stream if stream is not None else data.load_stream(sym, date)
    best = book.book_features(s, K=1)["best"]                     # the touch BEFORE each message
    after = np.vstack([best[1:], np.zeros((1, 2), np.int64)])     # the book ends the day empty
    m = {"cls": TYPE_CLASS[s["type"]],
         "touch": (after != best).any(axis=1),
         "session": (s["ts"] >= OPEN_NS) & (s["ts"] < CLOSE_NS)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{sym}.tmp{os.getpid()}.npz")
    np.savez(tmp, **m)
    tmp.replace(path)
    return m


def summarize(bits, m) -> dict:
    """Sums of bits per field group: all messages, the regular session, the messages that move
    the touch, and each event class. Sums (not means), so that pooling symbols is exact."""
    b = bits.astype(np.float64)

    def part(sel):
        return {"n": int(sel.sum()), "bits": b[sel].sum(axis=0).tolist()}

    out = {"n": int(len(b)), "bits": b.sum(axis=0).tolist(), "session": part(m["session"]),
           "touch": part(m["touch"]), "class": {c: part(m["cls"] == k) for k, c in enumerate(CLASSES)}}
    return out


def model_name(acc, track):
    base = {"cold": "cm_cold", "primed": "cm_primed"}.get(acc, "cm_" + acc)
    return base + ("" if track == "B" else "_A")


def save_codelengths(acc, track, sym, date, bits) -> None:
    if date not in EVAL_DATES:
        return
    path = CL / model_name(acc, track) / sym / f"{date}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{date}.tmp{os.getpid()}.npy")
    np.save(tmp, bits.astype(np.float32))
    tmp.replace(path)


def blob_path(acc, track, date, sym) -> Path:
    return BIG / "blobs" / acc / track / date / f"{sym}.lcm"


def encode_part(acc, track, sym, date, stream, state, extra=None):
    """Compress one symbol-day (cold if state is None), write the file, the codelength array and
    the part. Returns the part."""
    n = len(stream["ts"])
    t0 = time.perf_counter()
    blob, info = cm.compress(stream, track, primed_state=state, return_info=True)
    sec = time.perf_counter() - t0
    write_bytes(blob_path(acc, track, date, sym), blob)
    save_codelengths(acc, track, sym, date, info["bits"])
    res = summarize(info["bits"], masks(sym, date, stream))
    res.update(sym=sym, date=date, track=track, accounting=acc, bytes=len(blob), enc_seconds=sec,
               xz_bytes=len(lzma.compress(blob, preset=9)), native_bytes=int(data.native_itch_bytes(stream)),
               enc_pid=os.getpid(), cm_hash=cm_jit.CM_HASH,
               table_resets=int(info["state"].Z[cm.mix.N_RESET]), table_new=int(info["state"].Z[cm.mix.N_NEW]),
               decisions=int(info["state"].Z[cm.mix.N_DEC]))
    res.update(extra or {})
    write_json(PARTS / acc / f"{track}_{date}_{sym}.json", res)
    return res


def sizes(dates, symbols):
    """Message counts, for scheduling the big symbol-days first."""
    path = BIG / "sizes.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    for d in dates:
        for s in symbols:
            if f"{d}_{s}" not in known:
                known[f"{d}_{s}"] = int(len(data.load_stream(s, d)["ts"]))
    write_json(path, known)
    return known


def run_pool(func, tasks, workers):
    """Run tasks in forked workers (the parent has already compiled the kernel)."""
    warm_up()
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            print(func(t), flush=True)
        return
    with get_context("fork").Pool(workers, maxtasksperchild=4) as pool:
        for msg in pool.imap_unordered(func, tasks, chunksize=1):
            print(msg, flush=True)


def warm_up():
    """Compile (or load from numba's cache) before forking, so that workers do not all compile."""
    s = {k: v[:200] for k, v in data.load_stream("SIRI", data.VAL_DATE).items()}
    for track in "AB":
        cm.decompress(cm.compress(s, track, params={"tbits": 12}), track, params={"tbits": 12})


# ----------------------------------------------------------------------------- cold
def task_cold(a):
    sym, date, track = a
    if (PARTS / "cold" / f"{track}_{date}_{sym}.json").exists():
        return f"cold {track} {date} {sym}: done before"
    s = data.load_stream(sym, date)
    r = encode_part("cold", track, sym, date, s, None)
    return f"cold {track} {date} {sym}: {8 * r['bytes'] / r['n']:.4f} bpm, {r['n'] / r['enc_seconds'] / 1e3:.0f}k msg/s"


# ----------------------------------------------------------------------------- primed on the same symbol
def state_path(name) -> Path:
    (BIG / "states").mkdir(parents=True, exist_ok=True)
    return BIG / "states" / f"{name}.npz"


def save_state_atomic(state, name) -> Path:
    """Write a state under a temporary name and rename it, so that a state file that exists
    is always complete (a kill in the middle of a write leaves only the temporary file)."""
    tmp = state_path(f"{name}.tmp{os.getpid()}")
    cm.save_state(state, tmp)
    tmp.replace(state_path(name))
    return state_path(name)


def task_primed(a):
    sym, track, dates = a
    todo = [d for d in dates if not (PARTS / "primed" / f"{track}_{date_key(d)}_{sym}.json").exists()]
    if not todo:
        return f"primed {track} {sym}: done before"
    spath = state_path(f"primed_{track}_{sym}")
    if spath.exists():
        state = cm.load_state(spath)
    else:
        state = cm.new_state(None, track)
        log = []
        for d in data.TRAIN_DATES:                       # coded in date order, each from an empty book
            s = data.load_stream(sym, d)
            t0 = time.perf_counter()
            bits, _ = cm.codelengths(s, track, state=state)
            log.append({"date": d, "n": len(s["ts"]), "bits": bits.astype(np.float64).sum(0).tolist(),
                        "seconds": time.perf_counter() - t0})
        save_state_atomic(state, f"primed_{track}_{sym}")
        write_json(PARTS / "priming" / f"{track}_{sym}.json",
                   {"sym": sym, "track": track, "days": log, "state_bytes": state.learned_bytes(),
                    "state_file_bytes": spath.stat().st_size, "cm_hash": cm_jit.CM_HASH})
    msg = []
    for d in todo:
        s = data.load_stream(sym, d)
        r = encode_part("primed", track, sym, d, s, state, {"state_bytes": state.learned_bytes()})
        msg.append(f"{d} {8 * r['bytes'] / r['n']:.4f}")
    return f"primed {track} {sym}: " + ", ".join(msg)


def date_key(d):
    return d


# ----------------------------------------------------------------------------- primed on all symbols
_STATE_CACHE = {}


def cached_state(name):
    if name not in _STATE_CACHE:
        _STATE_CACHE.clear()
        _STATE_CACHE[name] = cm.load_state(state_path(name))
    return _STATE_CACHE[name]


def prime_universal(track, tbits):
    """One model, taught the train days of all 24 symbols: day by day, symbols in panel order,
    every symbol-day from an empty book. Sequential by nature, so it checkpoints after every
    train day (state + log) and a rerun continues from the last finished day. A symbol-day
    always starts from an empty book and history, so resuming at a day boundary is exact."""
    acc = f"universal{tbits}"
    name = f"{acc}_{track}"
    if state_path(name).exists():
        return acc
    state, log, first_day = cm.new_state({"tbits": tbits}, track), [], 0
    for k in range(len(data.TRAIN_DATES), 0, -1):                 # the latest checkpoint, if any
        ck, cklog = state_path(f"{name}.day{k}"), PARTS / "priming" / f"{name}.day{k}.json"
        if ck.exists() and cklog.exists():
            state, log, first_day = cm.load_state(ck), json.loads(cklog.read_text())["days"], k
            print(f"universal {name}: resuming after train day {k}", flush=True)
            break
    t_start = time.perf_counter()
    for k, d in enumerate(data.TRAIN_DATES):
        if k < first_day:
            continue
        for sym in data.PANEL:
            s = data.load_stream(sym, d)
            t0 = time.perf_counter()
            bits, _ = cm.codelengths(s, track, state=state)
            log.append({"sym": sym, "date": d, "n": len(s["ts"]), "bits": bits.astype(np.float64).sum(0).tolist(),
                        "seconds": time.perf_counter() - t0, "table_resets": int(state.Z[cm.mix.N_RESET]),
                        "table_new": int(state.Z[cm.mix.N_NEW])})
            print(f"universal {name} priming {d} {sym}: {bits.sum() / len(s['ts']):.4f} bpm "
                  f"({time.perf_counter() - t_start:.0f} s)", flush=True)
        if k + 1 < len(data.TRAIN_DATES):                         # checkpoint: state first, then its log
            save_state_atomic(state, f"{name}.day{k + 1}")
            write_json(PARTS / "priming" / f"{name}.day{k + 1}.json", {"days": log})
    save_state_atomic(state, name)
    write_json(PARTS / "priming" / f"{name}.json",
               {"name": name, "track": track, "tbits": tbits, "days": log, "state_bytes": state.learned_bytes(),
                "state_file_bytes": state_path(name).stat().st_size, "seconds": sum(x["seconds"] for x in log),
                "used_buckets": int(np.count_nonzero(state.T[::16])), "cm_hash": cm_jit.CM_HASH})
    return acc


def task_universal(a):
    name, sym, date, track = a
    if (PARTS / name / f"{track}_{date}_{sym}.json").exists():
        return f"{name} {date} {sym}: done before"
    state = cached_state(f"{name}_{track}")
    s = data.load_stream(sym, date)
    r = encode_part(name, track, sym, date, s, state, {"state_bytes": state.learned_bytes()})
    return f"{name} {date} {sym}: {8 * r['bytes'] / r['n']:.4f} bpm"


# ----------------------------------------------------------------------------- decode (separate process)
def task_decode(a):
    acc, sym, date, track = a
    part = PARTS / ("dec_" + acc) / f"{track}_{date}_{sym}.json"
    if part.exists():
        return f"decode {acc} {track} {date} {sym}: done before"
    path = blob_path(acc, track, date, sym)
    if not path.exists():
        return f"decode {acc} {track} {date} {sym}: NO FILE"
    blob = path.read_bytes()
    state = None
    if acc == "primed":
        state = cm.load_state(state_path(f"primed_{track}_{sym}"))
    elif acc != "cold":
        state = cached_state(f"{acc}_{track}")
    t0 = time.perf_counter()
    try:
        out = cm.decompress(blob, track, primed_state=state)
        err = None
    except ValueError as exc:
        out, err = None, str(exc)
    sec = time.perf_counter() - t0
    s = data.load_stream(sym, date)
    target = s if track == "A" else book.relabel_ids(s)
    diff = "decoder error: " + err if out is None else book.first_difference(target, out)
    ok = out is not None and diff is None and book.streams_equal(target, out)
    write_json(part, {"sym": sym, "date": date, "track": track, "accounting": acc, "ok": bool(ok),
                      "diff": None if diff is None else str(diff), "n": int(len(s["ts"])), "bytes": len(blob),
                      "dec_seconds": sec, "dec_pid": os.getpid(), "cm_hash": cm_jit.CM_HASH})
    return f"decode {acc} {track} {date} {sym}: {'exact' if ok else 'MISMATCH ' + str(diff)}"


# ----------------------------------------------------------------------------- ladder and ablations
LADDER = ("I0 no context", "I1 + earlier fields of the message", "I2 + message history", "I3 + L2 book",
          "I4 + L3 queue and orders", "I5 + time of day, activity", "I6 + match model, clock phase")
MACHINERY = {
    "mix1": {"nsel": 1, "napm": 0},              # one mixer per decision, no SSE
    "mix1_sse": {"nsel": 1, "napm": 2},          # one mixer, two SSE stages
    "mix2": {"napm": 0},                         # three mixers and a final mixer, no SSE
    "mix2_sse1": {"napm": 1},                    # ... with one SSE stage
    "noconf": {"conf": 0},                       # full, but one weight per context instead of four
    "nopointer": {"ptr": 0},                     # full, without the pointer stage for references
    "nohits": {"hits": 0},                       # full, without "same price as the last add" decisions
}
RATES = {
    "limit30": {"limit": 30}, "limit60": {"limit": 60}, "limit255": {"limit": 255}, "limit1023": {"limit": 1023},
    "lr150": {"lr": 150}, "lr300": {"lr": 300}, "lr1200": {"lr": 1200}, "lr2400": {"lr": 2400},
    "lrboost0": {"lrboost": 0}, "apmrate5": {"apmrate": 5}, "apmrate6": {"apmrate": 6},
    "tbits18": {"tbits": 18}, "tbits20": {"tbits": 20}, "tbits24": {"tbits": 24},
    "mant0": {"mant": 0}, "mant1": {"mant": 1}, "mant2": {"mant": 2}, "mant3": {"mant": 3},
}


def task_variant(a):
    """Ideal codelength (cold, Track B, validation day) of one model variant on one symbol."""
    stage, name, params, sym = a
    part = PARTS / stage / f"{name}_{sym}.json"
    if part.exists():
        return f"{stage} {name} {sym}: done before"
    date = data.VAL_DATE
    s = data.load_stream(sym, date)
    t0 = time.perf_counter()
    extra = {}
    if name == "single_best":
        # step 1: the full model with bookkeeping of what each context alone would have cost;
        # step 2: every field coded by its cheapest single context, no mixer, no SSE
        _, st = cm.codelengths(s, "B", params={"diag": 1})
        solo = cm.solo_bits(st)
        used = st.F[cm.mix.F_NDEC:cm.mix.F_NDEC + cm.mix.NFIELD] > 0
        best = {}
        for f in range(len(cm.FIELD_NAMES)):
            if used[f] and solo[f].max() > 0:
                row = np.where(solo[f] > 0, solo[f], np.inf)
                best[f] = int(np.argmin(row))
        params = {"single": best, "napm": 0}
        extra["single"] = {cm.FIELD_NAMES[f]: j for f, j in best.items()}
    bits, st = cm.codelengths(s, "B", params=params)
    res = summarize(bits, masks(sym, date, s))
    res.update(sym=sym, date=date, track="B", variant=name, params={k: v for k, v in params.items() if k != "single"},
               seconds=time.perf_counter() - t0, fields={k: v for k, v in cm.field_bits(st).items() if v[1]},
               cm_hash=cm_jit.CM_HASH, **extra)
    write_json(part, res)
    return f"{stage} {name} {sym}: {bits.sum() / len(bits):.4f} bpm"


# ----------------------------------------------------------------------------- references
def task_refs(a):
    sym, date = a
    part = PARTS / "refs" / f"{date}_{sym}.json"
    if part.exists():
        return f"refs {date} {sym}: done before"
    s = data.load_stream(sym, date)
    packed = data.packed_bytes(s)
    res = {"sym": sym, "date": date, "n": int(len(s["ts"])), "native_bytes": int(data.native_itch_bytes(s)),
           "packed_bytes": len(packed), "xz9_packed_bytes": len(lzma.compress(packed, preset=9)),
           "toy_bytes": len(toycodec.compress(s))}
    write_json(part, res)
    return f"refs {date} {sym}: xz {8 * res['xz9_packed_bytes'] / res['n']:.2f} toy {8 * res['toy_bytes'] / res['n']:.2f}"


# ----------------------------------------------------------------------------- speed
def run_speed(symbols):
    """Messages per second of one process, real compress and decompress, best of 2."""
    warm_up()
    out = []
    for sym in symbols:
        s = data.load_stream(sym, data.VAL_DATE)
        n = len(s["ts"])
        enc, dec = [], []
        for _ in range(2):
            t0 = time.perf_counter()
            blob = cm.compress(s, "B")
            t1 = time.perf_counter()
            cm.decompress(blob, "B")
            t2 = time.perf_counter()
            enc.append(t1 - t0)
            dec.append(t2 - t1)
        r = {"sym": sym, "date": data.VAL_DATE, "n": n, "enc_msgs_per_s": n / min(enc), "dec_msgs_per_s": n / min(dec),
             "load_average": os.getloadavg()[0]}
        print(r, flush=True)
        out.append(r)
    write_json(PARTS / "speed" / "speed.json", out)


# ----------------------------------------------------------------------------- generation
def book_stats(full, pos):
    """Simple facts about the book and the flow over messages pos.. of a stream."""
    f = book.book_features({k: full[k] for k in full}, K=5)
    best = f["best"][pos:]
    both = (best[:, 0] > 0) & (best[:, 1] > 0)
    spread = (best[both, 1] // 100 - best[both, 0] // 100)
    size, count = f["size"][pos:], f["count"][pos:]
    t = np.asarray(full["type"])[pos:]
    ts = np.asarray(full["ts"])[pos:]
    dt = np.diff(ts)
    mid = (best[both, 0] + best[both, 1]) / 2 / 10_000
    canon = book.encode_canonical(full)
    add = canon["type"][pos:] <= 1
    off = canon["off_same"][pos:][add]
    off = off[off != book.NO_REF]
    sz_add = np.asarray(full["size"])[pos:][add]
    return {
        "n": int(len(t)),
        "type_share": {c: float(np.mean(t == k)) for k, c in enumerate(data.TYPE_CHARS)},
        "spread_ticks_mean": float(spread.mean()), "spread_ticks_median": float(np.median(spread)),
        "spread_1_tick_share": float(np.mean(spread == 1)), "spread_le_0_share": float(np.mean(spread <= 0)),
        "one_side_empty_share": float(1 - both.mean()),
        "touch_shares_median": float(np.median(size[:, :, 0])), "touch_orders_median": float(np.median(count[:, :, 0])),
        "depth5_shares_median": float(np.median(size.sum(axis=2))),
        "seconds_spanned": float((ts[-1] - ts[0]) / 1e9), "dt_median_us": float(np.median(dt) / 1e3),
        "dt_zero_share": float(np.mean(dt == 0)),
        "mid_first": float(mid[0]), "mid_last": float(mid[-1]), "mid_min": float(mid.min()), "mid_max": float(mid.max()),
        "add_at_touch_share": float(np.mean(off == 0)), "add_improving_share": float(np.mean(off < 0)),
        "add_100_shares_share": float(np.mean(sz_add == 100)),
        "exec_share_of_volume_msgs": float(np.mean((t == 4) | (t == 5))),
    }


def run_generate(sym="INTC", pos=300_000, n_long=100_000):
    """Validity of generated messages and a first look at whether a long sample stays sane."""
    warm_up()
    date = data.VAL_DATE
    s = data.load_stream(sym, date)
    rel = book.relabel_ids(s)
    hist = {k: rel[k][:pos] for k in data.CODED_COLUMNS}
    out = {"sym": sym, "date": date, "pos": pos, "ts_at_pos": int(s["ts"][pos]), "cm_hash": cm_jit.CM_HASH}
    t0 = time.perf_counter()
    base = gen.state_at(s, pos)
    out["state_at_seconds"] = time.perf_counter() - t0
    live_at_pos = int(book.n_orders(base.b))
    out["live_orders_at_pos"] = live_at_pos

    # the longest real gap of the regular session so far: the limit for the "max gap" variant
    reg = s["ts"][:pos][s["ts"][:pos] >= OPEN_NS]
    max_gap = int(np.diff(reg).max())
    out["max_gap_ns_used"] = max_gap

    # (1) many short continuations: M = 64 of 1,000 messages each, frozen tables and learning ones
    for label, adapt in (("frozen", False), ("adapting", True)):
        t0 = time.perf_counter()
        clamped, checks = 0, []
        for m in range(64):
            sample, info = gen.generate(base, 1000, [11, m], adapt=adapt)
            clamped += info["clamped"]
            checks.append(gen.validate(hist, sample))
        out["short_" + label] = {
            "M": 64, "n_each": 1000, "seconds": time.perf_counter() - t0, "clamped_messages": clamped,
            "valid_as_decoded_share": 1 - clamped / 64000,
            "replay_errors": sum(c["replay_error"] is not None for c in checks),
            "derivable_disagreements": sum(c.get("derivable_disagreements", 0) for c in checks),
            "adds_locking_or_crossing": sum(c.get("adds_locking_or_crossing", 0) for c in checks),
            "time_going_backwards": sum(c.get("time_going_backwards", 0) for c in checks)}
        print("short", label, out["short_" + label], flush=True)

    # (2) one long sample: learning from its own output, frozen, and frozen with the gap limit
    real_full = {k: rel[k][:pos + n_long] for k in data.CODED_COLUMNS}
    out["real_next"] = book_stats(real_full, pos)
    print("real", out["real_next"], flush=True)
    for label, kw in (("adapting", {"adapt": True}), ("frozen", {"adapt": False}),
                      ("frozen_maxgap", {"adapt": False, "max_gap_ns": max_gap})):
        t0 = time.perf_counter()
        sample, info = gen.generate(base, n_long, [12, int(kw["adapt"])], **kw)
        sec = time.perf_counter() - t0
        check = gen.validate(hist, sample)
        stats = book_stats(gen.join(hist, sample), pos) if check["replay_error"] is None else {}
        stats.update(check=check, clamped_messages=info["clamped"], valid_as_decoded_share=1 - info["clamped"] / n_long,
                     redrawn_chunks=info["redrawn"], seconds=sec, msgs_per_s=n_long / sec,
                     model_bits_per_message=float(info["bits"].sum() / n_long),
                     live_orders_end=int(book.n_orders(info["state"].b)))
        out["long_" + label] = stats
        print(label, stats, flush=True)
        np.savez(BIG / f"sample_{sym}_{label}.npz", **sample)
    real_bits = np.load(CL / "cm_cold" / sym / f"{date}.npy")[pos:pos + n_long]
    out["real_next"]["model_bits_per_message"] = float(real_bits.sum() / n_long)
    write_json(PARTS / "generate" / f"{sym}.json", out)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--dates", nargs="+", default=[])
    ap.add_argument("--tracks", nargs="+", default=["B", "A"])
    ap.add_argument("--track", default="B")
    ap.add_argument("--tbits", type=int, default=22)
    ap.add_argument("--acc", default="cold")
    ap.add_argument("--symbols", nargs="+", default=list(data.PANEL))
    ap.add_argument("--set", default="machinery")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--prime-only", action="store_true")
    a = ap.parse_args()
    if data.TEST_DATE in a.dates and not (HERE / "FROZEN.json").exists():
        sys.exit("the test day may only be run after FROZEN.json has been written")
    if data.TEST_DATE in a.dates:
        log = HERE / "test_day_log.jsonl"
        with log.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv[1:],
                                "cm_hash": cm_jit.CM_HASH}) + "\n")
    n_of = sizes(a.dates or [data.VAL_DATE], a.symbols)
    big_first = lambda t, d, s: -n_of[f"{d}_{s}"]                  # noqa: E731

    if a.cmd == "cold":
        tasks = [(s, d, t) for t in a.tracks for d in a.dates for s in a.symbols]
        tasks.sort(key=lambda x: big_first(x[2], x[1], x[0]))
        run_pool(task_cold, tasks, a.workers)
    elif a.cmd == "primed":
        tasks = [(s, t, tuple(a.dates)) for t in a.tracks for s in a.symbols]
        tasks.sort(key=lambda x: -sum(n_of[f"{d}_{x[0]}"] for d in a.dates))
        run_pool(task_primed, tasks, a.workers)
    elif a.cmd == "universal":
        warm_up()
        name = prime_universal(a.track, a.tbits)
        if not a.prime_only:
            tasks = [(name, s, d, a.track) for d in a.dates for s in a.symbols]
            tasks.sort(key=lambda x: big_first(x[3], x[2], x[1]))
            run_pool(task_universal, tasks, a.workers)
    elif a.cmd == "decode":
        tasks = [(a.acc, s, d, t) for t in a.tracks for d in a.dates for s in a.symbols]
        tasks.sort(key=lambda x: big_first(x[3], x[2], x[1]))
        run_pool(task_decode, tasks, a.workers)
    elif a.cmd == "ladder":
        tasks = [("ladder", f"I{k}", {"ladder": k}, s) for k in range(7) for s in a.symbols]
        tasks.sort(key=lambda x: -n_of[f"{data.VAL_DATE}_{x[3]}"])
        run_pool(task_variant, tasks, a.workers)
    elif a.cmd == "ablate":
        table = dict(MACHINERY, single_best={}) if a.set == "machinery" else RATES
        tasks = [("ablate", name, p, s) for name, p in table.items() for s in a.symbols]
        tasks.sort(key=lambda x: -n_of[f"{data.VAL_DATE}_{x[3]}"])
        run_pool(task_variant, tasks, a.workers)
    elif a.cmd == "refs":
        tasks = [(s, d) for d in a.dates for s in a.symbols]
        run_pool(task_refs, tasks, a.workers)
    elif a.cmd == "speed":
        run_speed(a.symbols if len(a.symbols) < 24 else ["INTC", "SPY", "AMZN", "SIRI"])
    elif a.cmd == "generate":
        run_generate()
    else:
        sys.exit("unknown command")


if __name__ == "__main__":
    main()
