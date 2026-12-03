"""CPU: token schema v2 on symbols it was never run on (task A of the check).

    a_awkward_v2.py run [WORKERS]            every symbol-day of the awkward sample -> runs/awkward_v2.json
    a_awkward_v2.py run [WORKERS] patched    the same with tokens2_patched (the proposed two-line fix)
                                             -> runs/awkward_v2_patched.json

The sample is experiment 08's: 231 non-panel symbol-days of the TRAIN day 2019-10-30, chosen to be
awkward (sub-dollar, four-digit prices, odd lots, leveraged funds, halted, warrants, a handful of
messages). Experiment 09 never tokenized a symbol outside the 24-symbol panel with v2.

Per symbol-day and variant (`pcl`, `p`), every step exact:
  tokenize2     tokens.tokenize -> tokens2.from_v1 does not raise; every class is inside its slot's range
  detokenize2   gives back book.relabel_ids(stream), and the canonical fields of book.encode_canonical;
                book.decode_canonical(mode="relative") of its canonical output gives the stream too
  serial        tokens2.decode_serial (fed one symbol at a time) gives back the stream; it also
                compares, message by message, the raw bits it reads with the raw bits charged
  rawcount      MY OWN count of the raw bits that follow from the classes of a row (the rule an
                arithmetic coder uses: dt octave, lesc, resc, size class, pesc, sub, mpid escape),
                per message and reporting group, equals `rawbits`
A step that fails is recorded with the first failing message and the state of the book before it,
and the later steps still run. Also recorded: raw bits by group for v1 / p / pcl, and the adaptive
order-0 codelength of each (evaluate.order0_bits: no network, cold, one table per slot), so that
the cost or saving of v2 on each class of symbol is visible without a model.

Also counted, from a plain replay of the book (independent of any decoder): how many messages carry
a price while the best price of the price's own side is BELOW ONE CENT (0 < best < 100), which is
the state the failures turned out to need.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b import AWK_DATE, BIG, E08, RUNS, write_json
from lobzip import book, data
from lobzip._jit import alloc
from lobzip.book import ERR_FULL, apply_message, best_price, book_find, grow_book, new_book, order_side
from lobzip.nn import tokens as T
from lobzip.nn.evaluate import order0_bits
from lobzip.scale import wide

VARIANTS = ("pcl", "p")
CANON_KEYS = ("dt", "type", "side", "off_same", "off_opp", "sub", "size", "ref_level", "ref_rank")
_RAW = T.raw_bits_table()


def vocab():
    return np.ascontiguousarray(T.default_mpid_vocab(), np.int64)


def raw_bits_from_classes(tok, T2):
    """(n, 8) raw bits per reporting group that follow from the classes of v2 rows alone: what a
    coder has to write after each slot. Written without looking at how tokens2 fills `rawbits`."""
    n = len(tok)
    out = np.zeros((n, 8), np.int64)
    col = lambda name: tok[:, T2.SLOT_NAMES.index(name)].astype(np.int64)
    octv = col("dt_oct")
    out[:, T.G_TIME] = _RAW["dt"][np.maximum(octv, 0)]
    for name in ("lesc", "resc"):                       # an octave class is its number of raw bits
        out[:, T.G_REF] += np.maximum(col(name), 0)
    size = col("size")
    out[:, T.G_SIZE] = np.where(size >= 0, _RAW["size"][np.maximum(size, 0)], 0)
    out[:, T.G_PRICE] = np.maximum(col("pesc"), 0) + np.where(col("sub") == 1, T.SUB_BITS, 0)
    out[:, T.G_MISC] = np.where(col("mpid") == T.MPID_ESC, T.MPID_BITS, 0)
    return out


@alloc
def _subcent_best_kernel(ts, typ, side, price, size, oid, old_oid, out):
    """out[0] = adds (A, F) whose own side's best is 1..99 (under a cent) before the message;
    out[1] = of those, adds more than 32 ticks better or more than 220 ticks deeper (v1's "far");
    out[2] = adds on an EMPTY own side while the other side's best is under a cent;
    out[3] = C and U messages whose own side's best is under a cent; out[4] = first such message + 1."""
    b = new_book(4096)
    for i in range(len(ts)):
        t = typ[i]
        s = -1
        if t <= 1:
            s = side[i]
        elif t >= 5:
            slot = book_find(b, old_oid[i] if t == 6 else oid[i])
            if slot >= 0:
                s = order_side(b, slot)
        if s >= 0:
            same = best_price(b, s)
            opp = best_price(b, 1 - s)
            hit = False
            if 0 < same < 100:
                hit = True
                if t <= 1:
                    out[0] += 1
                    off = (1 - 2 * s) * (same // 100 - price[i] // 100)
                    if off < -32 or off > 220:
                        out[1] += 1
                else:
                    out[3] += 1
            elif same == 0 and 0 < opp < 100 and t <= 1:
                hit = True
                out[2] += 1
            if hit and out[4] == 0:
                out[4] = i + 1
        st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == ERR_FULL:
            b = grow_book(b)
            st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            out[5] = i + 1
            return


def subcent_best(s):
    out = np.zeros(6, np.int64)
    _subcent_best_kernel(s["ts"], s["type"], s["side"], s["price"], s["size"], s["order_id"], s["old_order_id"], out)
    return {"adds_with_own_best_under_a_cent": int(out[0]), "of_which_far": int(out[1]),
            "adds_on_empty_side_with_other_best_under_a_cent": int(out[2]),
            "c_or_u_with_own_best_under_a_cent": int(out[3]),
            "first_such_message": int(out[4]) - 1, "replay_error_at": int(out[5]) - 1}


def describe(s, i):
    """Message i and the best prices before it (a plain replay), for a failure report."""
    b = book.replay(s, stop=i)
    return {"message": int(i), "type": "AFDXECU"[int(s["type"][i])], "side": int(s["side"][i]),
            "price": int(s["price"][i]), "size": int(s["size"][i]),
            "best_bid_before": int(best_price(b, 0)), "best_ask_before": int(best_price(b, 1)),
            "bid_levels_before": int(b[0]), "ask_levels_before": int(b[1])}


def _index_of(exc):
    """The message number in an error text of tokens2 ('... row 17 ...', '... message 17 ...')."""
    for w in str(exc).replace("(", " ").split():
        if w.isdigit():
            return int(w)
    return -1


def check_one(args):
    sym, patched = args
    if patched:
        import tokens2_patched as T2
    else:
        from lobzip.nn import tokens2 as T2
    s = wide.Pack(AWK_DATE, BIG / "awkward").read(sym)
    n = len(s["ts"])
    mv = vocab()
    ref = book.relabel_ids(s)
    c = book.encode_canonical(s)
    z1 = T.tokenize(s, mv)
    canon1, strm1 = T.detokenize(z1["tok"], z1["rawv"], mv)
    r = {"n": n, "v1_round_trip": bool(book.streams_equal(ref, strm1)),
         "v1_raw_bits": z1["rawbits"].sum(0, dtype=np.float64).tolist(),
         "v1_order0_bits": float(order0_bits(z1["tok"]).sum(dtype=np.float64)),
         "subcent_best": subcent_best(s), "variants": {}}
    for name in VARIANTS:
        flags = T2.variant_flags(name)
        v = {"steps": {}}
        r["variants"][name] = v
        step = v["steps"]
        try:
            z = T2.from_v1(z1, flags, mv)
        except ValueError as exc:
            i = _index_of(exc)
            step["tokenize2"] = {"error": str(exc), "first": describe(s, i) if i >= 0 else None}
            continue
        tok = z["tok"]
        inside = bool((tok.max(0) < np.array(T2.VOCAB)).all() and (tok >= -1).all()) if n else True
        step["tokenize2"] = "ok" if inside else {"error": "a class outside its slot's range"}
        try:
            canon, strm = T2.detokenize2(tok, z["rawv"], flags, mv)
            d = book.first_difference(ref, strm)
            dc = [k for k in CANON_KEYS if not np.array_equal(c[k], canon[k])]
            d2 = book.first_difference(ref, book.decode_canonical(canon, mode="relative"))
            if d is None and not dc and d2 is None:
                step["detokenize2"] = "ok"
            else:
                step["detokenize2"] = {"error": f"differs: stream {d}, canonical fields {dc}, via canonical {d2}"}
        except ValueError as exc:
            i = _index_of(exc)
            step["detokenize2"] = {"error": str(exc), "first": describe(s, i) if i >= 0 else None}
        try:
            strm = T2.decode_serial(tok, z["rawv"], z["rawbits"], flags, mv)
            d = book.first_difference(ref, strm)
            step["serial"] = "ok" if d is None else {"error": f"decoded stream differs at {d}",
                                                      "first": describe(s, int(d[1]))}
        except ValueError as exc:
            i = _index_of(exc)
            step["serial"] = {"error": str(exc), "first": describe(s, i) if 0 <= i < n else None}
        mine = raw_bits_from_classes(tok, T2)
        rb = np.asarray(z["rawbits"]).astype(np.int64)
        diff = np.flatnonzero((mine != rb).any(1))
        step["rawcount"] = "ok" if not len(diff) else {"error": f"{len(diff)} messages: raw bits by class differ from rawbits",
                                                       "first": describe(s, int(diff[0]))}
        v["raw_bits"] = z["rawbits"].sum(0, dtype=np.float64).tolist()
        v["order0_bits"] = float(order0_bits(tok).sum(dtype=np.float64))
        v["active_slots"] = int((tok >= 0).sum())
        cnt = lambda nm: int((tok[:, T2.SLOT_NAMES.index(nm)] >= 0).sum())
        v["slot_counts"] = {nm: cnt(nm) for nm in ("lcache", "pmove", "pcache", "pcents", "pesc", "lesc", "sub")}
        v["pmove_escapes"] = int((tok[:, T2.S_PMOVE] >= T2.PMOVE_NEG).sum())
        v["pcache_hits"] = int(((tok[:, T2.S_PCACHE] >= 0) & (tok[:, T2.S_PCACHE] < T2.LIST_MISS)).sum())
        v["lcache_hits"] = int(((tok[:, T2.S_LCACHE] >= 0) & (tok[:, T2.S_LCACHE] < T2.LIST_MISS)).sum())
        v["ok"] = all(x == "ok" for x in step.values())
    r["ok"] = all(v.get("ok", False) for v in r["variants"].values())
    return sym, r


def run(workers, patched):
    from concurrent.futures import ProcessPoolExecutor

    sample = json.loads((E08 / "runs" / "awkward_sample.json").read_text())["sample"]
    pack = wide.Pack(AWK_DATE, BIG / "awkward")
    symbols = sorted(pack.symbols, key=lambda x: pack.n(x))
    check_one((symbols[0], patched))                          # compile once, before the workers start
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        results = dict(ex.map(check_one, [(x, patched) for x in symbols], chunksize=2))
    G = T.GROUPS
    per_class = {}
    for sym, classes in sample.items():
        if sym not in results:
            continue
        r = results[sym]
        for cls in classes:
            row = per_class.setdefault(cls, {"symbol_days": 0, "messages": 0, "passed": {v: 0 for v in VARIANTS},
                                             "failed": {v: [] for v in VARIANTS},
                                             "v1_raw": np.zeros(8), "v1_o0": 0.0,
                                             **{f"{v}_raw": np.zeros(8) for v in VARIANTS},
                                             **{f"{v}_o0": 0.0 for v in VARIANTS}, "n_with_tokens": {v: 0 for v in VARIANTS}})
            row["symbol_days"] += 1
            row["messages"] += r["n"]
            for v in VARIANTS:
                rv = r["variants"][v]
                if rv.get("ok"):
                    row["passed"][v] += 1
                else:
                    row["failed"][v].append(sym)
                if "raw_bits" in rv:
                    row["n_with_tokens"][v] += r["n"]
                    row[f"{v}_raw"] += np.array(rv["raw_bits"])
                    row[f"{v}_o0"] += rv["order0_bits"]
            row["v1_raw"] += np.array(r["v1_raw_bits"])
            row["v1_o0"] += r["v1_order0_bits"]
    table = {}
    for cls, row in per_class.items():
        m = max(row["messages"], 1)
        t = {"symbol_days": row["symbol_days"], "messages": row["messages"], "passed": row["passed"],
             "failed": row["failed"],
             "v1_raw_bpm": round(float(row["v1_raw"].sum() / m), 4),
             "v1_raw_bpm_by_group": {g: round(float(x / m), 4) for g, x in zip(G, row["v1_raw"])},
             "v1_order0_plus_raw_bpm": round(float((row["v1_o0"] + row["v1_raw"].sum()) / m), 4)}
        for v in VARIANTS:
            assert row["n_with_tokens"][v] == row["messages"], "a symbol could not be tokenized: per-class sums are partial"
            t[f"{v}_raw_bpm"] = round(float(row[f"{v}_raw"].sum() / m), 4)
            t[f"{v}_raw_bpm_by_group"] = {g: round(float(x / m), 4) for g, x in zip(G, row[f"{v}_raw"])}
            t[f"{v}_minus_v1_raw_bpm"] = round(float((row[f"{v}_raw"].sum() - row["v1_raw"].sum()) / m), 4)
            t[f"{v}_order0_plus_raw_bpm"] = round(float((row[f"{v}_o0"] + row[f"{v}_raw"].sum()) / m), 4)
            t[f"{v}_minus_v1_order0_plus_raw_bpm"] = round(
                float((row[f"{v}_o0"] + row[f"{v}_raw"].sum() - row["v1_o0"] - row["v1_raw"].sum()) / m), 4)
        table[cls] = t
    failed = {s: {v: {k: x for k, x in r["variants"][v]["steps"].items() if x != "ok"} for v in VARIANTS
                  if not r["variants"][v].get("ok")} for s, r in results.items() if not r["ok"]}
    out = {"date": AWK_DATE, "tokens2": "tokens2_patched (proposed fix)" if patched else "lobzip.nn.tokens2 as it is",
           "symbol_days": len(results), "messages": int(sum(r["n"] for r in results.values())),
           "v1_round_trip_all": all(r["v1_round_trip"] for r in results.values()),
           "passed_every_step": {v: sum(bool(r["variants"][v].get("ok")) for r in results.values()) for v in VARIANTS},
           "failed": failed, "per_class": table, "wall_seconds": round(time.time() - t0, 1), "workers": workers,
           "per_symbol": {s: {"classes": sample[s], **r} for s, r in results.items()}}
    write_json(RUNS / ("awkward_v2_patched.json" if patched else "awkward_v2.json"), out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_symbol", "per_class", "failed")}, indent=1))
    print("failed symbol-days:", len(failed))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, len(sys.argv) > 3 and sys.argv[3] == "patched")
    else:
        print(__doc__)
