"""Stage A, steps 1 and 2 (CPU): build the v2 token caches and prove each variant on whole symbol-days.

    s1_build_check.py NAME WORKERS VARIANT[,VARIANT...] DATE [DATE ...] [-- SYMBOL ...]

For every symbol-day (train and validation days only) and every variant ("p", "pcl", ...):

  v1 untouched   tokens.tokenize(stream) equals the cache under data/nn_tokens in tok, rawbits, feat,
                 ctx and chg (so a v2 model can be fed the cached v1 features).
  round trip     stream -> tokenize2 -> detokenize2 gives book.relabel_ids(stream) exactly (Track B);
                 its canonical events equal book.encode_canonical(stream), and
                 book.decode_canonical(mode="relative") of them gives the same stream. These are the
                 three checks experiments/03_neural/check_lossless.py makes for v1.
  serial decoder tokens2.decode_serial is handed the active symbols one at a time, has to name the slot
                 of each before it gets it, keeps its own book and price lists, and rebuilds the same
                 stream; the raw bits it asks for are the bits charged in rawbits, message by message.

Variants named in WRITE get their cache written (data/nn_tokens_v2/<variant>/..., tok and rawbits only)
and read back. Writes runs/lossless_NAME.json.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, load_stream, no_test_day, write_json
from lobzip import book, data
from lobzip.nn import prep, tokens as T, tokens2 as T2

WRITE = ("p", "pcl")            # the variants the GPU arms use


def one(args):
    sym, date, variants = args
    t0 = time.time()
    s = load_stream(sym, date)
    n = len(s["ts"])
    ref = book.relabel_ids(s)
    c0 = book.encode_canonical(s)
    z1 = T.tokenize(s)
    cached = prep.load_tokens(sym, date)
    row = {"symbol": sym, "date": date, "n": n,
           "v1_matches_cache": bool(all(np.array_equal(cached[k], z1[k]) for k in ("tok", "feat", "ctx", "chg"))
                                    and np.array_equal(cached["rawbits"], z1["rawbits"].astype(np.uint8))),
           "v1_raw_bits_per_message": float(z1["rawbits"].sum(dtype=np.float64) / n), "variants": {}}
    for name in variants:
        flags = T2.variant_flags(name)
        z = T2.from_v1(z1, flags)
        canon, strm = T2.detokenize2(z["tok"], z["rawv"], flags)
        r = {"stream_exact": bool(book.streams_equal(ref, strm)),
             "canonical_fields_equal": bool(all(np.array_equal(c0[k], canon[k]) for k in T.CANON_COLS if k != "price")),
             "via_decode_canonical_exact": bool(book.streams_equal(ref, book.decode_canonical(canon, mode="relative")))}
        try:
            r["serial_decoder_exact"] = bool(book.streams_equal(ref, T2.decode_serial(z["tok"], z["rawv"], z["rawbits"], flags)))
        except ValueError as exc:
            r["serial_decoder_exact"] = False
            r["serial_error"] = str(exc)
        if flags == 0:
            r["equals_v1_slots"] = bool(np.array_equal(z["tok"][:, T2.V1_COL], z1["tok"])
                                        and (z["tok"][:, list(T2.NEW_SLOTS)] == -1).all()
                                        and np.array_equal(z["rawbits"], z1["rawbits"]))
        r["features_are_v1"] = bool(z["feat"] is z1["feat"] and z["ctx"] is z1["ctx"] and z["chg"] is z1["chg"])
        r["active_slots_per_message"] = float((z["tok"] >= 0).sum() / n)
        r["raw_bits_per_message"] = float(z["rawbits"].sum(dtype=np.float64) / n)
        r["new_slot_uses"] = {T2.SLOT_NAMES[c]: int((z["tok"][:, c] >= 0).sum()) for c in T2.NEW_SLOTS}
        r["list_hits"] = {"lcache": int(((z["tok"][:, T2.S_LCACHE] >= 0) & (z["tok"][:, T2.S_LCACHE] < T2.LIST_MISS)).sum()),
                          "pcache": int(((z["tok"][:, T2.S_PCACHE] >= 0) & (z["tok"][:, T2.S_PCACHE] < T2.LIST_MISS)).sum())}
        if name in WRITE:
            out = prep.CACHE2 / name / sym / date
            prep._save(out / "tok.npy", z["tok"])
            prep._save(out / "rawbits.npy", z["rawbits"].astype(np.uint8))
            prep._save(prep.CACHE2 / "common" / sym / date / "refx.npy", z["refx"])
            back = prep.load_tokens(sym, date, variant=name)
            r["cache_reads_back"] = bool(np.array_equal(back["tok"], z["tok"]) and np.array_equal(back["rawbits"], z["rawbits"])
                                         and np.array_equal(back["refx"], z["refx"]) and np.array_equal(back["feat"], z1["feat"])
                                         and np.array_equal(back["ctx"], z1["ctx"]))
        row["variants"][name] = r
    row["sec"] = round(time.time() - t0, 1)
    return row


def good(r):
    return (r["stream_exact"] and r["canonical_fields_equal"] and r["via_decode_canonical_exact"]
            and r["serial_decoder_exact"] and r["features_are_v1"] and r.get("cache_reads_back", True)
            and r.get("equals_v1_slots", True))


if __name__ == "__main__":
    name, workers, variants = sys.argv[1], min(int(sys.argv[2]), 4), tuple(sys.argv[3].split(","))
    rest = sys.argv[4:]
    dates = [no_test_day(d) for d in (rest[:rest.index("--")] if "--" in rest else rest)]
    symbols = rest[rest.index("--") + 1:] if "--" in rest else list(data.PANEL)
    jobs = [(s, d, variants) for d in dates for s in symbols]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for row in ex.map(one, jobs):
            rows.append(row)
            print(row["symbol"], row["date"], row["n"], "v1 cache", row["v1_matches_cache"],
                  {k: good(v) for k, v in row["variants"].items()}, row["sec"], "s", flush=True)
    N = sum(r["n"] for r in rows)
    res = {"symbol_days": len(rows), "messages": N, "dates": dates, "symbols": symbols,
           "v1_matches_cache_everywhere": all(r["v1_matches_cache"] for r in rows),
           "v1_raw_bits_per_message": sum(r["v1_raw_bits_per_message"] * r["n"] for r in rows) / N, "variants": {}}
    for v in variants:
        rs = [(r["n"], r["variants"][v]) for r in rows]
        res["variants"][v] = {
            "all_exact": all(good(x) for _, x in rs),
            **{k: all(x[k] for _, x in rs) for k in ("stream_exact", "canonical_fields_equal", "via_decode_canonical_exact",
                                                     "serial_decoder_exact", "features_are_v1")},
            "cache_written": v in WRITE,
            "active_slots_per_message": sum(x["active_slots_per_message"] * n for n, x in rs) / N,
            "raw_bits_per_message": sum(x["raw_bits_per_message"] * n for n, x in rs) / N,
            "new_slot_uses": {k: sum(x["new_slot_uses"][k] for _, x in rs) for k in rs[0][1]["new_slot_uses"]},
            "list_hits": {k: sum(x["list_hits"][k] for _, x in rs) for k in ("lcache", "pcache")}}
    res["rows"] = rows
    write_json(RUNS / f"lossless_{name}.json", res)
    print({k: v for k, v in res.items() if k != "rows"})
