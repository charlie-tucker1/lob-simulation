"""CPU: does the pipeline survive symbols it was never written for?

    awkward.py select              choose the sample from the counts of one train day -> runs/awkward_sample.json
    awkward.py convert             one pass over the raw file -> data/wide/awkward/streams_<date>.pack
    awkward.py check [WORKERS]     the losslessness contract on every sampled symbol-day -> runs/awkward_results.json
    awkward.py lobster             an independent book (itch2parquet lobster) for a subset -> runs/awkward_lobster.json

The sample is deliberately unrepresentative: sub-dollar stocks quoted in steps of $0.0001,
the highest-priced stocks, leveraged and inverse funds, the least active symbols of a
2,000-symbol universe, symbols halted that day, Nasdaq's test symbols, odd share classes
(warrants, rights, units, preferreds), round lots other than 100, issuers flagged deficient
or bankrupt, the busiest non-panel symbols, and symbols with a handful of messages.

The contract, per symbol-day (every step must hold exactly, there is no tolerance):
  stream    the parser's rows pass lobzip.data._check_stream (types, sides, feed order, times)
  derivable lobzip.book.check_derivable: the columns a codec does not send follow from the book
  canonical encode_canonical -> decode_canonical gives back the stream (Track A, with the ids)
            and its relabelled form (Track B), in both decoding modes
  tokens    tokenize -> detokenize gives back the relabelled stream and the canonical fields
  empty     the book is empty after the last message of the day
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from lobzip import book, data
from lobzip.scale import universe, wide

DATE = "2019-10-30"                         # a train day
PACKS = data.DATA_DIR / "wide" / "awkward"
RUNS = HERE / "runs"
LEVERAGED = ("TQQQ SQQQ UVXY TVIX SPXL SPXS UPRO SPXU TNA TZA FAS FAZ LABU LABD JNUG JDST NUGT DUST SOXL SOXS "
             "UGAZ DGAZ UCO SCO QID QLD SSO SDS TMF TMV UWT DWT ERX ERY YINN YANG TECL TECS VXX SVXY").split()
HIGH_PRICED = ("NVR SEB MKL AZO GOOG CABO WTM MTD CMG GHC TDG ISRG BH.A ATRI NWLI FCNCA MELI EQIX CHTR BLK "
               "SHW ORLY").split()


def mpid_vocab():
    return np.array(json.loads((HERE / "assets" / "mpid_vocab.json").read_text())["codes"], np.int64)


def select():
    c = universe.load_counts(DATE)
    info, count = c["info"], dict(map(tuple, c["per_symbol"]))
    adds = lambda v: v["by_type"]["A"] + v["by_type"]["F"]
    by_count = [s for s, _ in c["per_symbol"] if s not in data.PANEL]
    real = [s for s in by_count if info[s]["authenticity"] == "P"]
    classes = {
        # more than half of the adds are not on a whole cent: only allowed below $1
        "sub_dollar": [s for s in real if adds(info[s]) > 200 and info[s]["subcent_adds"] >= 0.5 * adds(info[s])][:30],
        "high_priced": [s for s in HIGH_PRICED if s in count],
        "leveraged": [s for s in LEVERAGED if s in count] + [s for s in real if (info[s]["etp_leverage"] or 0) > 1
                                                             or info[s]["inverse"] == "Y"],
        "least_active_of_top_2000": universe.fix_universe(2000)["symbols"][-40:],
        "halted": [s for s in real if info[s]["halts"]],
        "test_symbol": [s for s in by_count if info[s]["authenticity"] == "T"],
        "round_lot_not_100": [s for s in real if info[s]["round_lot_size"] != 100],
        "financial_status_flag": [s for s in real if info[s]["financial_status"] in "EHGQ"],
        "odd_share_class": [s for cls in "WRUV" for s in [x for x in real if info[x]["issue_classification"] == cls][:5]],
        "busiest_non_panel": real[:15],
        "fewest_messages": real[-10:],
    }
    sample = {}
    for name, symbols in classes.items():
        for s in dict.fromkeys(symbols):
            sample.setdefault(s, []).append(name)
    out = {"date": DATE, "n_symbol_days": len(sample), "class_sizes": {k: len(set(v)) for k, v in classes.items()},
           "messages": int(sum(count[s] for s in sample)), "sample": sample}
    (RUNS / "awkward_sample.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "sample"}, indent=1))


def convert():
    sample = json.loads((RUNS / "awkward_sample.json").read_text())["sample"]
    index = wide.convert_day(DATE, list(sample), pack_dir=PACKS)
    print("absent:", index["absent"], "failed:", index["failed"])


def check_one(sym):
    """Every step of the contract for one symbol-day. A step that raises is recorded with the
    message of the exception, and the later steps still run where they can."""
    from lobzip.nn import tokens as T

    s = wide.Pack(DATE, PACKS).read(sym)
    n = len(s["ts"])
    add = s["type"] <= data.T_F
    r = {"n": n, "median_add_price": float(np.median(s["price"][add]) / 1e4) if add.any() else None,
         "max_price": float(s["price"].max() / 1e4), "min_price": float(s["price"].min() / 1e4),
         "subcent_share": round(float((s["price"][add] % data.TICK != 0).mean()), 4) if add.any() else None,
         "max_size": int(s["size"].max()), "steps": {}}
    step = r["steps"]
    try:
        d = book.check_derivable(s)
        r["live_at_end"] = d["live_at_end"]
        bad = {k: v for k, v in d.items() if v and k not in ("c_at_resting_price", "live_at_end")}
        step["derivable"] = "ok" if not bad else f"columns disagree with the book: {bad}"
        step["empty_at_end"] = "ok" if d["live_at_end"] == 0 else f"{d['live_at_end']} orders still live after the last message"
    except ValueError as exc:
        step["derivable"] = f"error: {exc}"
    c = None
    try:
        c, cinfo = book.encode_canonical(s, return_info=True)
        r.update(max_live_orders=cinfo["max_live_orders"], max_levels=cinfo["max_levels"], walk_max=cinfo["walk_max"])
        relabelled = book.relabel_ids(s)
        worst = None
        for mode, fields in (("price", book.DECODE_FIELDS_PRICE), ("relative", book.DECODE_FIELDS_RELATIVE)):
            minimal = {k: c[k] for k in fields}
            worst = worst or book.first_difference(s, book.decode_canonical(minimal, c["new_id"], mode=mode))
            worst = worst or book.first_difference(relabelled, book.decode_canonical(minimal, mode=mode))
        step["canonical"] = "ok" if worst is None else f"round trip differs at {worst}"
    except ValueError as exc:
        step["canonical"] = f"error: {exc}"
    try:
        t0 = time.perf_counter()
        z = T.tokenize(s, mpid_vocab())
        r["tokenize_sec"] = round(time.perf_counter() - t0, 4)
        canon, strm = T.detokenize(z["tok"], z["rawv"], mpid_vocab())
        ok = book.streams_equal(book.relabel_ids(s), strm) and (z["tok"].max(0) < np.array(T.VOCAB)).all()
        if c is not None:
            ok = ok and all(np.array_equal(c[k], canon[k]) for k in
                            ("dt", "type", "side", "off_same", "off_opp", "sub", "size", "ref_level", "ref_rank"))
        step["tokens"] = "ok" if ok else "tokenize -> detokenize does not give the stream back"
        tok = z["tok"]
        priced = tok[:, T.S_SUB] >= 0
        f_rows = tok[:, T.S_TYPE] == data.T_F
        r["token_stats"] = {
            "raw_bits_per_message": round(float(z["rawbits"].sum() / max(n, 1)), 3),
            "raw_bits_by_group": dict(zip(T.GROUPS, (z["rawbits"].sum(0) / max(n, 1)).round(3).tolist())),
            "price_escape_share": round(float((tok[:, T.S_PESC] >= 0).sum() / max(priced.sum(), 1)), 4),
            "sub_cent_share": round(float((tok[:, T.S_SUB] == 1).sum() / max(priced.sum(), 1)), 4),
            "size_escape_share": round(float((tok[:, T.S_SIZE] >= T.SIZE_ESC0).sum() / max((tok[:, T.S_SIZE] >= 0).sum(), 1)), 4),
            "level_escape_share": round(float((tok[:, T.S_LEVEL] == T.LEVEL_ESC).sum() / max((tok[:, T.S_LEVEL] >= 0).sum(), 1)), 4),
            "f_messages": int(f_rows.sum()),
            "mpid_escapes": int((tok[:, T.S_MPID] == T.MPID_ESC).sum()),
        }
    except ValueError as exc:
        step["tokens"] = f"error: {exc}"
    r["ok"] = all(v == "ok" for v in step.values())
    return sym, r


def check(workers):
    from concurrent.futures import ProcessPoolExecutor

    meta = json.loads((RUNS / "awkward_sample.json").read_text())
    sample = meta["sample"]
    pack = wide.Pack(DATE, PACKS)
    check_one(next(iter(pack.symbols)))                      # compile once, before the workers start
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        results = dict(ex.map(check_one, list(pack.symbols), chunksize=4))
    per_class = {}
    for sym, classes in sample.items():
        for cls in classes:
            row = per_class.setdefault(cls, {"symbol_days": 0, "passed": 0, "no_stream": [], "failed": {}})
            row["symbol_days"] += 1
            if sym not in results:
                row["no_stream"].append(sym)
            elif results[sym]["ok"]:
                row["passed"] += 1
            else:
                row["failed"][sym] = {k: v for k, v in results[sym]["steps"].items() if v != "ok"}
    n_tok = sum(r["n"] for r in results.values() if "tokenize_sec" in r)
    sec_tok = sum(r["tokenize_sec"] for r in results.values() if "tokenize_sec" in r)
    out = {"date": DATE, "symbol_days_sampled": len(sample), "with_a_stream": len(results),
           "absent_from_the_day_or_no_messages": pack.index["absent"], "stream_check_failed": pack.index["failed"],
           "passed_every_step": sum(r["ok"] for r in results.values()),
           "failed_some_step": {s: r["steps"] for s, r in results.items() if not r["ok"]},
           "messages": int(sum(r["n"] for r in results.values())),
           "tokenize_messages_per_sec_per_core": round(n_tok / sec_tok), "workers": workers,
           "wall_seconds": round(time.time() - t0, 1), "per_class": per_class,
           "feed_stats": pack.index["feed_stats"], "per_symbol": {s: {"classes": sample[s], **r} for s, r in results.items()}}
    (RUNS / "awkward_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_symbol"}, indent=1))


def lobster():
    """An independent book for a subset: itch2parquet's own C++ book writes LOBSTER-format files
    (09:30 to 16:00, ten levels after every event) and lobzip.validate compares every row with
    our book. Three symbols per class, the smaller ones (the files are one row per event)."""
    import subprocess

    from lobzip import validate

    meta = json.loads((RUNS / "awkward_sample.json").read_text())
    res = json.loads((RUNS / "awkward_results.json").read_text())["per_symbol"]
    pack = wide.Pack(DATE, PACKS)
    chosen = {}
    for sym, classes in meta["sample"].items():
        for cls in classes:
            got = chosen.setdefault(cls, [])
            if sym in res and 300 <= res[sym]["n"] <= 400_000 and len(got) < 3 and sym not in sum(chosen.values(), []):
                got.append(sym)
    symbols = sorted(set(sum(chosen.values(), [])))
    out_dir = data.DATA_DIR / "wide" / "awkward" / "lobster" / DATE
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    subprocess.run([str(data.ITCH2PARQUET), "lobster", str(universe.raw_file(DATE)), str(out_dir),
                    "--symbols", ",".join(symbols), "--levels", "10"], check=True, stdout=subprocess.DEVNULL)
    export_sec = time.time() - t0
    data.LOBSTER_DIR = out_dir.parent                      # lobzip.validate looks the files up through these two
    data.load_stream = lambda symbol, date, rebuild=False: pack.read(symbol)
    rows, clean = {}, 0
    for sym in symbols:
        if not data.lobster_paths(DATE, sym)[0].exists():
            rows[sym] = {"error": "no LOBSTER file was written"}
            continue
        try:
            r = validate.validate_lobster(DATE, symbol=sym)
            r["clean"] = (r["rows_compared"] == r["lobster_rows"] and r["book_rows_differ"] == 0
                          and r["message_rows_differ"] == 0 and r["time_rows_differ"] == 0)
        except Exception as exc:                            # noqa: BLE001  (recorded, not hidden)
            r = {"error": f"{type(exc).__name__}: {exc}", "clean": False}
        clean += bool(r.get("clean"))
        rows[sym] = r
    out = {"date": DATE, "symbols": len(symbols), "clean": clean, "export_seconds": round(export_sec, 1),
           "chosen": chosen, "lobster_rows_compared": int(sum(r.get("rows_compared", 0) for r in rows.values())),
           "per_symbol": rows}
    (RUNS / "awkward_lobster.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_symbol"}, indent=1))
    print({s: r for s, r in rows.items() if not r.get("clean")})


if __name__ == "__main__":
    RUNS.mkdir(exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "select":
        select()
    elif cmd == "convert":
        convert()
    elif cmd == "check":
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "lobster":
        lobster()
    else:
        print(__doc__)
