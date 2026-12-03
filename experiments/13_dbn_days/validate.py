# Author: Claude Code, 2026-12-01
"""Does a REAL vendor file convert to the stream we already have from Nasdaq's own file?

    validate.py --dbn FILE --symbol INTC --date 2019-12-30 [--symbology FILE] [--out REPORT.json]

This is the check that tests the READING of the vendor's documentation, which the tests in
tests/test_dbn.py cannot (there the vendor records are made by us). One symbol for one day
is a small download: get it first, run this, and only then download whole days.

What it does, in this order, printing as it goes:
  1. census    what is in the file for the symbol: records by action and side, the flag
               values, and every pattern of records that share one sequence number, with
               counts and a first example. This is printed even if nothing else works.
  1b. records  the records the converter's reading of the documentation PREDICTS for the
               reference stream, against the records in the file: counts by action and side,
               the first place where they stop being the same records, and, where they are
               the same records, every field that differs (which also answers what the
               vendor puts where the documentation is silent, e.g. the side of a Trade).
               Differences here in fields the converter does not use are not errors.
  2. convert   lobzip.scale.dbn.stream_from_records. If the records are refused, the reason
               and the records around the place are shown and the run ends with code 1.
  3. compare   the converted stream against the reference (the cached stream parsed from
               Nasdaq's file, reduced by lobzip.scale.dbn.vendor_view to what the vendor
               keeps), column by column: every KIND of difference with its count and first
               examples; rows that only one of the two has.
  4. assumptions  S1 to S8 of lobzip/scale/dbn.py, each CONFIRMED, NOT CONFIRMED or NOT
               EXERCISED (the day has no case of it), and what the vendor put in the fields
               the documentation leaves open.
  5. tokens    the tokenizer (schema v1 and v2 pcl) on both streams: equal or not, per slot.
  6. contract  on the converted stream: lobzip.book.check_derivable, tokens decode back to the
               stream, the book is empty at the end.
Exit code 0 only when the streams and the tokens are identical apart from the documented
differences (the dropped attribution). The report is saved as JSON.

The reference must be a day that was parsed from Nasdaq's own file. The validation day
2019-12-30 is the default. The test day is refused.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
OK = "identical apart from the documented differences"


def clock(ts_ns: int) -> str:
    """Nanoseconds since midnight -> HH:MM:SS.nnnnnnnnn."""
    s, ns = divmod(int(ts_ns), 10**9)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}.{ns:09d}"


def mpid_vocab():
    return np.array(json.loads((ROOT / "experiments/08_scale_up/assets/mpid_vocab.json").read_text())["codes"], np.int64)


# ----------------------------------------------------------------------------- 1. census

def census(rec: dict, date: str) -> dict:
    """What the vendor sent for the symbol (rec: the columns of lobzip.scale.dbn.REC_COLS)."""
    from lobzip import data

    n = len(rec["sequence"])
    if n == 0:
        return {"records": 0, "groups": {}}
    letters = lambda a: [chr(c) for c in a]
    act, side, seq = rec["action"], rec["side"], rec["sequence"]
    pair, pair_n = np.unique(act.astype(np.int64) * 256 + side, return_counts=True)
    flag, flag_n = np.unique(rec["flags"], return_counts=True)
    start = np.flatnonzero(np.concatenate([[True], seq[1:] != seq[:-1]]))
    length = np.diff(np.concatenate([start, [n]]))
    gid = np.repeat(np.arange(len(start)), length)
    pos = np.arange(n) - start[gid]
    key = np.zeros(len(start), np.int64)                  # the actions of a group, 8 bits each, first record lowest
    head = pos < 7
    np.add.at(key, gid[head], act[head].astype(np.int64) << (8 * pos[head]))
    key[length > 7] |= 1 << 62                            # longer than seven records
    kinds, first, count = np.unique(key, return_index=True, return_counts=True)
    midnight = data.midnight_utc_ns(date)
    groups = {}
    for kv, g, c in sorted(zip(kinds.tolist(), first.tolist(), count.tolist()), key=lambda r: -r[2]):
        name = ",".join(chr((kv >> (8 * i)) & 255) for i in range(7) if (kv >> (8 * i)) & 255) + \
            (",..." if kv >> 62 else "")
        rows = range(int(start[g]), int(start[g]) + min(int(length[g]), 7))
        groups[name] = {"count": c, "first": [
            {"time": clock(rec["ts_event"][i] - midnight), "sequence": int(seq[i]), "action": chr(act[i]),
             "side": chr(side[i]), "price": int(rec["price"][i]), "size": int(rec["size"][i]),
             "order_id": int(rec["order_id"][i]), "flags": int(rec["flags"][i])} for i in rows]}
    return {
        "records": n, "sequence_groups": len(start), "distinct_sequences": int(len(np.unique(seq))),
        "sequence_backsteps": int((np.diff(seq) < 0).sum()),
        "first_record": clock(rec["ts_event"][0] - midnight), "last_record": clock(rec["ts_event"][-1] - midnight),
        "by_action_and_side": {chr(p // 256) + chr(p % 256): int(c) for p, c in zip(pair.tolist(), pair_n.tolist())},
        "by_flags": {str(f): int(c) for f, c in zip(flag.tolist(), flag_n.tolist())},
        "groups": groups, "actions_seen": sorted(set(letters(np.unique(act)))),
    }


# ----------------------------------------------------------------------------- 1b. expected records

def expected_records(symbol, date, ref, instrument_id):
    """The records lobzip.scale.dbn EXPECTS the vendor to send for the reference stream (its
    reading of the documentation, run forwards) -> (columns, whether hidden trades were added)."""
    from lobzip import data
    from lobzip.scale import dbn

    hidden = None
    if (data.ITCH_DIR / date / "trades.parquet").exists():                  # the day's P and Q messages (panel symbols)
        t = data.load_trades(symbol, date)
        keep = (t["kind"] == "P") | (t["kind"] == "Q")
        hidden = {k: t[k][keep] for k in ("seq", "ts", "price", "size")}
    return dbn._columns(dbn.records_from_stream(ref, date, instrument_id, hidden_trades=hidden)), hidden is not None


def compare_records(exp: dict, act: dict, date: str, examples: int = 3) -> dict:
    """The expected records against the file's, field by field. This tests the reading of the
    documentation directly, also when the converter refuses the file."""
    from lobzip import data

    midnight = data.midnight_utc_ns(date)
    n_e, n_a = len(exp["sequence"]), len(act["sequence"])

    def kinds(r):
        key, count = np.unique(r["action"].astype(np.int64) * 256 + r["side"], return_counts=True)
        return {chr(k // 256) + chr(k % 256): int(c) for k, c in zip(key.tolist(), count.tolist())}

    def show(r, i):
        return {"time": clock(r["ts_event"][i] - midnight), "sequence": int(r["sequence"][i]), "action": chr(r["action"][i]),
                "side": chr(r["side"][i]), "price": int(r["price"][i]), "size": int(r["size"][i]),
                "order_id": int(r["order_id"][i]), "last_flag": bool(r["flags"][i] & 128)}
    ke, ka = kinds(exp), kinds(act)
    out = {"expected_records": n_e, "actual_records": n_a,
           "by_action_and_side": {k: {"expected": ke.get(k, 0), "actual": ka.get(k, 0)} for k in sorted(set(ke) | set(ka))},
           "fields": {}, "first_difference": None}
    n = min(n_e, n_a)
    same_shape = np.flatnonzero((exp["action"][:n] != act["action"][:n]) | (exp["order_id"][:n] != act["order_id"][:n]))
    if n_e != n_a or len(same_shape):                     # not the same records in the same order
        i = int(same_shape[0]) if len(same_shape) else n
        lo = max(i - 2, 0)
        out["first_difference"] = {"record": i, "expected": [show(exp, j) for j in range(lo, min(i + 4, n_e))],
                                   "actual": [show(act, j) for j in range(lo, min(i + 4, n_a))]}
    else:                                                 # the same records: which fields differ, on which action
        columns = {"sequence": (exp["sequence"], act["sequence"]), "ts_event": (exp["ts_event"], act["ts_event"]),
                   "side": (exp["side"], act["side"]), "price": (exp["price"], act["price"]),
                   "size": (exp["size"], act["size"]), "last_flag": (exp["flags"] & 128, act["flags"] & 128)}
        for name, (e, a) in columns.items():
            d = np.flatnonzero(e != a)
            for letter in np.unique(act["action"][d]).tolist():
                rows = d[act["action"][d] == letter]
                out["fields"][f"{name} on {chr(letter)} records"] = {
                    "count": int(len(rows)), "first": [{"expected": show(exp, j), "actual": show(act, j)} for j in rows[:examples]]}
    out["identical"] = out["first_difference"] is None and not out["fields"] and ke == ka
    return out


def print_records(r: dict, with_hidden: bool) -> None:
    print(f"  expected {r['expected_records']:,} records, the file has {r['actual_records']:,}"
          + ("" if with_hidden else " (no trades table for this symbol-day: hidden-order trades and crosses were not "
                                    "expected, so Trade-alone records count as extra)"))
    off = {k: v for k, v in r["by_action_and_side"].items() if v["expected"] != v["actual"]}
    print(f"  by action and side: {'as expected' if not off else off}")
    if r["first_difference"]:
        f = r["first_difference"]
        print(f"  the records stop being the expected ones (action, order id) at record {f['record']:,}:")
        for side in ("expected", "actual"):
            for row in f[side]:
                print(f"    {side:<8} {row}")
    for name, k in sorted(r["fields"].items(), key=lambda kv: -kv[1]["count"]):
        print(f"  {k['count']:>9,}  {name} differ")
        for ex in k["first"]:
            print(f"             expected {ex['expected']}\n             actual   {ex['actual']}")
    if r["identical"]:
        print("  the file's records are exactly the expected ones, field for field")


# ----------------------------------------------------------------------------- 3. compare

def _row(s, i) -> dict:
    from lobzip import data
    r = {k: int(s[k][i]) for k in data.STREAM_COLUMNS}
    r["type"], r["time"] = data.TYPE_CHARS[r["type"]], clock(r["ts"])
    return r


def _align(ref, conv):
    """Which row of the reference is which converted row -> (how, rows of ref, rows of conv)."""
    n_ref, n_conv = len(ref["ts"]), len(conv["ts"])
    if n_ref == n_conv and np.array_equal(ref["order_id"], conv["order_id"]):
        return "row by row", np.arange(n_ref), np.arange(n_conv)
    common, ia, ib = np.intersect1d(ref["seq"], conv["seq"], return_indices=True)
    if len(common) >= 0.5 * min(n_ref, n_conv):
        return "by seq", ia, ib

    def mention(s):                                       # (order id, its k-th row): the same in both if ids agree
        order = np.argsort(s["order_id"], kind="stable")
        ids = s["order_id"][order]
        k = np.arange(len(ids)) - np.searchsorted(ids, ids)
        out = np.empty(len(ids), np.int64)
        out[order] = ids * (1 << 22) + np.minimum(k, (1 << 22) - 1)
        return out
    common, ia, ib = np.intersect1d(mention(ref), mention(conv), return_indices=True)
    order = np.argsort(ia)
    return "by order id and its k-th row", ia[order], ib[order]


def compare_streams(ref: dict, conv: dict, examples: int = 3) -> dict:
    """Every kind of difference between two streams, with counts and first examples.

    A kind is "<column> differs on <TYPE> rows" or, for the type column, "type: X in the
    reference, Y converted". Rows are matched one to one when the two streams name the same
    orders in the same order; otherwise by `seq`, or, if `seq` does not match either, by
    (order id, k-th row of that order)."""
    from lobzip import data

    how, ia, ib = _align(ref, conv)
    n_ref, n_conv = len(ref["ts"]), len(conv["ts"])
    only_ref, only_conv = np.setdiff1d(np.arange(n_ref), ia), np.setdiff1d(np.arange(n_conv), ib)
    by_type = lambda s, rows: {data.TYPE_CHARS[t]: int(c) for t, c in zip(*np.unique(s["type"][rows], return_counts=True))}
    kinds = {}

    def add(name, where):
        kinds[name] = {"count": int(len(where)), "first": [{"reference": _row(ref, ia[i]), "converted": _row(conv, ib[i])}
                                                           for i in where[:examples]]}
    ref_type, conv_type = ref["type"][ia], conv["type"][ib]
    for col in data.STREAM_COLUMNS:
        differs = np.flatnonzero(ref[col][ia] != conv[col][ib])
        if not len(differs):
            continue
        if col == "type":
            code = ref_type[differs].astype(np.int64) * 8 + conv_type[differs]
            for c in np.unique(code).tolist():
                add(f"type: {data.TYPE_CHARS[c // 8]} in the reference, {data.TYPE_CHARS[c % 8]} converted",
                    differs[code == c])
        else:
            for t in np.unique(ref_type[differs]).tolist():
                add(f"{col} differs on {data.TYPE_CHARS[t]} rows", differs[ref_type[differs] == t])
    offset, offset_n = np.unique(conv["seq"][ib] - ref["seq"][ia], return_counts=True)
    top = np.argsort(-offset_n)[:5]
    return {
        "aligned": how, "reference_rows": n_ref, "converted_rows": n_conv, "rows_compared": int(len(ia)),
        "rows_only_in_reference": int(len(only_ref)), "rows_only_in_converted": int(len(only_conv)),
        "only_in_reference_by_type": by_type(ref, only_ref), "only_in_converted_by_type": by_type(conv, only_conv),
        "first_only_in_reference": [_row(ref, i) for i in only_ref[:examples]],
        "first_only_in_converted": [_row(conv, i) for i in only_conv[:examples]],
        "seq_minus_reference_seq": {str(int(offset[i])): int(offset_n[i]) for i in top},
        "kinds": kinds, "identical": not kinds and not len(only_ref) and not len(only_conv),
    }


def print_comparison(c: dict) -> None:
    print(f"  rows: reference {c['reference_rows']:,}, converted {c['converted_rows']:,}, matched {c['aligned']}: "
          f"{c['rows_compared']:,}; only in the reference {c['rows_only_in_reference']:,} "
          f"{c['only_in_reference_by_type'] or ''}; only converted {c['rows_only_in_converted']:,} "
          f"{c['only_in_converted_by_type'] or ''}")
    for side in ("reference", "converted"):
        for r in c[f"first_only_in_{side}"]:
            print(f"    only in the {side}: {r}")
    if not c["kinds"]:
        print("  no column differs on any matched row")
    for name, k in sorted(c["kinds"].items(), key=lambda kv: -kv[1]["count"]):
        print(f"  {k['count']:>9,}  {name}")
        for ex in k["first"]:
            print(f"             reference {ex['reference']}")
            print(f"             converted {ex['converted']}")
    print(f"  seq minus the reference's seq (most common values): {c['seq_minus_reference_seq']}")


# ----------------------------------------------------------------------------- 4. assumptions

def assumptions(cmp, stat, counts, ref, conv, date) -> list:
    """[tag, statement, verdict, evidence] for S1 to S8 of lobzip/scale/dbn.py."""
    from lobzip import data
    from lobzip.scale import dbn

    kinds = cmp["kinds"]
    some = lambda *parts: sorted(k for k in kinds if any(p in k for p in parts))
    rows_off = cmp["rows_only_in_reference"] + cmp["rows_only_in_converted"]
    t = ref["type"]
    n_d, n_x = int((t == data.T_D).sum()), int((t == data.T_X).sum())
    n_np = int(((t == data.T_C) & (ref["printable"] == 0)).sum())
    lo, _ = dbn.day_window(date)
    utc_midnight = (lo // dbn.DAY_NS + 1) * dbn.DAY_NS - lo                # 00:00 UTC of the next date, on our clock
    late_ref, late_conv = int((ref["ts"] >= utc_midnight).sum()), int((conv["ts"] >= utc_midnight).sum())
    verdict = lambda good, exercised=True: "NOT EXERCISED" if not exercised else "CONFIRMED" if good else "NOT CONFIRMED"
    out = [
        ["S1", "two ITCH messages never share a sequence number (so Cancel+Add = one replace, etc.)",
         verdict(rows_off == 0 and not some("type:")),
         f"rows without a partner: {rows_off}; type differences: {some('type:') or 'none'}"],
        ["S2", f"sequence + {dbn.SEQ_OFFSET} is the position in Nasdaq's file (seq)",
         verdict(not some("seq differs") and set(cmp["seq_minus_reference_seq"]) <= {"0"}),
         f"seq minus reference seq: {cmp['seq_minus_reference_seq']}"],
        ["S3", "ts_event is the ITCH timestamp", verdict(not some("ts differs")), f"{some('ts differs') or 'no ts difference'}"],
        ["S4", "price / 100,000 is the ITCH price", verdict(not [k for k in some("price differs") if "C rows" not in k]),
         f"{[k for k in some('price differs') if 'C rows' not in k] or 'no price difference outside C rows'}"],
        ["S5", "the Cancel of a delete has size = shares left (how D and X are told apart)",
         verdict(not some("type: D", "type: X", "size differs on D", "size differs on X"), n_d > 0 and n_x > 0),
         f"reference has {n_d:,} D and {n_x:,} X; {some('type: D', 'type: X', 'size differs on D', 'size differs on X') or 'all told apart correctly'}"],
        ["S6", "the execution price of a non-printable C is on its Fill record",
         verdict(not some("price differs on C", "printable differs", "type: C", "type: E"), n_np > 0),
         f"reference has {n_np:,} non-printable C; {some('price differs on C', 'printable differs', 'type: C', 'type: E') or 'all equal'}"],
        ["S7", "the instrument id does not change inside the Eastern day (records after 00:00 UTC are found)",
         verdict(late_ref == late_conv and cmp["rows_only_in_reference"] == 0, late_ref > 0),
         f"rows after 00:00 UTC: reference {late_ref:,}, converted {late_conv:,}; live at end {stat['live_at_end']}"],
        ["S8", "records with the snapshot flag are repeats and are dropped",
         verdict(rows_off == 0, counts.get("snapshot_records", 0) > 0),
         f"snapshot records in the file: {counts.get('snapshot_records', 0):,}"],
    ]
    return out


def open_points(stat, ref) -> dict:
    """What the vendor put where the documentation is silent (none of it is used for the stream)."""
    from lobzip import data
    execs = stat["execution"] + stat["execution_price_printable"]
    cancels = stat["delete"] + stat["partial_cancel"] + stat["replace"] + execs + stat["execution_price_nonprintable"]
    c_rows = np.flatnonzero((ref["type"] == data.T_C) & (ref["printable"] == 1))
    return {
        "Trade record of an execution, side": {"aggressor (as documented)": execs - stat["trade_side_none"] - stat["trade_side_not_aggressor"],
                                               "N": stat["trade_side_none"], "other": stat["trade_side_not_aggressor"]},
        "Trade record of an execution, order_id not 0": stat["trade_order_id_nonzero"],
        "Trade price differs from the Fill price": stat["trade_price_differs_from_fill"],
        "Trade size differs from the Fill size": stat["trade_size_differs_from_fill"],
        "Cancel records, price": {"the order's limit price": cancels - stat["cancel_price_undefined"] - stat["cancel_price_differs"],
                                  "undefined": stat["cancel_price_undefined"], "another price": stat["cancel_price_differs"]},
        "Cancel records with a side that is not the order's": stat["cancel_side_differs"],
        "Fill records with a side that is not the order's": stat["fill_side_differs"],
        "Cancel of a replace with size not the shares left": stat["replace_cancel_size_not_remaining"],
        "groups whose last record lacks the F_LAST flag": stat["group_without_last_flag"],
        "F_LAST on a record that is not the last of its group": stat["last_flag_inside_group"],
        "groups whose records differ in ts_event": stat["group_ts_differs"],
        "records flagged F_MAYBE_BAD_BOOK": stat["maybe_bad_book_records"],
        "action N records": stat["none_records"], "records out of sequence order in the file": stat["records_out_of_sequence"],
        "Trade records alone (hidden-order trades and crosses; dropped)": stat["trade_alone"],
        "... of those with a side": stat["trade_alone_with_side"], "... of those with an order id": stat["trade_alone_with_order_id"],
        "printable C in the reference (told from E only by a price off the order's limit)": int(len(c_rows)),
    }


# ----------------------------------------------------------------------------- 5. tokens, 6. contract

def compare_tokens(want, conv, raw_ref, vocab) -> dict:
    from lobzip.nn import schema as schema_mod
    from lobzip.scale import widepool

    out = {}
    for name, (schema, variant) in {"v1": ("v1", ""), "v2 pcl": ("v2", "pcl")}.items():
        try:
            zw, zc, zr = (widepool.tokenize(s, vocab, schema, variant) for s in (want, conv, raw_ref))
        except ValueError as exc:
            out[name] = {"identical": False, "error": str(exc)}
            continue

        def differences(za, zb):
            if len(za["tok"]) != len(zb["tok"]):
                return {"rows": f"{len(za['tok'])} against {len(zb['tok'])}"}
            d = {}
            for k in za:
                x = (za[k] != zb[k]).reshape(len(za[k]), -1)
                if x.any():
                    d[k] = {"rows": int(x.any(1).sum()), "columns": np.flatnonzero(x.any(0)).tolist()}
            return d
        slots = list(getattr(schema_mod.get(schema), "slot_names", ())) or None
        diff, documented = differences(zw, zc), differences(zr, zc)
        out[name] = {"identical": not diff, "messages": int(len(zc["tok"])), "arrays_that_differ": diff,
                     "against_the_unreduced_reference": documented, "slot_names": slots}
    return out


def contract(s, vocab) -> dict:
    """The checks of experiments/08_scale_up/awkward.py that concern a stream."""
    from lobzip import book
    from lobzip.nn import tokens as T

    r = {}
    try:
        d = book.check_derivable(s)
        bad = {k: v for k, v in d.items() if v and k not in ("c_at_resting_price", "live_at_end")}
        r["derivable"] = "ok" if not bad else f"columns disagree with the book: {bad}"
        r["live_at_end"], r["c_at_resting_price"] = d["live_at_end"], d["c_at_resting_price"]
        z = T.tokenize(s, vocab)
        _, back = T.detokenize(z["tok"], z["rawv"], vocab)
        r["tokens_decode_to_the_stream"] = bool(book.streams_equal(book.relabel_ids(s), back))
    except ValueError as exc:
        r["error"] = str(exc)
    r["ok"] = r.get("derivable") == "ok" and r.get("tokens_decode_to_the_stream") is True and r.get("live_at_end") == 0
    return r


# ----------------------------------------------------------------------------- main

def reference_stream(symbol, date, pack_dir):
    from lobzip import data
    from lobzip.scale import wide
    if pack_dir:
        return wide.Pack(date, pack_dir).read(symbol), f"pack in {pack_dir}"
    path = data.stream_path(symbol, date)
    if not path.exists():
        raise SystemExit(f"no reference stream {path}. The reference must come from Nasdaq's own file: a panel symbol "
                         f"on one of {data.DATES[:4]}, or give --reference-pack with a pack made from a raw day file.")
    return data.load_stream(symbol, date), str(path.relative_to(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dbn", required=True, help="the vendor's file (or folder) holding the symbol's day")
    p.add_argument("--symbol", default="INTC")
    p.add_argument("--date", default="2019-12-30", metavar="YYYY-MM-DD")
    p.add_argument("--symbology", default=None, help="symbology file, if the DBN header has no mapping")
    p.add_argument("--reference-pack", default=None, help="read the reference from a pack made from a raw ITCH file")
    p.add_argument("--out", default=None, help="the report (default: runs/validate_<symbol>_<date>.json)")
    a = p.parse_args(argv)

    from lobzip import data
    from lobzip.scale import dbn
    if a.date == data.TEST_DATE:
        raise SystemExit(f"{a.date} is the TEST day. It is not read here.")
    out_file = Path(a.out) if a.out else HERE / "runs" / f"validate_{a.symbol}_{a.date}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    ref, ref_source = reference_stream(a.symbol, a.date, a.reference_pack)
    report = {"symbol": a.symbol, "date": a.date, "dbn": str(a.dbn), "reference": ref_source,
              "seq_offset_assumed": dbn.SEQ_OFFSET}

    def finish(verdict, code):
        report["verdict"] = verdict
        out_file.write_text(json.dumps(report, indent=1))
        print(f"\nVERDICT: {verdict}\nreport: {out_file}")
        return code

    rec, counts = dbn.read_symbol(a.dbn, a.symbol, a.date, a.symbology)
    report["file_counts"], report["census"] = counts, census(rec, a.date)
    c = report["census"]
    print(f"1. CENSUS of {a.symbol} {a.date} (instrument id {counts['instrument_id']}): {c['records']:,} records, "
          f"{counts['snapshot_records']:,} snapshot records and {counts['outside_the_day']:,} records outside the "
          f"Eastern day were left out (all symbols of the file)")
    if c["records"] == 0:
        return finish("the file has no record of the symbol on that day", 1)
    print(f"  first {c['first_record']}, last {c['last_record']} Eastern; {c['sequence_groups']:,} groups of equal "
          f"sequence, {c['distinct_sequences']:,} distinct sequence numbers, {c['sequence_backsteps']} backsteps")
    print(f"  by action and side: {c['by_action_and_side']}")
    print(f"  by flags: {c['by_flags']}")
    for name, g in c["groups"].items():
        print(f"  {g['count']:>9,}  group {name}")
        for r in g["first"]:
            print(f"             {r}")

    print("\n1b. EXPECTED RECORDS (the reference stream through lobzip.scale.dbn.records_from_stream) against the file")
    expected, with_hidden = expected_records(a.symbol, a.date, ref, counts["instrument_id"])
    report["records"] = compare_records(expected, rec, a.date)
    report["records"]["hidden_trades_expected"] = with_hidden
    print_records(report["records"], with_hidden)

    print("\n2. CONVERT")
    try:
        conv, stat = dbn.stream_from_records(rec, a.date, f"{a.symbol} {a.date}")
    except ValueError as exc:
        report["conversion_error"] = str(exc)
        print(f"  REFUSED: {exc}")
        return finish("the converter refused the records (its reading of the documentation is wrong somewhere: see the "
                      "census and the reason)", 1)
    report["converter_counters"] = stat
    print(f"  {stat['messages']:,} messages from {stat['records']:,} records: "
          + ", ".join(f"{k} {stat[k]:,}" for k in dbn.STATS[dbn.ST_ADD:dbn.ST_TRADE_ALONE + 1]))

    want, lost = dbn.vendor_view(ref)
    report["documented_differences"] = lost
    print(f"\n3. COMPARE with the reference ({ref_source}; {len(ref['ts']):,} messages)")
    print(f"  documented differences, applied to the reference before comparing: {lost}")
    cmp = compare_streams(want, conv)
    report["streams"] = cmp
    print_comparison(cmp)

    print("\n4. ASSUMPTIONS")
    report["assumptions"] = assumptions(cmp, stat, counts, want, conv, a.date)
    for tag, text, verdict, evidence in report["assumptions"]:
        print(f"  {tag} {verdict:<14} {text}\n       {evidence}")
    report["open_points"] = open_points(stat, ref)
    print("  what the vendor put where the documentation is silent (not used for the stream):")
    for k, v in report["open_points"].items():
        print(f"       {k}: {v}")

    print("\n5. TOKENS")
    vocab = mpid_vocab()
    report["tokens"] = compare_tokens(want, conv, ref, vocab)
    for name, t in report["tokens"].items():
        print(f"  schema {name}: " + ("identical to the tokens of the reduced reference" if t["identical"] else
                                      f"DIFFERENT: {t.get('error') or t['arrays_that_differ']}"))
        print(f"       against the tokens of the reference as parsed (with attribution): "
              f"{t.get('against_the_unreduced_reference') or 'identical'}")

    print("\n6. CONTRACT on the converted stream")
    report["contract"] = contract(conv, vocab)
    print(f"  {report['contract']}")

    good = cmp["identical"] and all(t["identical"] for t in report["tokens"].values()) and report["contract"]["ok"]
    return finish(OK if good else "DIFFERENT from the reference: see the kinds of difference above", 0 if good else 1)


if __name__ == "__main__":
    sys.exit(main())
