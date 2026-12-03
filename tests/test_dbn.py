# Author: Claude Code, 2026-12-01
"""Tests of lobzip.scale.dbn (vendor MBO records -> streams and packs) without any vendor data.

The main test is an INVERSION test. A real stream (parsed from Nasdaq's own day file, cached
on disk) is turned into the MBO records the vendor would have sent for it, according to the
mapping written at the top of lobzip/scale/dbn.py (`records_from_stream`). The converter then
has to give the stream back, field for field, apart from the one documented loss (the MPID
attribution, counted). This proves that the converter is the exact inverse of that reading of
the vendor's documentation. It does NOT prove that the reading is right: the records here
were made by us. Only a real vendor file can show that
(experiments/13_dbn_days/validate.py, not run yet: no vendor data exists on this machine).

Nothing here reads the test day or a raw day file, and nothing touches the network.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from lobzip import book, data
from lobzip.scale import dbn, wide

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments" / "13_dbn_days"
# liquid; high-priced; a third of the messages are replaces; the symbol-day validate.py will buy; sub-$10 stock
CASES = (("SPY", "2019-08-30"), ("AMZN", "2019-10-30"), ("BKNG", "2019-12-30"), ("INTC", "2019-12-30"),
         ("SIRI", "2019-07-30"))
IDS = {"SPY": 7411, "AMZN": 310, "BKNG": 1021, "INTC": 4026, "SIRI": 7230, "MU": 5120}     # made up


def _load(module):
    if not (EXP / f"{module}.py").exists():
        pytest.skip(f"experiments/13_dbn_days/{module}.py is not in this repository")
    spec = importlib.util.spec_from_file_location(f"dbn13_{module}", EXP / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hidden(symbol, date):
    """The day's P (hidden order) and Q (cross) trades of a symbol: not in the stream."""
    t = data.load_trades(symbol, date)
    keep = (t["kind"] == "P") | (t["kind"] == "Q")
    return {k: t[k][keep] for k in ("seq", "ts", "price", "size")}


def _convert(rec, date, tag="test"):
    """Structured records -> (stream, counters), through the day filter, as convert_day does."""
    counts = {}
    keep = dbn.select_records(rec, date, counts)
    s, stat = dbn.stream_from_records(dbn._columns(rec[keep]), date, tag)
    return s, {**stat, **counts}


def _assert_same(a, b):
    for k in data.STREAM_COLUMNS:
        assert a[k].dtype == b[k].dtype == wide.DTYPES[k], k
        assert np.array_equal(a[k], b[k]), (k, book.first_difference(a, b, columns=data.STREAM_COLUMNS))


def _prefix(symbol, date, n):
    return {k: v[:n].copy() for k, v in data.load_stream(symbol, date).items()}


# ---------------------------------------------------------------- the record layout

def test_record_layout_is_the_vendors():
    d = pytest.importorskip("databento_dbn")
    theirs = np.dtype(d.MBOMsg._dtypes)
    assert theirs.names == dbn.MBO_DTYPE.names and theirs.itemsize == dbn.MBO_DTYPE.itemsize == 56
    assert all(theirs.fields[n][1] == dbn.MBO_DTYPE.fields[n][1] for n in theirs.names)           # same offsets
    assert (d.F_LAST, d.F_SNAPSHOT, d.F_BAD_TS_RECV, d.F_MAYBE_BAD_BOOK) == \
        (dbn.F_LAST, dbn.F_SNAPSHOT, dbn.F_BAD_TS_RECV, dbn.F_MAYBE_BAD_BOOK)
    assert d.UNDEF_PRICE == dbn.UNDEF_PRICE and d.FIXED_PRICE_SCALE == dbn.PRICE_DIV * data.PRICE_SCALE
    msg = d.MBOMsg(publisher_id=2, instrument_id=4026, ts_event=1577692800000000123, order_id=987654321,
                   price=59_870_000_000, size=300, action=d.Action.CANCEL, side=d.Side.ASK,
                   ts_recv=1577692800000180123, flags=d.F_LAST, channel_id=0, ts_in_delta=180000, sequence=4242)
    r = np.frombuffer(bytes(msg), dbn.MBO_DTYPE)[0]
    assert (r["rtype"], r["length"], r["instrument_id"], r["order_id"], r["price"], r["size"], r["sequence"]) == \
        (dbn.RTYPE_MBO, 14, 4026, 987654321, 59_870_000_000, 300, 4242)
    assert (r["action"], r["side"], r["flags"]) == (dbn.A_CANCEL, dbn.V_ASK, dbn.F_LAST)
    assert r["ts_event"] == 1577692800000000123 and r["ts_recv"] == 1577692800000180123


def test_day_window_follows_eastern_time():
    lo, hi = dbn.day_window("2019-12-30")                 # winter: UTC-5
    assert lo == 1577682000 * 10**9 and hi - lo == dbn.DAY_NS
    lo, hi = dbn.day_window("2019-07-30")                 # summer: UTC-4
    assert lo == 1564459200 * 10**9 and hi - lo == dbn.DAY_NS
    lo, hi = dbn.day_window("2019-11-03")                 # the clocks go back: a 25-hour day
    assert hi - lo == 25 * 3600 * 10**9


# ---------------------------------------------------------------- the inversion test

@pytest.mark.parametrize("symbol,date", CASES)
def test_inverse_then_convert_gives_the_stream_back(have_data, symbol, date):
    s = data.load_stream(symbol, date)
    hidden = _hidden(symbol, date)
    rec = dbn.records_from_stream(s, date, IDS[symbol], hidden_trades=hidden)
    out, stat = _convert(rec, date, f"{symbol} {date}")
    want, lost = dbn.vendor_view(s)
    _assert_same(out, want)
    # the documented, counted difference from the stream of Nasdaq's own file: attribution only
    n_f = int((s["type"] == data.T_F).sum())
    assert lost == {"attribution": n_f, "mpid_nonzero": n_f, "cancel_to_zero": 0, "c_at_resting_price": 0}
    differs = {k: int((out[k] != s[k]).sum()) for k in data.STREAM_COLUMNS}
    assert differs == {**dict.fromkeys(data.STREAM_COLUMNS, 0), "type": n_f, "mpid": n_f}
    # every message kind was in the sample, and each was rebuilt as often as it occurs
    t = s["type"]
    count = lambda mask: int(mask.sum())
    assert stat["add"] == count(t <= data.T_F) and stat["delete"] == count(t == data.T_D)
    assert stat["partial_cancel"] == count(t == data.T_X) and stat["execution"] == count(t == data.T_E)
    assert stat["execution_price_printable"] == count((t == data.T_C) & (s["printable"] == 1))
    assert stat["execution_price_nonprintable"] == count((t == data.T_C) & (s["printable"] == 0))
    assert stat["replace"] == count(t == data.T_U)
    assert stat["trade_alone"] == count(hidden["size"] > 0) > 0
    assert min(stat[k] for k in ("add", "delete", "partial_cancel", "execution", "execution_price_printable",
                                 "execution_price_nonprintable", "replace")) > 0 and n_f > 0
    assert stat["records"] == len(rec) and stat["messages"] == len(s["ts"]) and stat["live_at_end"] == 0
    # no vendor field that is only compared disagreed with our book
    assert all(stat[k] == 0 for k in dbn.STATS[dbn.ST_CLEAR_EMPTY:dbn.ST_LIVE_AT_END])


def test_points_the_documentation_leaves_open_do_not_change_the_stream(have_data):
    """The side on the Trade record of an execution and the price on a Cancel record are not
    used: whatever the vendor puts there, the stream is the same and a counter says so."""
    symbol, date = "BKNG", "2019-12-30"
    s = data.load_stream(symbol, date)
    want, _ = dbn.vendor_view(s)
    n_exec = int(((s["type"] == data.T_E) | ((s["type"] == data.T_C) & (s["printable"] == 1))).sum())
    for kw, counter, expect in (({"trade_side": "none"}, "trade_side_none", n_exec),
                                ({"trade_side": "resting"}, "trade_side_not_aggressor", n_exec),
                                ({"cancel_price": "undef"}, "cancel_price_undefined",
                                 int((s["type"] >= data.T_D).sum()))):
        out, stat = _convert(dbn.records_from_stream(s, date, IDS[symbol], **kw), date)
        _assert_same(out, want)
        assert stat[counter] == expect


def test_snapshot_and_neighbouring_days_are_dropped(have_data):
    """A winter day ends at 01:00 UTC of the next date, so a file of the Eastern day holds the
    vendor's 00:00 UTC book snapshot in its middle; a file cut at UTC midnight holds the last
    hour of the day before. Neither may reach the stream."""
    symbol, date = "INTC", "2019-12-30"
    s = data.load_stream(symbol, date)
    lo, hi = dbn.day_window(date)
    utc_midnight = lo + 19 * 3600 * 10**9                 # 19:00 Eastern = 00:00 UTC
    rec = dbn.records_from_stream(s, date, IDS[symbol], hidden_trades=_hidden(symbol, date))
    snap = dbn.snapshot_records(s, date, IDS[symbol], utc_midnight)
    assert len(snap) > 100 and (s["ts"] > 19 * 3600 * 10**9).sum() > 100      # orders are live, the day goes on
    assert snap["action"][0] == dbn.A_CLEAR and (snap["flags"] & dbn.F_SNAPSHOT).all()
    other = np.concatenate([rec[:500].copy(), rec[-500:].copy()])             # the same symbol on other days
    other["ts_event"][:500] -= np.uint64(dbn.DAY_NS)
    other["ts_event"][500:] += np.uint64(dbn.DAY_NS)
    full = np.concatenate([other[:500], dbn.insert_snapshot(rec, snap), other[500:]])
    out, stat = _convert(full, date)
    _assert_same(out, dbn.vendor_view(s)[0])
    assert stat["snapshot_records"] == len(snap) and stat["outside_the_day"] == 1000
    # without the rule the snapshot's records (old sequence numbers, orders that are already
    # in the book) cannot be read as ITCH messages: refused, not repaired
    with pytest.raises(ValueError, match="one sequence number|clears a book|already live"):
        dbn.stream_from_records(dbn._columns(dbn.insert_snapshot(rec, snap)), date, "no filter")


def test_a_file_out_of_feed_order_is_put_back_by_sequence(have_data):
    symbol, date = "SIRI", "2019-07-30"
    s = _prefix(symbol, date, 20_000)
    rec = dbn.records_from_stream(s, date, IDS[symbol])
    order = np.arange(len(rec))
    cut = int(np.flatnonzero(np.diff(rec["sequence"]))[5000]) + 1             # a boundary between two messages
    order[cut - 40:cut + 40] = np.concatenate([order[cut:cut + 40], order[cut - 40:cut]])
    assert (np.diff(rec["sequence"][order].astype(np.int64)) < 0).any()
    out, stat = _convert(rec[order], date)
    _assert_same(out, dbn.vendor_view(s)[0])
    assert stat["records_out_of_sequence"] > 0


# ---------------------------------------------------------------- what is refused

def _records(symbol="SIRI", date="2019-07-30", n=30_000):
    s = _prefix(symbol, date, n)
    return s, dbn.records_from_stream(s, date, IDS[symbol]), date


def _first(rec, s, mtype, place=0):
    """Index of the record at `place` of the first message of stream type `mtype`."""
    msg_seq = s["seq"][np.flatnonzero(s["type"] == mtype)[0]] - dbn.SEQ_OFFSET
    return int(np.flatnonzero(rec["sequence"] == msg_seq)[place])


def test_broken_records_are_refused_with_the_reason(have_data):
    s, rec, date = _records()
    convert = lambda r: dbn.stream_from_records(dbn._columns(r), date, "broken")

    r = np.delete(rec, 0)                                 # the first add is missing
    with pytest.raises(ValueError, match="not in the book"):
        convert(r)

    r = rec.copy()                                        # a replace sent as Add, Cancel
    i = _first(rec, s, data.T_U)
    r[[i, i + 1]] = r[[i + 1, i]]
    with pytest.raises(ValueError, match="one sequence number"):
        convert(r)

    r = rec.copy()                                        # a Modify record: ITCH has no such message
    r["action"][_first(rec, s, data.T_X)] = dbn.A_MODIFY
    with pytest.raises(ValueError, match="one sequence number"):
        convert(r)

    r = rec.copy()                                        # a price that is not a whole 1/10,000 dollar
    r["price"][0] += 1
    with pytest.raises(ValueError, match="multiple of 100,000"):
        convert(r)

    r = rec.copy()                                        # an execution for more than the order has
    i = _first(rec, s, data.T_E, 1)
    r["size"][i:i + 2] += 1_000_000
    with pytest.raises(ValueError, match="more shares"):
        convert(r)

    r = rec.copy()                                        # Fill and Cancel of one execution disagree
    r["order_id"][_first(rec, s, data.T_E, 1)] += 1
    with pytest.raises(ValueError, match="different orders"):
        convert(r)

    r = rec.copy()                                        # the same order id added twice
    adds = np.flatnonzero(rec["action"] == dbn.A_ADD)
    r["order_id"][adds[1]] = r["order_id"][adds[0]]
    with pytest.raises(ValueError, match="already live|not in the book"):
        convert(r)

    clear = rec[:1].copy()                                # a book clear in mid-session (a gap at the vendor)
    clear["action"], clear["side"], clear["order_id"], clear["flags"] = dbn.A_CLEAR, dbn.V_NONE, 0, dbn.F_LAST
    cut = int(np.flatnonzero(np.diff(rec["sequence"]))[4000]) + 1             # between two messages
    clear["sequence"] = rec["sequence"][cut - 1]
    with pytest.raises(ValueError, match="clears a book"):
        convert(np.concatenate([rec[:cut], clear, rec[cut:]]))
    clear["sequence"] = rec["sequence"][0] - 1
    out, stat = convert(np.concatenate([clear, rec]))     # on an empty book it changes nothing
    assert stat["clear_on_empty_book"] == 1 and len(out["ts"]) == len(s["ts"])


def test_what_only_a_real_file_can_catch(have_data):
    """If the vendor gave a delete and the next add ONE sequence number (assumption S1 false),
    the converter would read a replace and no check inside it could know. The comparison with
    the stream of Nasdaq's own file sees it at once. This is why validate.py exists."""
    s, rec, date = _records("SIRI", "2019-07-30", 30_000)
    t = s["type"]
    pairs = np.flatnonzero((t[:-1] == data.T_D) & (t[1:] <= data.T_F) & (s["side"][:-1] == s["side"][1:]))
    assert len(pairs) > 10
    r = rec.copy()
    for i in pairs:                                       # the add takes the sequence number of the delete
        r["sequence"][rec["sequence"] == s["seq"][i + 1] - dbn.SEQ_OFFSET] = s["seq"][i] - dbn.SEQ_OFFSET
    out, _ = dbn.stream_from_records(dbn._columns(r), date, "merged")
    assert len(out["ts"]) == len(s["ts"]) - len(pairs)    # converted without complaint, and wrong
    compare = _load("validate").compare_streams(dbn.vendor_view(s)[0], out)
    assert not compare["identical"] and compare["rows_only_in_reference"] == len(pairs)
    assert compare["kinds"]["type: D in the reference, U converted"]["count"] == len(pairs)


# ---------------------------------------------------------------- symbols and ids

def test_ids_on_a_date():
    maps = {"AAA": [("2019-12-27", "2019-12-30", "11"), ("2019-12-30", "2019-12-31", "12")],
            "BBB": [("2019-12-30", "2019-12-31", "20")], "CCC": [("2019-12-31", "2020-01-01", "30")],
            "DDD": [("2019-12-30", "2019-12-31", "41"), ("2019-12-30", "2019-12-31", "42")],
            "EEE": [("2019-12-30", "2019-12-31", "50")], "FFF": [("2019-12-30", "2019-12-31", "50")],
            "GGG": [("2019-12-30", "2019-12-30", "60")]}
    ids, problems = dbn.ids_on(maps, "2019-12-30")
    assert ids == {"AAA": 12, "BBB": 20, "GGG": 60}       # the end date is not part of an interval
    assert set(problems) == {"DDD", "EEE", "FFF"} and "two" not in problems["DDD"] and "50" in problems["EEE"]
    assert dbn.ids_on(maps, "2019-12-27")[0] == {"AAA": 11}                   # another day, another id


def test_symbology_file_in_both_directions(tmp_path):
    by_symbol = {"result": {"INTC": [{"d0": "2019-12-30", "d1": "2019-12-31", "s": "4026"}],
                            "BRK.B": [{"d0": "2019-12-30", "d1": "2019-12-31", "s": "1099"}]}, "status": 0}
    by_id = {"result": {"4026": [{"d0": "2019-12-30", "d1": "2019-12-31", "s": "INTC"}],
                        "1099": [{"d0": "2019-12-30", "d1": "2019-12-31", "s": "BRK.B"}]}}
    for k, obj in enumerate((by_symbol, by_id)):
        (tmp_path / f"{k}.json").write_text(json.dumps(obj))
        assert dbn.ids_on(dbn.load_symbology(tmp_path / f"{k}.json"), "2019-12-30")[0] == {"INTC": 4026, "BRK.B": 1099}


# ---------------------------------------------------------------- files and packs

@pytest.fixture(scope="module")
def day_file(tmp_path_factory, have_data):
    """A small "day" as a real DBN file: four symbols interleaved in feed order, hidden trades,
    the 00:00 UTC snapshot, and one symbol of the mapping without any record."""
    pytest.importorskip("databento_dbn")
    date = "2019-12-30"
    lo, hi = dbn.day_window(date)
    streams = {"BKNG": data.load_stream("BKNG", date), "SIRI": data.load_stream("SIRI", date),
               "INTC": _prefix("INTC", date, 150_000), "MU": _prefix("MU", date, 90_000)}
    parts = [dbn.records_from_stream(s, date, IDS[sym], hidden_trades=_hidden(sym, date) if sym == "BKNG" else None)
             for sym, s in streams.items()]
    rec = dbn.merge_records(parts)
    snaps = [dbn.snapshot_records(streams[sym], date, IDS[sym], lo + 19 * 3600 * 10**9) for sym in ("BKNG", "SIRI")]
    rec = dbn.insert_snapshot(rec, np.concatenate(snaps))
    mappings = {sym: [(date, "2019-12-31", str(IDS[sym]))] for sym in streams}
    mappings["QUIET"] = [(date, "2019-12-31", "9999")]
    folder = tmp_path_factory.mktemp("dbn")
    dbn.write_dbn(folder / "day.dbn.zst", rec, mappings, lo, hi)
    return {"date": date, "streams": streams, "records": rec, "mappings": mappings, "folder": folder,
            "file": folder / "day.dbn.zst", "window": (lo, hi)}


def test_the_vendors_own_reader_reads_our_file(day_file):
    db = pytest.importorskip("databento")
    store = db.DBNStore.from_file(day_file["file"])
    assert store.dataset == dbn.DATASET and str(store.schema) == "mbo"
    theirs = store.to_ndarray()
    assert len(theirs) == len(day_file["records"])
    assert theirs.tobytes() == day_file["records"].tobytes()
    head = dbn.read_header(day_file["file"])
    assert head["mappings"] == day_file["mappings"] and (head["start"], head["end"]) == day_file["window"]
    assert sum(len(a) for a in dbn.iter_records(day_file["file"], rows=10_007)) == len(theirs)


def test_convert_day_writes_a_pack_like_wide(day_file, tmp_path):
    date, streams = day_file["date"], day_file["streams"]
    request = ["INTC", "QUIET", "BKNG", "NOSUCH", "SIRI", "MU"]
    index = dbn.convert_day(date, request, day_file["file"], pack_dir=tmp_path / "a", spill_rows=200_000,
                            read_rows=50_000, log=lambda *a: None)
    pack = wide.Pack(date, tmp_path / "a")                # the ordinary reader, which checks version and columns
    assert pack.check_file()
    assert list(pack.symbols) == ["INTC", "BKNG", "SIRI", "MU"] and index["absent"] == ["QUIET", "NOSUCH"]
    assert index["failed"] == {} and index["mpids"] == [""] and index["source"] == "dbn"
    for sym, s in streams.items():
        _assert_same(pack.read(sym), dbn.vendor_view(s)[0])
        assert pack.n(sym) == len(s["ts"])
    # the index has every key an index written from a raw ITCH file has (job.py reads these)
    for key in ("version", "date", "columns", "delta", "n_symbols", "n_messages", "pack_bytes", "pack_sha256",
                "absent", "failed", "raw_file", "mpids", "feed_stats", "seconds", "symbols"):
        assert key in index, key
    assert index["n_messages"] == sum(len(s["ts"]) for s in streams.values())
    assert sorted(list(index["symbols"]) + index["absent"] + list(index["failed"])) == sorted(request)
    d = index["dbn"]
    assert d["records_read"] == len(day_file["records"]) and d["snapshot_records"] > 0
    assert d["counters"]["trade_alone"] > 0 and d["counters"]["live_at_end"] > 0          # INTC and MU are cut short
    # two worker processes, other chunk sizes: the same pack, byte for byte
    again = dbn.convert_day(date, request, day_file["folder"], pack_dir=tmp_path / "b", workers=2,
                            spill_rows=10**9, read_rows=1_000_000, log=lambda *a: None)
    assert again["pack_sha256"] == index["pack_sha256"] and again["symbols"] == index["symbols"]
    assert not list((tmp_path / "a").glob("tmp_*")) and not list((tmp_path / "b").glob("tmp_*"))


def test_a_file_of_all_symbols_needs_a_symbology_file(day_file, tmp_path):
    date = day_file["date"]
    lo, hi = day_file["window"]
    dbn.write_dbn(tmp_path / "all.dbn", day_file["records"], None, lo, hi)             # uncompressed, no mapping
    with pytest.raises(ValueError, match="symbology"):
        dbn.convert_day(date, ["BKNG"], tmp_path / "all.dbn", pack_dir=tmp_path / "p", log=lambda *a: None)
    resolve = {"result": {sym: [{"d0": a, "d1": b, "s": i} for a, b, i in ivs]
                          for sym, ivs in day_file["mappings"].items()}}
    (tmp_path / "symbology.json").write_text(json.dumps(resolve))
    index = dbn.convert_day(date, "ALL", tmp_path / "all.dbn", pack_dir=tmp_path / "p",
                            symbology=tmp_path / "symbology.json", log=lambda *a: None)
    assert sorted(index["symbols"]) == ["BKNG", "INTC", "MU", "SIRI"] and index["absent"] == ["QUIET"]
    _assert_same(wide.Pack(date, tmp_path / "p").read("SIRI"), dbn.vendor_view(day_file["streams"]["SIRI"])[0])


def test_a_symbol_with_broken_records_is_listed_as_failed(day_file, tmp_path):
    date = day_file["date"]
    lo, hi = day_file["window"]
    rec = day_file["records"]
    first_siri = int(np.flatnonzero((rec["instrument_id"] == IDS["SIRI"]) & (rec["flags"] & dbn.F_SNAPSHOT == 0))[0])
    dbn.write_dbn(tmp_path / "gap.dbn.zst", np.delete(rec, first_siri), day_file["mappings"], lo, hi)
    index = dbn.convert_day(date, ["SIRI", "BKNG"], tmp_path / "gap.dbn.zst", pack_dir=tmp_path / "p",
                            log=lambda *a: None)
    assert list(index["symbols"]) == ["BKNG"] and "not in the book" in index["failed"]["SIRI"]
    assert index["feed_stats"]["missing_ref"] == 1


def test_cut_off_and_foreign_files_are_refused(day_file, tmp_path):
    raw = dbn._open(day_file["file"]).read()
    (tmp_path / "cut.dbn").write_bytes(raw[:-17])
    with pytest.raises(ValueError, match="middle of a record"):
        sum(len(a) for a in dbn.iter_records(tmp_path / "cut.dbn"))
    (tmp_path / "junk.dbn").write_bytes(b"not a dbn file at all")
    with pytest.raises(ValueError, match="not a DBN file"):
        dbn.read_header(tmp_path / "junk.dbn")
    other = bytearray(raw)
    other[dbn.read_header(day_file["file"])["header_bytes"] + 1] = 1          # rtype of the first record
    (tmp_path / "other.dbn").write_bytes(bytes(other))
    with pytest.raises(ValueError, match="not MBO records"):
        next(dbn.iter_records(tmp_path / "other.dbn"))


def test_worker_packs_are_packwriter_packs(have_data, tmp_path):
    """_Writer.add_packed must write what wide.PackWriter.add writes."""
    streams = {sym: _prefix(sym, "2019-07-30", n) for sym, n in (("SIRI", 4000), ("INTC", 9000))}
    a, b = wide.PackWriter("2019-07-30", tmp_path / "a"), dbn._Writer("2019-07-30", tmp_path / "b")
    for sym, s in streams.items():
        a.add(sym, s)
        b.add_packed(sym, wide.pack_stream(s), len(s["ts"]))
    ia, ib = a.close(mpids=[""]), b.close(mpids=[""])
    assert ia == ib
    assert (tmp_path / "a" / "streams_2019-07-30.pack").read_bytes() == (tmp_path / "b" / "streams_2019-07-30.pack").read_bytes()


def test_the_test_day_is_refused(tmp_path):
    with pytest.raises(ValueError, match="TEST day"):
        dbn.convert_day(data.TEST_DATE, ["INTC"], tmp_path / "nothing.dbn", pack_dir=tmp_path)
    for script in ("convert", "validate", "fetch"):
        with pytest.raises(SystemExit, match="TEST day"):
            _load(script).main(["--date", data.TEST_DATE] + {
                "convert": ["--dbn", "x", "--symbols", "INTC", "--out", str(tmp_path)],
                "validate": ["--dbn", "x", "--symbol", "INTC"],
                "fetch": ["--symbols", "INTC", "--out", str(tmp_path)]}[script])


def test_prep_takes_a_vendor_pack_once_it_stops_asking_for_its_raw_file(have_data, tmp_path, monkeypatch):
    """README section 5. `job.py prep` (experiment 08) stages the raw ITCH file of every day
    before it looks whether the day's pack is already in the bucket, so a day that exists only
    as a vendor-made pack stops it. With the one-line change described there (stage only the
    days that still need their raw file; applied here from outside, job.py is not edited) the
    same call accepts the pack as an extra train day and lists it in prep.json."""
    import argparse
    import shutil

    packs = data.DATA_DIR / "wide" / "packs" / "u24"
    old = data.DATA_DIR / "08_bucket" / "prep"
    days = data.TRAIN_DATES + (data.VAL_DATE,)
    if not ((old / "u24" / "universe.json").exists() and all((packs / f"streams_{d}.pack").exists() for d in days)
            and all((old / f"counts_{d}.json").exists() for d in data.TRAIN_DATES)):
        pytest.skip("the local bucket of experiment 08 is not on this machine")
    pytest.importorskip("databento_dbn")
    spec = importlib.util.spec_from_file_location("job08_for_dbn", ROOT / "experiments/08_scale_up/job.py")
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    prep = tmp_path / "bucket" / "prep"
    (prep / "u24").mkdir(parents=True)
    shutil.copy(old / "u24" / "universe.json", prep / "u24" / "universe.json")
    for d in data.TRAIN_DATES:
        shutil.copy(old / f"counts_{d}.json", prep / f"counts_{d}.json")
    for d in days:                                        # the packs prep made from Nasdaq's files
        shutil.copy(packs / f"streams_{d}.json", prep / "u24" / f"streams_{d}.json")
        (prep / "u24" / f"streams_{d}.pack").symlink_to(packs / f"streams_{d}.pack")
    new_day = "2019-10-29"                                # a day of which no raw file exists: SIRI's flow, re-dated
    s = _prefix("SIRI", "2019-10-30", 30_000)
    lo, hi = dbn.day_window(new_day)
    dbn.write_dbn(tmp_path / "v.dbn.zst", dbn.records_from_stream(s, new_day, IDS["SIRI"]),
                  {"SIRI": [(new_day, "2019-10-30", str(IDS["SIRI"]))]}, lo, hi)
    dbn.convert_day(new_day, list(data.PANEL), tmp_path / "v.dbn.zst", pack_dir=prep / "u24", log=lambda *a: None)
    argv = ["prep", "--bucket", str(tmp_path / "bucket"), "--universe", "24", "--extra-train-days", new_day]
    with pytest.raises(SystemExit, match="raw"):          # job.py as it is
        job.main(argv)

    stage_raw = job.stage_raw

    def stage_only_what_is_needed(a, dates):              # the change
        bucket_prep = Path(a.bucket) / "prep"
        return stage_raw(a, [d for d in dates if not (job.packs_dir(a) / f"streams_{d}.json").exists()
                             or (d in a.train_days and not (bucket_prep / f"counts_{d}.json").exists())])
    monkeypatch.setattr(job, "stage_raw", stage_only_what_is_needed)
    assert job.main(argv) == 0
    listed = json.loads((prep / "u24" / "prep.json").read_text())["days"]
    assert listed[new_day]["role"] == "train (extra day)" and listed[new_day]["symbols"] == 1
    assert listed[new_day]["messages"] == 30_000 and len(listed[new_day]["absent"]) == 23
    a = argparse.Namespace(bucket=str(tmp_path / "bucket"), universe=24, train_days=None)
    assert job.train_days_of(a) == sorted(data.TRAIN_DATES + (new_day,))


# ---------------------------------------------------------------- tokens

def test_the_dropped_attribution_changes_two_token_slots_on_f_rows_only(have_data):
    """What the missing MPID does to the tokenizer: a row that was an F is an A (slot `type`)
    and its `mpid` slot is inactive. No other slot, no feature, no context value changes."""
    from lobzip.nn import tokens as T
    vocab = np.array(json.loads((ROOT / "experiments/08_scale_up/assets/mpid_vocab.json").read_text())["codes"],
                     np.int64)
    s = _prefix("INTC", "2019-12-30", 120_000)
    v, lost = dbn.vendor_view(s)
    za, zb = T.tokenize(s, vocab), T.tokenize(v, vocab)
    f_rows = s["type"] == data.T_F
    assert lost["attribution"] == f_rows.sum() > 0
    changed = za["tok"] != zb["tok"]
    assert np.array_equal(changed.any(1), f_rows)
    assert np.flatnonzero(changed.any(0)).tolist() == [T.S_TYPE, T.S_MPID]
    assert (zb["tok"][:, T.S_MPID] == -1).all() and (zb["tok"][:, T.S_TYPE] != data.T_F).all()
    for k in ("feat", "ctx", "chg"):
        assert np.array_equal(za[k], zb[k]), k
    canon, back = T.detokenize(zb["tok"], zb["rawv"], vocab)                  # and the tokens still decode
    assert book.streams_equal(book.relabel_ids(v), back)


# ---------------------------------------------------------------- the command lines

def test_validate_reports_identical_and_reports_a_wrong_mapping(day_file, tmp_path, capsys):
    """validate.py on a file we made ourselves: it must say "identical apart from the
    attribution" for a faithful file and list the differences for one that breaks an
    assumption (here S5: the Cancel of a delete with size 0)."""
    validate = _load("validate")
    date = day_file["date"]
    code = validate.main(["--dbn", str(day_file["file"]), "--symbol", "BKNG", "--date", date,
                          "--out", str(tmp_path / "ok.json")])
    report = json.loads((tmp_path / "ok.json").read_text())
    text = capsys.readouterr().out
    assert code == 0 and report["verdict"] == "identical apart from the documented differences"
    assert report["streams"]["identical"] and report["tokens"]["v1"]["identical"] and report["tokens"]["v2 pcl"]["identical"]
    assert report["documented_differences"]["attribution"] == int((day_file["streams"]["BKNG"]["type"] == data.T_F).sum())
    assert "S1" in text and "CONFIRMED" in text
    assert report["records"]["identical"] and report["records"]["hidden_trades_expected"]

    s = day_file["streams"]["BKNG"]
    lo, hi = day_file["window"]
    rec = dbn.records_from_stream(s, date, IDS["BKNG"], hidden_trades=_hidden("BKNG", date))
    deletes = s["seq"][s["type"] == data.T_D] - dbn.SEQ_OFFSET
    rec["size"][np.isin(rec["sequence"], deletes)] = 0
    dbn.write_dbn(tmp_path / "s5.dbn.zst", rec, {"BKNG": day_file["mappings"]["BKNG"]}, lo, hi)
    code = validate.main(["--dbn", str(tmp_path / "s5.dbn.zst"), "--symbol", "BKNG", "--date", date,
                          "--out", str(tmp_path / "bad.json")])
    report = json.loads((tmp_path / "bad.json").read_text())
    assert code == 1 and report["verdict"] != "identical apart from the documented differences"
    assert "conversion_error" in report and report["census"]["groups"]
    wrong = report["records"]["fields"]["size on C records"]                  # the report names the broken rule itself
    assert wrong["count"] == int((s["type"] == data.T_D).sum()) and wrong["first"][0]["actual"]["size"] == 0


def test_sizes_counts_a_file(day_file, capsys):
    out = _load("sizes").measure(day_file["file"])
    rec = day_file["records"]
    assert out["records"] == len(rec) and out["uncompressed_bytes"] == len(rec) * 56 + out["header_bytes"]
    assert out["file_bytes"] == day_file["file"].stat().st_size
    assert sum(out["by_action"].values()) == len(rec)
    assert out["itch_messages"] == len(np.unique(rec["sequence"][rec["flags"] & dbn.F_SNAPSHOT == 0]))
    assert out["records_by_eastern_day"] == {"2019-12-30": len(rec) - out["snapshot_records"]}


class _FakeClient:
    """Stands in for the vendor's client: records the calls, charges nothing."""
    calls = []

    def __init__(self, key=None):
        assert key == "db-SECRETSECRETSECRET"
        outer = self

        class Metadata:
            def get_cost(self, **kw):
                outer.calls.append(("get_cost", kw))
                return 1.2345

            def get_billable_size(self, **kw):
                return 56 * 1000

            def get_record_count(self, **kw):
                return 1000

        class Timeseries:
            def get_range(self, path=None, **kw):
                outer.calls.append(("get_range", kw))
                Path(path).write_bytes(b"DBN")

        class Symbology:
            def resolve(self, **kw):
                outer.calls.append(("resolve", kw))
                return {"result": {"INTC": [{"d0": kw["start_date"], "d1": kw["end_date"], "s": "4026"}]}}

        self.metadata, self.timeseries, self.symbology = Metadata(), Timeseries(), Symbology()


def test_fetch_quotes_first_and_keeps_the_key_to_itself(tmp_path, capsys, monkeypatch):
    fetch = _load("fetch")
    args = ["--date", "2019-12-30", "--symbols", "INTC", "--out", str(tmp_path)]
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="DATABENTO_API_KEY"):
        fetch.main(args, client_class=_FakeClient)
    monkeypatch.setenv("DATABENTO_API_KEY", "db-SECRETSECRETSECRET")
    _FakeClient.calls.clear()
    assert fetch.main(args, client_class=_FakeClient) == 2                    # quoted, nothing bought
    assert [c[0] for c in _FakeClient.calls] == ["get_cost"]
    quote = _FakeClient.calls[0][1]
    assert quote["start"] == "2019-12-30T05:00:00" and quote["end"] == "2019-12-31T05:00:00"      # the Eastern day in UTC
    assert quote["dataset"] == "XNAS.ITCH" and quote["schema"] == "mbo" and quote["symbols"] == ["INTC"]
    assert "1.23" in capsys.readouterr().out and not list(tmp_path.glob("*.dbn*"))
    assert fetch.main(args + ["--yes"], client_class=_FakeClient) == 0
    assert [c[0] for c in _FakeClient.calls] == ["get_cost", "get_cost", "resolve", "get_range"]
    assert (tmp_path / "xnas-itch-2019-12-30-INTC.mbo.dbn.zst").exists()
    assert (tmp_path / "symbology_2019-12-30.json").exists()
    with pytest.raises(SystemExit, match="already"):                          # no second purchase by accident
        fetch.main(args + ["--yes"], client_class=_FakeClient)
    said = capsys.readouterr()
    written = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert "SECRET" not in said.out + said.err and b"SECRET" not in written


class _FakeBatchClient(_FakeClient):
    """The same with batch jobs: the first look at a job finds it still being prepared."""
    submitted, looks = [], []

    def __init__(self, key=None):
        super().__init__(key)
        outer = self

        class Batch:
            def submit_job(self, **kw):
                outer.submitted.append(kw)
                return {"id": "XNAS-20261201-TESTJOB", "state": "queued", "cost_usd": None, "user_id": "someone",
                        "api_key": "db-SECRETSECRETSECRET", "dataset": kw["dataset"], "start": kw["start"]}

            def get_job_details(self, job_id):
                outer.looks.append(job_id)
                return {"id": job_id, "state": "processing" if len(outer.looks) == 1 else "done"}

            def download(self, job_id, output_dir):
                folder = Path(output_dir) / job_id
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "xnas-itch-20191227.mbo.dbn.zst").write_bytes(b"DBN")
                (folder / "manifest.json").write_text("{}")
                return [folder / "xnas-itch-20191227.mbo.dbn.zst", folder / "manifest.json"]

        self.batch = Batch()


def test_fetch_batch_job_is_bought_once_and_continued(tmp_path, capsys, monkeypatch):
    """A whole day goes through a batch job. The job id is saved before anything else, and a
    second run continues that job: it must not submit (and pay) again."""
    fetch = _load("fetch")
    monkeypatch.setenv("DATABENTO_API_KEY", "db-SECRETSECRETSECRET")
    args = ["--date", "2019-12-27", "--symbols", "ALL", "--out", str(tmp_path), "--yes", "--wait-min", "0"]
    with pytest.raises(SystemExit, match="still 'processing'"):               # interrupted while the vendor works
        fetch.main(args, client_class=_FakeBatchClient)
    job = json.loads((tmp_path / "job_2019-12-27_ALL.json").read_text())
    assert job["id"] == "XNAS-20261201-TESTJOB" and "api_key" not in job and "user_id" not in job
    request = _FakeBatchClient.submitted[0]
    assert request["symbols"] == "ALL_SYMBOLS" and request["schema"] == "mbo" and request["encoding"] == "dbn"
    assert (request["start"], request["end"]) == ("2019-12-27T05:00:00", "2019-12-28T05:00:00")
    assert fetch.main(args, client_class=_FakeBatchClient) == 0               # the same command again
    assert len(_FakeBatchClient.submitted) == 1                               # bought once
    assert (tmp_path / "xnas-itch-2019-12-27-ALL.mbo.dbn.zst").read_bytes() == b"DBN"
    said = capsys.readouterr()
    assert "continuing job" in said.out and "costs nothing more" in said.out
    written = b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    assert "SECRET" not in said.out + said.err and b"SECRET" not in written


# ---------------------------------------------------------------- added in the evening of 2026-12-01: real files, cloud helpers

REAL = (("INTC", ROOT / "data" / "dbn" / "xnas-itch-2019-12-30-INTC.mbo.dbn.zst"),
        ("SIRI", ROOT / "data" / "dbn" / "one_SIRI" / "xnas-itch-2019-12-30-SIRI.mbo.dbn.zst"),
        ("BKNG", ROOT / "data" / "dbn" / "one_BKNG" / "xnas-itch-2019-12-30-BKNG.mbo.dbn.zst"))


@pytest.mark.parametrize("symbol,path", REAL, ids=[s for s, _ in REAL])
def test_a_real_vendor_file_converts_to_our_stream(have_data, symbol, path):
    """The files bought on 2026-12-01 for the validation day (skipped where they are not on the machine): the
    vendor's records give the stream parsed from Nasdaq's own file, every field, after vendor_view."""
    if not path.exists():
        pytest.skip("the vendor's file is not on this machine")
    rec, counts = dbn.read_symbol(path, symbol, "2019-12-30")
    s, stat = dbn.stream_from_records(rec, "2019-12-30", symbol)
    want, changed = dbn.vendor_view(data.load_stream(symbol, "2019-12-30"))
    _assert_same(s, want)
    assert changed["attribution"] > 0 and changed["cancel_to_zero"] == changed["c_at_resting_price"] == 0
    assert stat["live_at_end"] == 0 and counts["snapshot_records"] > 0 and counts["outside_the_day"] == 0
    assert stat["clear_on_empty_book"] == 1               # the vendor opens each instrument's day with a Clear record


def test_vendor_view_packs_reduce_every_stream_and_nothing_else(have_data, tmp_path):
    """vendor_view_packs.py: a pack parsed from Nasdaq's file -> the pack a vendor file of that day converts to."""
    vv = _load("vendor_view_packs")
    date = "2019-12-30"
    streams = {sym: _prefix(sym, date, n) for sym, n in (("INTC", 400_000), ("BKNG", 20_000))}
    w = wide.PackWriter(date, tmp_path / "src")
    for sym, s in streams.items():
        w.add(sym, s)
    src = w.close(mpids=["", "X"], absent=["ZZZ"], raw_file="raw", feed_stats={"messages": 1})
    index = vv.view_day(date, tmp_path / "src", tmp_path / "dst", workers=1, log=lambda *x: None)
    got, f_rows = wide.Pack(date, tmp_path / "dst"), 0
    for sym, s in streams.items():
        want, counts = dbn.vendor_view(s)
        _assert_same(got.read(sym), want)
        f_rows += counts["attribution"]
    assert f_rows > 0 and index["vendor_view"]["attribution"] == f_rows
    assert index["source"] == "itch, vendor view" and index["mpids"] == [""] and index["absent"] == ["ZZZ"]
    assert index["vendor_view"]["from_pack_sha256"] == src["pack_sha256"] and list(index["symbols"]) == list(streams)
    assert index["n_messages"] == src["n_messages"] and got.check_file()
    assert wide.Pack(date, tmp_path / "src").check_file()                 # the source pack is not touched
    with pytest.raises(SystemExit, match="must not be"):
        vv.view_day(date, tmp_path / "src", tmp_path / "src")
    with pytest.raises(SystemExit, match="TEST day"):
        vv.view_day(data.TEST_DATE, tmp_path / "src", tmp_path / "dst")
    with pytest.raises(SystemExit, match="already"):                      # a reduced pack is not a source
        vv.view_day(date, tmp_path / "dst", tmp_path / "again")


def test_convert_takes_more_workers_only_where_the_machine_says_so(tmp_path, monkeypatch):
    convert = _load("convert")
    args = ["--dbn", str(tmp_path / "none"), "--date", "2019-12-30", "--symbols", "INTC", "--out", str(tmp_path),
            "--workers", "8"]
    monkeypatch.delenv("DBN13_MAX_WORKERS", raising=False)
    with pytest.raises(SystemExit, match="1 to 4"):
        convert.main(args)
    monkeypatch.setenv("DBN13_MAX_WORKERS", "16")
    with pytest.raises(FileNotFoundError):                # past the limit; now it is the missing file that stops it
        convert.main(args)


def test_a_clear_record_is_judged_where_it_stands():
    """Real files (2026-12-01): a Clear has sequence 0 wherever it is. On an empty book in the middle of the day
    (an instrument with nothing resting, before its next message) it changes nothing and is not "out of feed
    order"; on a book that holds orders it fails the symbol, also when it comes late in the file."""
    date = "2019-12-23"
    t0 = data.midnight_utc_ns(date) + 10 * 3600 * 10**9

    def records(*rows):                                   # (action, sequence, order id): 100 shares at 20.00, bid
        r = np.zeros(len(rows), dbn.MBO_DTYPE)
        r["length"], r["rtype"], r["instrument_id"], r["flags"] = 14, dbn.RTYPE_MBO, 7, dbn.F_LAST
        for k, (action, seq, oid) in enumerate(rows):
            r["action"][k], r["sequence"][k], r["order_id"][k] = ord(action), seq, oid
            r["ts_event"][k] = t0 + (max(seq, rows[min(k + 1, len(rows) - 1)][1]) if action == "R" else seq) * 1000
            if action == "R":
                r["side"][k], r["price"][k], r["flags"][k] = dbn.V_NONE, dbn.UNDEF_PRICE, dbn.F_BAD_TS_RECV
            else:
                r["side"][k], r["price"][k], r["size"][k] = dbn.V_BID, 20 * 10**9, 100
        return r

    plain, _ = _convert(records(("A", 10, 1), ("C", 11, 1), ("A", 12, 2), ("C", 13, 2), ("A", 14, 3), ("C", 15, 3)), date)
    got, stat = _convert(records(("R", 0, 0), ("A", 10, 1), ("C", 11, 1), ("R", 0, 0), ("A", 12, 2), ("C", 13, 2),
                                 ("A", 14, 3), ("C", 15, 3)), date)
    _assert_same(got, plain)
    assert stat["clear_on_empty_book"] == 2 and stat["clear_after_first_record"] == 1 and stat["records_out_of_sequence"] == 0
    with pytest.raises(ValueError, match="clears a book that still holds orders"):      # order 1 is resting
        _convert(records(("R", 0, 0), ("A", 10, 1), ("R", 0, 0), ("C", 11, 1)), date)
    with pytest.raises(ValueError, match="clears a book that still holds orders"):      # also as the last record
        _convert(records(("A", 10, 1), ("C", 11, 1), ("A", 12, 2), ("R", 0, 0)), date)
    # a file out of feed order is still put back by sequence, and a Clear stays in front of the record it preceded
    got, stat = _convert(records(("A", 10, 1), ("C", 11, 1), ("A", 14, 3), ("C", 15, 3), ("R", 0, 0), ("A", 12, 2),
                                 ("C", 13, 2)), date)
    _assert_same(got, plain)
    assert stat["records_out_of_sequence"] == 1 and stat["clear_on_empty_book"] == 1


def test_the_copied_window_rule_gives_the_bundles_fit_windows(tmp_path):
    """fit_bundle_day.py copies the scorecard's window rule; on the day the sampling bundle was made for it must
    give the bundle's own fit_windows.json (skipped where the bundle is not on the machine)."""
    bundle = ROOT / "data" / "sim12" / "cloud"
    if not (bundle / "fit_windows.json").exists():
        pytest.skip("the sampling bundle is not on this machine")
    fb = _load("fit_bundle_day")
    res = fb.make(bundle, "2019-10-30", tmp_path / "fit")
    want = json.loads((bundle / "fit_windows.json").read_text())
    got = json.loads((tmp_path / "fit" / "fit_windows.json").read_text())
    assert got == want and res["windows"] == {s: len(v["windows"]) for s, v in want["symbols"].items()}
    a, b = wide.Pack("2019-10-30", bundle), wide.Pack("2019-10-30", tmp_path / "fit")
    for s in want["symbols"]:
        _assert_same(a.read(s), b.read(s))
    with pytest.raises(SystemExit, match="never on the validation"):
        fb.make(bundle, data.VAL_DATE, tmp_path / "no")
