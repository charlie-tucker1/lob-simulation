"""The real data: stream loading, time conversion, the LOBSTER cross-check, round trips."""
import json

import numpy as np
import pytest

from lobzip import book, data, validate
from lobzip._jit import alloc

pytestmark = pytest.mark.usefixtures("have_data")
RTH = (34_200 * 10**9, 57_600 * 10**9)


def test_panel_and_cache_are_complete():
    assert len(data.PANEL) == 24 and len(set(data.PANEL)) == 24
    assert data.DATES == ("2019-07-30", "2019-08-30", "2019-10-30", "2019-12-30", "2020-01-30")
    missing = [(s, d) for d in data.DATES for s in data.PANEL if not data.stream_path(s, d).exists()]
    assert missing == []


def test_stream_columns_dtypes_and_ordering():
    s = data.load_stream("SIRI", "2019-12-30")
    want = {"ts": np.int64, "type": np.uint8, "side": np.uint8, "price": np.int64, "size": np.int32,
            "remaining": np.int32, "printable": np.uint8, "order_id": np.int64,
            "old_order_id": np.int64, "mpid": np.uint32, "seq": np.int64}
    assert tuple(s) == data.STREAM_COLUMNS
    assert {k: v.dtype for k, v in s.items()} == {k: np.dtype(d) for k, d in want.items()}
    n = len(s["ts"])
    assert all(len(v) == n for v in s.values()) and n == 69_941
    assert (np.diff(s["ts"]) >= 0).all() and (np.diff(s["seq"]) > 0).all()
    assert 4 * 3600e9 <= s["ts"][0] and s["ts"][-1] < 20.01 * 3600e9      # 04:00 to 20:00 Eastern
    assert s["type"].max() <= 6 and s["side"].max() <= 1
    assert (s["price"] > 0).all() and (s["size"] > 0).all()


def test_mpid_is_the_four_letters_on_the_wire():
    assert data.mpid_code("NITE") == 0x4E495445 and data.mpid_str(0x4E495445) == "NITE"
    assert data.mpid_code("") == 0 and data.mpid_str(0) == ""
    s = data.load_stream("INTC", "2019-12-30")
    is_f = s["type"] == data.T_F
    assert (s["mpid"][is_f] != 0).all() and (s["mpid"][~is_f] == 0).all()
    names = {data.mpid_str(c) for c in np.unique(s["mpid"][is_f])}
    assert names <= set(data.mpid_names("2019-12-30")) and all(len(x) == 4 for x in names)


def test_rebuilding_from_parquet_gives_the_cached_stream():
    cached = data.load_stream("SIRI", "2019-07-30")
    fresh = data.build_stream("SIRI", "2019-07-30")
    assert all(np.array_equal(cached[k], fresh[k]) for k in data.STREAM_COLUMNS)


def test_eastern_midnight_handles_daylight_saving():
    hours = {d: data.midnight_utc_ns(d) % (86_400 * 10**9) / 3.6e12 for d in data.DATES}
    assert hours == {"2019-07-30": 4.0, "2019-08-30": 4.0, "2019-10-30": 4.0,     # EDT = UTC-4
                     "2019-12-30": 5.0, "2020-01-30": 5.0}                        # EST = UTC-5


@pytest.mark.parametrize("date", data.DATES)
def test_times_messages_and_book_match_lobster_on_every_day(date):
    """First 60,000 LOBSTER rows of each day: timestamps (so the UTC to Eastern conversion),
    message fields, and all 40 orderbook numbers of every row."""
    r = validate.validate_lobster(date, nrows=60_000)
    assert r["rows_compared"] == 60_000
    assert r["time_rows_differ"] == 0
    assert r["message_rows_differ"] == 0
    assert r["book_rows_equal"] == 60_000 and r["book_cells_differ"] == 0
    assert r["last_row_per_timestamp_equal"] == r["distinct_timestamps"] > 40_000


def test_full_day_matches_lobster():
    r = validate.validate_lobster("2019-12-30")
    assert r["rows_compared"] == r["lobster_rows"] == 784_055
    assert r["book_rows_equal"] == 784_055
    assert r["message_rows_differ"] == 0 and r["time_rows_differ"] == 0
    s = data.load_stream("INTC", "2019-12-30")
    in_window = (s["ts"] >= RTH[0]) & (s["ts"] < RTH[1])
    replaces = int((in_window & (s["type"] == data.T_U)).sum())
    # every LOBSTER row is accounted for: one per message, two per replace, plus types 5-7
    assert r["lobster_rows"] == r["stream_messages_in_window"] + replaces + r["rows_without_stream_message"]


def test_lobster_check_notices_a_wrong_book(monkeypatch):
    """Negative control: change one share count in the stream and the comparison must fail."""
    s = data.load_stream("INTC", "2019-12-30")
    s = {k: v.copy() for k, v in s.items()}
    i = np.flatnonzero((s["ts"] >= RTH[0]) & (s["type"] == data.T_A))[500]
    s["size"][i] += 100
    monkeypatch.setattr(data, "load_stream", lambda symbol, date: s)
    r = validate.validate_lobster("2019-12-30", nrows=60_000)
    assert r["book_rows_differ"] > 0 and r["message_rows_differ"] > 0
    assert r["first_differing_row"] >= 500


@pytest.mark.parametrize("symbol,date", [("SIRI", "2019-07-30"), ("BKNG", "2019-10-30"),
                                         ("F", "2020-01-30"), ("INTC", "2019-12-30"),
                                         ("AMZN", "2019-08-30")])
def test_canonical_roundtrip_on_real_days(symbol, date):
    s = data.load_stream(symbol, date)
    c = book.encode_canonical(s)
    relabelled = book.relabel_ids(s)
    for mode, fields in (("price", book.DECODE_FIELDS_PRICE), ("relative", book.DECODE_FIELDS_RELATIVE)):
        minimal = {k: c[k] for k in fields}
        assert book.first_difference(s, book.decode_canonical(minimal, c["new_id"], mode=mode)) is None
        assert book.first_difference(relabelled, book.decode_canonical(minimal, mode=mode)) is None
    report = book.check_derivable(s)
    assert all(v == 0 for k, v in report.items() if k != "c_at_resting_price")   # live_at_end too
    assert book.n_orders(book.replay(s)) == 0                                    # the book ends empty


@alloc
def _executions_against_queue(ts, typ, side, price, size, oid, old_oid, out):
    """out = [E messages, E at the best level, E at the front of our queue,
    E not at the front although some order ahead has a smaller id]."""
    b = book.new_book(4096)
    for i in range(len(ts)):
        if typ[i] == data.T_E:
            slot = book.book_find(b, oid[i])
            rank, _ = book.order_rank(b, slot)
            out[0] += 1
            out[1] += book.order_level(b, slot) == 0
            out[2] += rank == 0
            for r in range(rank):
                ahead = book.order_at(b, book.order_side(b, slot), book.order_price(b, slot), r)
                if book.order_id(b, ahead) < oid[i]:
                    out[3] += 1
                    break
        st = book.apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == book.ERR_FULL:
            b = book.grow_book(b)
            st = book.apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            return i
    return -1


@pytest.mark.parametrize("symbol,date", [("INTC", "2019-12-30"), ("MSFT", "2019-12-30"), ("AMZN", "2019-10-30")])
def test_the_exchange_executes_the_order_our_queue_says_is_first(symbol, date):
    """The matching engine is an outside witness of queue order. Every execution must be at the
    best price, and at the front of our queue unless the executed order is older (smaller id)
    than everything ahead of it, which happens for orders released after the opening cross."""
    s = data.load_stream(symbol, date)
    out = np.zeros(4, np.int64)
    assert _executions_against_queue(s["ts"], s["type"], s["side"], s["price"], s["size"],
                                     s["order_id"], s["old_order_id"], out) == -1
    total, at_best, at_front, unexplained = out.tolist()
    assert total == int((s["type"] == data.T_E).sum()) > 10_000
    assert at_best == total
    assert at_front > 0.96 * total
    assert unexplained == 0


def test_reference_sizes():
    s = data.load_stream("SIRI", "2019-12-30")
    n = len(s["ts"])
    counts = np.bincount(s["type"], minlength=7)
    assert data.native_itch_bytes(s) == int(counts @ np.array([36, 40, 19, 23, 31, 36, 35]))
    packed = data.packed_bytes(s)
    assert len(packed) == 43 * n == data.PACKED_DTYPE.itemsize * n
    assert book.streams_equal(s, data.unpack_bytes(packed))
    csv = data.csv_bytes(s)
    assert csv.count(b"\n") == n + 1
    assert csv.split(b"\n")[0] == b"ts,type,side,price,size,remaining,printable,order_id,old_order_id,mpid"


def test_trades_table_holds_what_the_stream_leaves_out():
    t = data.load_trades("INTC", "2019-12-30")
    kinds = dict(zip(*np.unique(t["kind"], return_counts=True)))
    assert set(kinds) == {"E", "C", "P", "Q"}
    assert kinds["Q"] == 2                                   # the opening and the closing cross
    s = data.load_stream("INTC", "2019-12-30")
    assert kinds["E"] == int((s["type"] == data.T_E).sum())
    assert kinds["C"] == int(((s["type"] == data.T_C) & (s["printable"] == 1)).sum())


def test_results_file_reports_every_symbol_day_clean():
    """The full-panel run (experiments/00_foundation/run.py) must have found nothing wrong."""
    path = data.ROOT / "experiments/00_foundation/results.json"
    if not path.exists():
        pytest.skip("run experiments/00_foundation/run.py first")
    res = json.loads(path.read_text())
    rows = res["symbol_days"]
    assert len(rows) == 120
    assert all(all(r["roundtrip"].values()) for r in rows)
    for r in rows:
        assert all(v == 0 for k, v in r["derivable"].items() if k != "c_at_resting_price")
    for r in res["lobster"]:
        assert r["book_rows_equal"] == r["rows_compared"] == r["lobster_rows"]
        assert r["message_rows_differ"] == 0 and r["time_rows_differ"] == 0
