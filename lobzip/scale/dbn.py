# Author: Claude Code, 2026-12-01
"""Order-by-order records bought from a data vendor -> the streams and packs of lobzip.scale.wide.

    convert_day(date, symbols, dbn)       one day of vendor records -> a pack (same two files as
                                          lobzip.scale.wide.convert_day writes from a raw ITCH file)
    stream_from_records(rec, date, tag)   the records of ONE symbol -> a stream
    vendor_view(stream)                   a stream parsed from Nasdaq's own file, with exactly the
                                          information the vendor's records keep
    records_from_stream(stream, date, id) the other direction (for tests and rehearsals only)

The vendor's dataset is "XNAS.ITCH" (Nasdaq TotalView-ITCH), its schema "MBO" (market by
order), its binary format "DBN" (56 bytes per record after a metadata header, usually
zstd-compressed). The vendor does not hand out ITCH messages. It turns each of them into one
to three MBO records. This file turns them back.

The mapping (what the vendor's documentation says, read 2026-12-01; the experiment's README
quotes the sentences and lists what they leave open):

    ITCH message              vendor records, in this order     how the ITCH message is rebuilt
    A  add                    Add                               type A
    F  add with MPID          Add (the MPID is dropped)         type A, mpid 0: cannot be told from A
    D  delete                 Cancel, size = what was left      Cancel alone, size == shares left -> D
    X  partial cancel         Cancel, size = shares removed     Cancel alone, size <  shares left -> X
    E  execution              Trade, Fill, Cancel               type E when the trade price is the
                                                                order's own limit price
    C  execution at a price   Trade, Fill, Cancel (printable)   type C when it is not; printable 1
                              Fill, Cancel (non-printable)      no Trade record -> type C, printable 0
    U  replace                Cancel (old id), Add (new id)     one U: order_id new, old_order_id old
    P  trade, hidden order    Trade alone, side N               dropped (not a visible-book message)
    Q  cross                  Trade alone, side N               dropped (the orders that took part
                                                                have their own E or C messages)
    S R H Y L ... (system, directory, halts, ...)   not in MBO  nothing to drop; streams never
                                                                held them either

"Records made from the same TotalView message have the same `sequence`" (the vendor's
sentence) is what makes this possible: a replace is a Cancel and an Add with ONE sequence
number, a delete followed by an add has two. The rules below are the assumptions; each has a
counter or an error, and experiments/13_dbn_days/validate.py tests them on a real file:

    S1  two different ITCH messages never share a `sequence`
    S2  `sequence` + SEQ_OFFSET is the message's position in Nasdaq's own day file (`seq`)
    S3  ts_event is the ITCH timestamp: ts = ts_event - (00:00 US/Eastern of the day, in UTC ns)
    S4  price / 100,000 is the ITCH price (dollars x 10,000), exactly
    S5  the Cancel of a delete has size = the shares the order had left
    S6  the execution price of a non-printable C is on its Fill record
    S7  the instrument_id of a symbol does not change inside one Eastern day
    S8  records with the snapshot flag repeat orders the stream already has, and are dropped

Side, limit price and shares left of the order a Cancel or Fill refers to are NOT taken from
the vendor's record: they come from our own book (lobzip.book), exactly as the ITCH parser
takes them from its book. What the vendor wrote in those fields is only compared and counted.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from lobzip import data
from lobzip._jit import alloc, hot
from lobzip.book import (ERR_DUP, ERR_FULL, M_LIVE, apply_message, book_find, grow_book, new_book, order_price,
                         order_rem, order_side)
from lobzip.data import T_A, T_C, T_D, T_E, T_F, T_U, T_X
from lobzip.scale import wide

DATASET = "XNAS.ITCH"
# One MBO record, as in the vendor's own library (databento_dbn.MBOMsg._dtypes; a test compares).
MBO_DTYPE = np.dtype([("length", "u1"), ("rtype", "u1"), ("publisher_id", "<u2"), ("instrument_id", "<u4"),
                      ("ts_event", "<u8"), ("order_id", "<u8"), ("price", "<i8"), ("size", "<u4"), ("flags", "u1"),
                      ("channel_id", "u1"), ("action", "u1"), ("side", "u1"), ("ts_recv", "<u8"),
                      ("ts_in_delta", "<i4"), ("sequence", "<u4")])
assert MBO_DTYPE.itemsize == 56
RTYPE_MBO = 160
F_LAST, F_SNAPSHOT, F_BAD_TS_RECV, F_MAYBE_BAD_BOOK = 128, 32, 8, 4        # bits of `flags`
UNDEF_PRICE = 2**63 - 1                  # "no price" in a vendor record
PRICE_DIV = 100_000                      # vendor price (1e-9 dollars) / stream price (1e-4 dollars)   [S4]
SEQ_OFFSET = 0                           # stream seq = vendor sequence + SEQ_OFFSET                    [S2]
DAY_NS = 86_400 * 10**9
A_ADD, A_CANCEL, A_TRADE, A_FILL, A_CLEAR, A_MODIFY, A_NONE = (ord(c) for c in "ACTFRMN")
V_BID, V_ASK, V_NONE = ord("B"), ord("A"), ord("N")                        # the vendor's side letters

# what a record keeps on its way from the file to the kernel
REC_COLS = {"ts_event": np.int64, "sequence": np.int64, "action": np.uint8, "side": np.uint8, "price": np.int64,
            "size": np.int64, "order_id": np.int64, "flags": np.uint8}
# as stored in the temporary chunk files (narrower where the vendor's field is narrower)
_SPILL_DTYPES = {"ts_event": np.int64, "sequence": np.uint32, "action": np.uint8, "side": np.uint8,
                 "price": np.int64, "size": np.uint32, "order_id": np.uint64, "flags": np.uint8}

# Counters of the kernel. The first block counts what was rebuilt; the second counts places
# where a vendor field that we do not NEED disagrees with our book or with the documentation
# (the stream is still written; validate.py prints them); live_at_end is the book after the
# last record (0 on every panel symbol-day parsed from Nasdaq's files).
STATS = ("records", "messages", "add", "delete", "partial_cancel", "execution", "execution_price_printable",
         "execution_price_nonprintable", "replace", "trade_alone", "trade_alone_with_side",
         "trade_alone_with_order_id", "clear_on_empty_book",
         "cancel_side_differs", "cancel_price_differs", "cancel_price_undefined", "fill_side_differs",
         "trade_side_not_aggressor", "trade_side_none", "trade_price_differs_from_fill",
         "trade_size_differs_from_fill", "trade_order_id_nonzero", "replace_cancel_size_not_remaining",
         "group_ts_differs", "group_without_last_flag", "last_flag_inside_group", "maybe_bad_book_records",
         "live_at_end")
ST = {name: i for i, name in enumerate(STATS)}
(ST_RECORDS, ST_MESSAGES, ST_ADD, ST_DELETE, ST_PARTIAL, ST_EXEC, ST_EXEC_C, ST_EXEC_C_NP, ST_REPLACE, ST_TRADE_ALONE,
 ST_TRADE_ALONE_SIDE, ST_TRADE_ALONE_OID, ST_CLEAR_EMPTY, ST_CANCEL_SIDE, ST_CANCEL_PRICE, ST_CANCEL_UNDEF,
 ST_FILL_SIDE, ST_TRADE_SIDE, ST_TRADE_SIDE_NONE, ST_TRADE_PRICE, ST_TRADE_SIZE, ST_TRADE_OID, ST_REPLACE_SIZE,
 ST_GROUP_TS, ST_NO_LAST, ST_LAST_INSIDE, ST_BAD_BOOK, ST_LIVE_AT_END) = range(len(STATS))

# Errors of the kernel: the symbol gets no stream and is listed under "failed" with this text.
E_PATTERN, E_UNKNOWN, E_DUP, E_OVER, E_BAD, E_CLEAR, E_PAIR, E_SIDE = range(1, 9)
ERRORS = {
    E_PATTERN: "records with one sequence number are not Add | Cancel | Trade | Trade,Fill,Cancel | Fill,Cancel | "
               "Cancel,Add",
    E_UNKNOWN: "refers to an order that is not in the book",
    E_DUP: "adds an order id that is already live",
    E_OVER: "removes more shares than the order has",
    E_BAD: "a side that is not B or A, a price that is undefined, not positive or not a multiple of 100,000, or a "
           "size that is not 1 to 2^31 - 1",
    E_CLEAR: "the vendor clears a book that still holds orders (a gap in its capture)",
    E_PAIR: "the Fill and the Cancel of one execution name different orders or sizes",
    E_SIDE: "a replace whose Add is on the other side than the order it replaces",
}
# which counter of wide's `feed_stats` an error belongs to (there they count messages; here symbols)
_FEED_STAT_OF_ERROR = {E_UNKNOWN: "missing_ref", E_DUP: "dup_ref", E_OVER: "clamped", E_BAD: "rejected",
                       E_PATTERN: "unknown", E_PAIR: "unknown", E_SIDE: "unknown", E_CLEAR: "unknown"}


# ----------------------------------------------------------------------------- records -> stream

@hot
def _px(p):
    """Vendor price -> stream price (dollars x 10,000), or -1 if it is not a usable price."""
    if p == UNDEF_PRICE or p <= 0 or p % PRICE_DIV != 0:
        return -1
    return p // PRICE_DIV


@hot
def _side(c):
    """Vendor side letter -> 0 bid, 1 ask, -1 anything else."""
    if c == V_BID:
        return 0
    if c == V_ASK:
        return 1
    return -1


@alloc
def _apply(b, mtype, side, price, size, oid, old_oid, i, ts):
    """lobzip.book.apply_message, growing the book when it is full."""
    st = apply_message(b, mtype, side, price, size, oid, old_oid, i, ts)
    if st == ERR_FULL:
        b = grow_book(b)
        st = apply_message(b, mtype, side, price, size, oid, old_oid, i, ts)
    return b, st


@alloc
def _kernel(ts, seq, action, side, price, size, oid, flags,
            o_ts, o_type, o_side, o_price, o_size, o_rem, o_print, o_oid, o_old, o_seq, stat, err):
    """The records of one symbol, in feed order -> the rows of its stream. Returns the number
    of rows; on an error err[0] is its code and err[1] the record where it happened.

    Records with one `sequence` are one ITCH message (S1). The book `b` is our own: it gives
    side, limit price and shares left of the order a record refers to.
    """
    b = new_book(4096)
    n, m, i = len(ts), 0, 0
    stat[ST_RECORDS] = n
    while i < n:
        a = action[i]
        if a == A_CLEAR:                               # outside the ITCH messages: harmless on an empty book
            if b[M_LIVE] != 0:
                err[0], err[1] = E_CLEAR, i
                return m
            stat[ST_CLEAR_EMPTY] += 1
            i += 1
            continue
        j = i + 1
        while j < n and seq[j] == seq[i] and action[j] != A_CLEAR:
            j += 1
        k = j - i                                      # records i .. j-1 are one message
        if flags[j - 1] & F_LAST == 0:
            stat[ST_NO_LAST] += 1
        for q in range(i, j):
            if q < j - 1 and flags[q] & F_LAST != 0:
                stat[ST_LAST_INSIDE] += 1
            if flags[q] & F_MAYBE_BAD_BOOK != 0:
                stat[ST_BAD_BOOK] += 1
            if ts[q] != ts[i]:
                stat[ST_GROUP_TS] += 1
        t = ts[i]
        st = 0
        o_print[m], o_old[m] = 1, 0

        if k == 1 and a == A_TRADE:                    # P or Q: a trade that touches no visible order
            stat[ST_TRADE_ALONE] += 1
            if side[i] != V_NONE:
                stat[ST_TRADE_ALONE_SIDE] += 1
            if oid[i] != 0:
                stat[ST_TRADE_ALONE_OID] += 1
            i = j
            continue

        if k == 1 and a == A_ADD:                      # A (or F: the vendor dropped the MPID)
            sd, px, sz = _side(side[i]), _px(price[i]), size[i]
            if sd < 0 or px < 0 or sz <= 0 or sz > 2147483647:
                err[0], err[1] = E_BAD, i
                return m
            b, st = _apply(b, T_A, sd, px, sz, oid[i], 0, m, t)
            o_type[m], o_side[m], o_price[m], o_size[m], o_rem[m], o_oid[m] = T_A, sd, px, sz, sz, oid[i]
            stat[ST_ADD] += 1

        elif k == 1 and a == A_CANCEL:                 # D or X
            slot = book_find(b, oid[i])
            if slot < 0:
                err[0], err[1] = E_UNKNOWN, i
                return m
            sd, px, rem, sz = order_side(b, slot), order_price(b, slot), order_rem(b, slot), size[i]
            if sz <= 0 or sz > rem:
                err[0], err[1] = E_OVER if sz > rem else E_BAD, i
                return m
            if _side(side[i]) != sd:
                stat[ST_CANCEL_SIDE] += 1
            if price[i] == UNDEF_PRICE:
                stat[ST_CANCEL_UNDEF] += 1
            elif _px(price[i]) != px:
                stat[ST_CANCEL_PRICE] += 1
            mtype = T_D if sz == rem else T_X          # S5: a delete removes exactly what was left
            b, st = _apply(b, mtype, sd, px, sz, oid[i], 0, m, t)
            o_type[m], o_side[m], o_price[m], o_size[m], o_rem[m], o_oid[m] = mtype, sd, px, sz, rem - sz, oid[i]
            stat[ST_DELETE if mtype == T_D else ST_PARTIAL] += 1

        elif (k == 3 and a == A_TRADE and action[i + 1] == A_FILL and action[i + 2] == A_CANCEL) or \
                (k == 2 and a == A_FILL and action[i + 1] == A_CANCEL):       # E or C
            has_trade = k == 3
            f, c = j - 2, j - 1                        # the Fill and the Cancel
            if oid[f] != oid[c] or size[f] != size[c]:
                err[0], err[1] = E_PAIR, f
                return m
            slot = book_find(b, oid[c])
            if slot < 0:
                err[0], err[1] = E_UNKNOWN, c
                return m
            sd, rest_px, rem, sz = order_side(b, slot), order_price(b, slot), order_rem(b, slot), size[c]
            if sz <= 0 or sz > rem:
                err[0], err[1] = E_OVER if sz > rem else E_BAD, c
                return m
            if _side(side[f]) != sd:
                stat[ST_FILL_SIDE] += 1
            if _side(side[c]) != sd:
                stat[ST_CANCEL_SIDE] += 1
            if price[c] == UNDEF_PRICE:
                stat[ST_CANCEL_UNDEF] += 1
            elif _px(price[c]) != rest_px:
                stat[ST_CANCEL_PRICE] += 1
            exec_px = _px(price[f])                    # S6: the Fill carries the execution price
            if has_trade:
                if side[i] == V_NONE:
                    stat[ST_TRADE_SIDE_NONE] += 1
                elif _side(side[i]) != 1 - sd:         # documented: the Trade's side is the aggressor's
                    stat[ST_TRADE_SIDE] += 1
                if size[i] != sz:
                    stat[ST_TRADE_SIZE] += 1
                if oid[i] != 0:
                    stat[ST_TRADE_OID] += 1
                if _px(price[i]) != exec_px:
                    stat[ST_TRADE_PRICE] += 1
                    exec_px = _px(price[i])            # the printed price is the Trade's
            if exec_px < 0:
                err[0], err[1] = E_BAD, f
                return m
            if has_trade and exec_px == rest_px:       # an ITCH E prints at the order's own price
                mtype, out_px = T_E, rest_px
                stat[ST_EXEC] += 1
            else:
                mtype, out_px = T_C, exec_px
                o_print[m] = 1 if has_trade else 0
                stat[ST_EXEC_C if has_trade else ST_EXEC_C_NP] += 1
            b, st = _apply(b, mtype, sd, out_px, sz, oid[c], 0, m, t)
            o_type[m], o_side[m], o_price[m], o_size[m], o_rem[m], o_oid[m] = mtype, sd, out_px, sz, rem - sz, oid[c]

        elif k == 2 and a == A_CANCEL and action[i + 1] == A_ADD:             # U
            slot = book_find(b, oid[i])
            if slot < 0:
                err[0], err[1] = E_UNKNOWN, i
                return m
            sd, px, sz = order_side(b, slot), _px(price[i + 1]), size[i + 1]
            if px < 0 or sz <= 0 or sz > 2147483647:
                err[0], err[1] = E_BAD, i + 1
                return m
            if _side(side[i + 1]) != sd:
                err[0], err[1] = E_SIDE, i + 1
                return m
            if size[i] != order_rem(b, slot):
                stat[ST_REPLACE_SIZE] += 1
            if _side(side[i]) != sd:
                stat[ST_CANCEL_SIDE] += 1
            if price[i] == UNDEF_PRICE:
                stat[ST_CANCEL_UNDEF] += 1
            elif _px(price[i]) != order_price(b, slot):
                stat[ST_CANCEL_PRICE] += 1
            b, st = _apply(b, T_U, sd, px, sz, oid[i + 1], oid[i], m, t)
            o_type[m], o_side[m], o_price[m], o_size[m], o_rem[m] = T_U, sd, px, sz, sz
            o_oid[m], o_old[m] = oid[i + 1], oid[i]
            stat[ST_REPLACE] += 1

        else:
            err[0], err[1] = E_PATTERN, i
            return m

        if st < 0:                                     # the book refused the message
            err[0], err[1] = E_DUP if st == ERR_DUP else E_BAD, i
            return m
        o_ts[m], o_seq[m] = t, seq[i]
        m += 1
        i = j
    stat[ST_MESSAGES] = m
    stat[ST_LIVE_AT_END] = b[M_LIVE]
    return m


def _describe(rec, i, around=3) -> str:
    """A few records around record i, for an error message."""
    lo, hi = max(i - around, 0), min(i + around + 1, len(rec["sequence"]))
    rows = [f"{'>' if q == i else ' '} seq {int(rec['sequence'][q])} {chr(rec['action'][q])}{chr(rec['side'][q])} "
            f"px {int(rec['price'][q])} sz {int(rec['size'][q])} id {int(rec['order_id'][q])} "
            f"flags {int(rec['flags'][q])}" for q in range(lo, hi)]
    return "; ".join(rows)


def stream_from_records(rec: dict, date: str, tag: str = "") -> tuple[dict, dict]:
    """The vendor's records of ONE symbol and ONE Eastern day -> (stream, counters).

    rec: the columns REC_COLS in file order, already limited to the day and without snapshot
    records (see select_records). The stream has the columns, dtypes and units of
    lobzip.scale.wide (lobzip.data's module docstring describes them) and passed the same
    check, lobzip.data._check_stream. Raises ValueError with the reason when the records
    cannot be a faithful ITCH stream; nothing is repaired silently.
    """
    rec = {k: np.ascontiguousarray(rec[k], REC_COLS[k]) for k in REC_COLS}
    extra = {"none_records": 0, "records_out_of_sequence": 0, "clear_after_first_record": 0}
    keep = rec["action"] != A_NONE                        # "no action: does not affect the book"
    if not keep.all():
        extra["none_records"] = int((~keep).sum())
        rec = {k: v[keep] for k, v in rec.items()}
    # A Clear record has sequence 0 wherever it stands (real files, 2026-12-01: one opens each instrument's day,
    # and an instrument without resting orders at 00:00 UTC gets another before its next message). It is not a
    # message out of feed order, and it must be judged against the book AT ITS PLACE (the kernel refuses a
    # Clear on a book that holds orders): so for the order check it takes the sequence of the record after it.
    key = rec["sequence"]
    clear = rec["action"] == A_CLEAR
    if clear.any():
        extra["clear_after_first_record"] = int(clear[1:].sum())
        nxt = np.where(clear, len(key), np.arange(len(key)))
        nxt = np.minimum.accumulate(nxt[::-1])[::-1]      # the next record that is not a Clear
        key = np.where(nxt < len(key), key[np.minimum(nxt, len(key) - 1)], key[~clear].max() if (~clear).any() else 0)
        key = np.where(clear, key, rec["sequence"])
    back = np.diff(key) < 0
    if back.any():                                        # the file was not in feed order: restore it
        extra["records_out_of_sequence"] = int(back.sum())
        order = np.argsort(key, kind="stable")
        rec = {k: v[order] for k, v in rec.items()}
    n = len(rec["sequence"])
    out = {"ts": np.zeros(n, np.int64), "type": np.zeros(n, np.uint8), "side": np.zeros(n, np.uint8),
           "price": np.zeros(n, np.int64), "size": np.zeros(n, np.int64), "remaining": np.zeros(n, np.int64),
           "printable": np.zeros(n, np.uint8), "order_id": np.zeros(n, np.int64),
           "old_order_id": np.zeros(n, np.int64), "seq": np.zeros(n, np.int64)}
    stat, err = np.zeros(len(STATS), np.int64), np.zeros(2, np.int64)
    m = _kernel(rec["ts_event"], rec["sequence"], rec["action"], rec["side"], rec["price"], rec["size"],
                rec["order_id"], rec["flags"], out["ts"], out["type"], out["side"], out["price"], out["size"],
                out["remaining"], out["printable"], out["order_id"], out["old_order_id"], out["seq"], stat, err)
    if err[0]:
        raise _RecordError(int(err[0]), f"{tag}: record {int(err[1])} {ERRORS[int(err[0])]} "
                                        f"[{_describe(rec, int(err[1]))}]")
    if m == 0:
        raise ValueError(f"{tag}: no visible-book message")
    s = {
        "ts": out["ts"][:m] - data.midnight_utc_ns(date),                               # S3
        "type": out["type"][:m].copy(),
        "side": out["side"][:m].copy(),
        "price": out["price"][:m].copy(),
        "size": out["size"][:m].astype(np.int32),
        "remaining": out["remaining"][:m].astype(np.int32),
        "printable": out["printable"][:m].copy(),
        "order_id": out["order_id"][:m].copy(),
        "old_order_id": out["old_order_id"][:m].copy(),
        "mpid": np.zeros(m, np.uint32),                                                 # the vendor drops it
        "seq": out["seq"][:m] + SEQ_OFFSET,                                             # S2
    }
    assert tuple(s) == data.STREAM_COLUMNS and all(s[k].dtype == wide.DTYPES[k] for k in s)
    action_letters = np.frombuffer(data.ACTION_OF_TYPE.encode(), np.uint8)[s["type"]]
    data._check_stream(s, action_letters, tag)            # the same check as for a parsed ITCH file
    return s, {**dict(zip(STATS, stat.tolist())), **extra}


class _RecordError(ValueError):
    """A ValueError that remembers which of ERRORS it is."""

    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


def vendor_view(s: dict) -> tuple[dict, dict]:
    """A stream parsed from Nasdaq's own file, reduced to what the vendor's records keep.

    Returns (stream, counts of the rows that changed). This is the documented difference
    between a pack made from a raw ITCH file and one made from vendor records of the same
    day; the converter is right when convert(vendor records) == vendor_view(ITCH stream).

      attribution            F becomes A and mpid becomes 0 (the vendor drops the MPID)
      cancel_to_zero         an X that leaves nothing would be read as a D
      c_at_resting_price     a PRINTABLE C at the order's own limit price would be read as an E
    The last two never happen on the 96 panel symbol-days of the train and validation days
    (measured 2026-12-01: 0 of 477,024 X and 0 of 38,578 C), so in practice only the first.
    """
    out = {k: v.copy() for k, v in s.items()}
    t = s["type"]
    f_rows = t == T_F
    out["type"][f_rows] = T_A
    out["mpid"][:] = 0
    x0 = (t == T_X) & (s["remaining"] == 0)
    out["type"][x0] = T_D
    c_rows = np.flatnonzero((t == T_C) & (s["printable"] == 1))
    at_rest = c_rows[_creation_price(s, s["order_id"][c_rows]) == s["price"][c_rows]]
    out["type"][at_rest] = T_E
    return out, {"attribution": int(f_rows.sum()), "mpid_nonzero": int((s["mpid"] != 0).sum()),
                 "cancel_to_zero": int(x0.sum()), "c_at_resting_price": int(len(at_rest))}


def _creation_price(s, ids):
    """Limit price of the orders `ids`: the price of the A, F or U row that created each."""
    if len(ids) == 0:
        return np.zeros(0, np.int64)
    made = np.flatnonzero((s["type"] <= T_F) | (s["type"] == T_U))
    order = np.argsort(s["order_id"][made], kind="stable")
    made_ids = s["order_id"][made][order]
    pos = np.minimum(np.searchsorted(made_ids, ids), max(len(made_ids) - 1, 0))
    if len(made_ids) == 0 or (made_ids[pos] != ids).any():
        raise ValueError("a message refers to an order that no message created")
    return s["price"][made][order][pos]


# ----------------------------------------------------------------------------- reading DBN files

def _open(path):
    """A DBN file as a plain byte reader, decompressed when it is zstd."""
    f = open(path, "rb")
    magic = f.read(4)
    f.seek(0)
    zstd = magic == b"\x28\xb5\x2f\xfd" or (magic[1:] == b"\x2a\x4d\x18" and 0x50 <= magic[0] <= 0x5f)
    if zstd:                                              # a zstd frame, or a skippable frame before one
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(f, read_size=4 << 20, read_across_frames=True)
    return f


def _fill(reader, buf) -> int:
    """Read into `buf` until it is full or the file ends. Returns the bytes read."""
    view, got = memoryview(buf), 0
    while got < len(buf):
        k = reader.readinto(view[got:])
        if not k:
            break
        got += k
    return got


def read_header(path) -> dict:
    """The metadata header of a DBN file, decoded by the vendor's own library (databento_dbn)."""
    try:
        import databento_dbn
    except ImportError as exc:                            # pragma: no cover
        raise ImportError("reading DBN files needs the vendor's library: uv pip install databento-dbn") from exc
    with _open(path) as r:
        head = bytearray(8)
        if _fill(r, head) != 8 or bytes(head[:3]) != b"DBN":
            raise ValueError(f"{path}: not a DBN file")
        body = bytearray(int.from_bytes(head[4:8], "little"))
        if _fill(r, body) != len(body):
            raise ValueError(f"{path}: the metadata header is cut off")
    md = databento_dbn.Metadata.decode(bytes(head + body))
    return {"path": str(path), "header_bytes": 8 + len(body), "version": int(md.version), "dataset": md.dataset,
            "schema": str(md.schema) if md.schema is not None else None, "start": int(md.start),
            "end": int(md.end) if md.end is not None else None, "ts_out": bool(md.ts_out),
            "stype_in": str(md.stype_in) if md.stype_in is not None else None, "stype_out": str(md.stype_out),
            "symbols": list(md.symbols), "not_found": list(md.not_found), "partial": list(md.partial),
            "mappings": {sym: [(str(iv["start_date"]), str(iv["end_date"]), str(iv["symbol"])) for iv in ivs]
                         for sym, ivs in md.mappings.items()}}


def iter_records(path, rows: int = 4_000_000, header: dict | None = None):
    """Yield the MBO records of a DBN file as numpy arrays of at most `rows` records.

    The arrays are views of one buffer that is reused: copy what you keep. A file that holds
    anything but MBO records, or ends in the middle of a record, raises ValueError.
    """
    header = header or read_header(path)
    dtype = MBO_DTYPE
    if header["ts_out"]:                                  # live data: 8 more bytes per record
        dtype = np.dtype(MBO_DTYPE.descr + [("ts_out", "<u8")])
    buf = bytearray(rows * dtype.itemsize)
    with _open(path) as r:
        skip = bytearray(header["header_bytes"])
        _fill(r, skip)
        while True:
            got = _fill(r, buf)
            if got == 0:
                return
            if got % dtype.itemsize:
                raise ValueError(f"{path}: ends in the middle of a record (cut off download?)")
            arr = np.frombuffer(buf, dtype, count=got // dtype.itemsize)
            if (arr["rtype"] != RTYPE_MBO).any() or (arr["length"] != dtype.itemsize // 4).any():
                raise ValueError(f"{path}: holds records that are not MBO records of {dtype.itemsize} bytes "
                                 "(another schema, or a file of mixed record types)")
            yield arr


def dbn_files(path) -> list[Path]:
    """`path` itself if it is a file; if it is a folder, its DBN data files (searched one
    level down too, where the vendor's batch download puts them), ordered by the start time in
    their headers, then by name."""
    path = Path(path)
    if path.is_file():
        return [path]
    found = [p for pattern in ("*.dbn", "*.dbn.zst", "*/*.dbn", "*/*.dbn.zst") for p in path.glob(pattern)]
    if not found:
        raise FileNotFoundError(f"no .dbn or .dbn.zst file in {path}")
    return sorted(found, key=lambda p: (read_header(p)["start"], p.name))


# ----------------------------------------------------------------------------- which id is which symbol

def load_symbology(path) -> dict:
    """A symbology file -> {raw symbol: [(first date, end date, instrument id), ...]}.

    Accepts what the vendor's client returns from `symbology.resolve` (and what a batch
    download ships as symbology.json): {"result": {symbol: [{"d0", "d1", "s"}, ...]}}, in
    either direction (symbol -> id or id -> symbol).
    """
    obj = json.loads(Path(path).read_text())
    result = obj.get("result", obj)
    out = {}
    for key, intervals in result.items():
        for iv in intervals:
            d0, d1 = iv.get("d0", iv.get("start_date")), iv.get("d1", iv.get("end_date"))
            value = str(iv.get("s", iv.get("symbol")))
            sym, ident = (value, key) if str(key).isdigit() and not value.isdigit() else (key, value)
            out.setdefault(str(sym), []).append((str(d0), str(d1), str(ident)))
    return out


def ids_on(mappings: dict, date: str) -> tuple[dict, dict]:
    """The instrument id of each symbol on `date` -> ({symbol: id}, {symbol: why it has none}).

    An interval covers its first date up to, not including, its end date (the vendor's dates
    are UTC dates; an Eastern trading day starts and trades on the UTC date of the same name).
    A symbol with two different ids on the date, or an id claimed by two symbols, is refused.
    """
    ids, problems = {}, {}
    for sym, intervals in mappings.items():
        hits = {ident for d0, d1, ident in intervals if d0 <= date < d1 or d0 == d1 == date}
        if len(hits) == 1 and next(iter(hits)).isdigit():
            ids[sym] = int(next(iter(hits)))
        elif len(hits) > 1:
            problems[sym] = f"{len(hits)} instrument ids on {date}: {sorted(hits)}"
    owner = {}
    for sym, ident in sorted(ids.items()):
        owner.setdefault(ident, []).append(sym)
    for ident, syms in owner.items():
        if len(syms) > 1:
            for sym in syms:
                problems[sym] = f"instrument id {ident} is claimed by {syms} on {date}"
                del ids[sym]
    return ids, problems


def day_window(date: str) -> tuple[int, int]:
    """[00:00 US/Eastern of `date`, 00:00 of the next day) in UTC nanoseconds. A Nasdaq day
    runs 04:00 to 20:00 Eastern, so in winter its last hour lies on the next UTC date."""
    nxt = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
    return data.midnight_utc_ns(date), data.midnight_utc_ns(nxt)


def select_records(arr, date: str, counts: dict) -> np.ndarray:
    """Which records of a chunk belong to the Eastern day `date` and are not snapshot records
    (S8). Adds what it saw to `counts`."""
    lo, hi = day_window(date)
    ts = arr["ts_event"]
    in_day = (ts >= np.uint64(lo)) & (ts < np.uint64(hi))
    snap = (arr["flags"] & F_SNAPSHOT) != 0
    counts["records_read"] = counts.get("records_read", 0) + len(arr)
    counts["snapshot_records"] = counts.get("snapshot_records", 0) + int(snap.sum())
    counts["outside_the_day"] = counts.get("outside_the_day", 0) + int((~in_day & ~snap).sum())
    return in_day & ~snap


def read_symbol(dbn, symbol: str, date: str, symbology=None) -> tuple[dict, dict]:
    """All records of one symbol on one day, in memory -> (the columns REC_COLS, counts).
    For a small file (validate.py); whole days go through convert_day."""
    files = dbn_files(dbn)
    headers = [read_header(f) for f in files]
    ids, problems = ids_on(_mappings(headers, symbology), date)
    if symbol not in ids:
        raise ValueError(f"{symbol}: " + problems.get(symbol, f"no instrument id on {date} in the symbol mapping"))
    counts, parts = {"instrument_id": ids[symbol]}, []
    for f, h in zip(files, headers):
        for arr in iter_records(f, header=h):
            keep = select_records(arr, date, counts) & (arr["instrument_id"] == ids[symbol])
            parts.append(arr[keep])
    recs = np.concatenate(parts) if parts else np.zeros(0, MBO_DTYPE)
    counts["records_of_the_symbol"] = len(recs)
    return _columns(recs), counts


def _columns(recs) -> dict:
    """Structured MBO records -> the plain columns the kernel takes."""
    if len(recs) and int(recs["order_id"].max()) >= 2**63:
        raise ValueError("an order id does not fit 63 bits")
    return {k: np.ascontiguousarray(recs[k]).astype(dtype) for k, dtype in REC_COLS.items()}


def _mappings(headers, symbology) -> dict:
    """The symbol mapping to use: the symbology file if one is given, else the files' headers
    (a download of ALL symbols has none in its header: then the file is needed)."""
    if symbology is not None:
        return symbology if isinstance(symbology, dict) else load_symbology(symbology)
    merged = {}
    for h in headers:
        for sym, intervals in h["mappings"].items():
            merged.setdefault(sym, [])
            merged[sym] += [iv for iv in intervals if iv not in merged[sym]]
    if not merged:
        raise ValueError("the DBN header has no symbol mapping (a download of all symbols): give a symbology file "
                         "(fetch.py writes one)")
    return merged


# ----------------------------------------------------------------------------- one day -> a pack

class _Writer(wide.PackWriter):
    """wide.PackWriter for streams that a worker process has already compressed with
    wide.pack_stream and read back. Same files, same index (a test compares the bytes)."""

    def add_packed(self, symbol: str, blob: bytes, n: int) -> None:
        self.out.write(blob)
        self.sha.update(blob)
        self.entries[symbol] = [self.offset, len(blob), n]
        self.offset += len(blob)


def _spill(parts: list, folder: Path, k: int, n_symbols: int) -> np.ndarray:
    """Sort the collected records by symbol (file order kept inside a symbol), write one file
    per column, return where each symbol starts. (As lobzip.scale.wide._spill.)"""
    sym = np.concatenate([p["sym"] for p in parts])
    order = np.argsort(sym, kind="stable")
    for name, dtype in _SPILL_DTYPES.items():
        np.save(folder / f"{k}_{name}.npy", np.concatenate([p[name] for p in parts]).astype(dtype, copy=False)[order])
    return np.searchsorted(sym[order], np.arange(n_symbols + 1))


def _partition(files, headers, date, id_of_symbol: list, tmp: Path, spill_rows: int, read_rows: int, log):
    """Pass 1: read every file once, keep the day's records of the wanted symbols, and write
    them to temporary files sorted by symbol. Memory: one read buffer and one spill."""
    ids = np.array(id_of_symbol, np.int64)
    by_id = np.argsort(ids, kind="stable")
    sorted_ids = ids[by_id]
    sym_dtype = np.uint16 if len(ids) < 65536 else np.int32          # uint16 sorts in linear time
    counts = {"by_action": np.zeros(256, np.int64), "itch_messages_seen": 0, "records_kept": 0}
    parts, held, bounds, last_seq = [], 0, [], -1
    for f, h in zip(files, headers):
        for arr in iter_records(f, read_rows, header=h):
            keep = select_records(arr, date, counts)
            counts["by_action"] += np.bincount(arr["action"][keep], minlength=256)
            seq = arr["sequence"][keep]
            if len(seq):                                  # records of one message are neighbours and share a sequence
                counts["itch_messages_seen"] += int(np.count_nonzero(np.diff(seq))) + int(int(seq[0]) != last_seq)
                last_seq = int(seq[-1])
            if len(sorted_ids):
                inst = arr["instrument_id"].astype(np.int64)
                pos = np.minimum(np.searchsorted(sorted_ids, inst), len(sorted_ids) - 1)
                keep &= sorted_ids[pos] == inst
                rows = arr[keep]
                if len(rows):
                    if int(rows["order_id"].max()) >= 2**63:
                        raise ValueError(f"{f}: an order id does not fit 63 bits")
                    part = {name: np.ascontiguousarray(rows[name]) for name in _SPILL_DTYPES}
                    part["sym"] = by_id[pos[keep]].astype(sym_dtype)
                    parts.append(part)
                    held += len(rows)
            if held >= spill_rows:
                bounds.append(_spill(parts, tmp, len(bounds), len(ids)))
                counts["records_kept"] += held
                parts, held = [], 0
                log(f"  read {counts['records_read']:,} records, kept {counts['records_kept']:,}")
    if parts:
        bounds.append(_spill(parts, tmp, len(bounds), len(ids)))
        counts["records_kept"] += held
    counts["by_action"] = {chr(c): int(v) for c, v in enumerate(counts["by_action"]) if v}
    return bounds, counts


_chunks = {}                                              # per process: (folder, chunk) -> memory-mapped columns


def _gather(tmp: str, segs) -> dict:
    """The records of one symbol from the sorted chunks, as the kernel's columns."""
    cols = {name: [] for name in _SPILL_DTYPES}
    for k, lo, hi in segs:
        if (tmp, k) not in _chunks:
            _chunks[(tmp, k)] = {name: np.load(Path(tmp) / f"{k}_{name}.npy", mmap_mode="r") for name in _SPILL_DTYPES}
        for name in cols:
            cols[name].append(_chunks[(tmp, k)][name][lo:hi])
    return {name: np.concatenate(v).astype(REC_COLS[name]) for name, v in cols.items()}


def _symbol_job(job):
    """Pass 2, one symbol (runs in a worker): records -> stream -> compressed and read back.
    Returns (symbol, bytes or None, messages, counters or None, error text or None, error code)."""
    tmp, segs, date, sym, verify = job
    try:
        s, stat = stream_from_records(_gather(tmp, segs), date, f"{sym} {date}")
    except ValueError as exc:
        return sym, None, 0, None, str(exc), getattr(exc, "code", 0)
    n = len(s["ts"])
    blob = wide.pack_stream(s)
    if verify:
        back = wide.unpack_stream(blob, n)
        if not all(np.array_equal(back[k], s[k]) and back[k].dtype == wide.DTYPES[k] for k in wide.DTYPES):
            raise RuntimeError(f"{sym} {date}: the compressed stream does not read back")
    return sym, blob, n, stat, None, 0


def convert_day(date: str, symbols, dbn, pack_dir=None, symbology=None, tmp_dir=None, workers: int = 1,
                spill_rows: int = 16_000_000, read_rows: int = 4_000_000, verify: bool = True, log=print) -> dict:
    """Write the pack of `symbols` for one Eastern day from the vendor's records.

    dbn: a DBN file or a folder of them (.dbn or .dbn.zst). symbols: a list, or "ALL" for
    every symbol the mapping names on that day. symbology: a file made by the vendor's
    `symbology.resolve`, or None to use the mapping in the files' headers.
    Returns the index, which is also saved; its keys are those of lobzip.scale.wide.convert_day
    plus "source" and "dbn" (what the conversion counted). A symbol without an instrument id
    or without a visible-book message that day is under "absent"; one whose records cannot be
    a faithful ITCH stream is under "failed" with the reason.
    tmp_dir: where the sorted chunks go (deleted at the end); 35 bytes per kept record.
    Memory: `read_rows` records of 56 bytes, plus about 100 bytes per record of one spill.
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    if date == data.TEST_DATE:
        raise ValueError(f"{date} is the TEST day: it is not converted from a second source")
    t0 = time.time()
    files = dbn_files(dbn)
    headers = [read_header(f) for f in files]
    for h in headers:
        if h["dataset"] != DATASET or h["schema"] != "mbo":
            raise ValueError(f"{h['path']}: dataset {h['dataset']}, schema {h['schema']}; expected {DATASET}, mbo")
    ids, problems = ids_on(_mappings(headers, symbology), date)
    symbols = sorted(ids) if isinstance(symbols, str) and symbols.upper() == "ALL" else [str(s).upper() for s in symbols]
    if len(set(symbols)) != len(symbols):
        raise ValueError("a symbol is listed twice")
    have = [s for s in symbols if s in ids]
    pack_file, _ = wide.pack_paths(date, pack_dir)
    pack_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tmp_dir) if tmp_dir else pack_file.parent / f"tmp_dbn_{date}_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        bounds, counts = _partition(files, headers, date, [ids[s] for s in have], tmp, spill_rows, read_rows, log)
        t_read = time.time() - t0
        log(f"dbn {date}: read {counts['records_read']:,} records in {t_read:.0f} s, kept {counts['records_kept']:,} "
            f"of {len(have):,} symbols")
        jobs = []
        for i, sym in enumerate(have):
            segs = [(k, int(b[i]), int(b[i + 1])) for k, b in enumerate(bounds) if b[i + 1] > b[i]]
            if segs:
                jobs.append((str(tmp), segs, date, sym, verify))
        with_records = {j[3] for j in jobs}
        absent = [s for s in symbols if s not in with_records and s not in problems]
        failed = {s: problems[s] for s in symbols if s in problems}
        totals, by_error = np.zeros(len(STATS), np.int64), {}
        extra = {"none_records": 0, "records_out_of_sequence": 0, "clear_after_first_record": 0}
        writer = _Writer(date, pack_dir, verify)
        if jobs:
            _symbol_job(min(jobs, key=lambda j: sum(hi - lo for _, lo, hi in j[1])))   # compile before the workers
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
        try:
            results = pool.map(_symbol_job, jobs, chunksize=4) if pool else map(_symbol_job, jobs)
            for sym, blob, n, stat, error, code in results:              # in the order of `symbols`
                if error is not None:
                    if "no visible-book message" in error:
                        absent.append(sym)
                    else:
                        failed[sym] = error
                        key = _FEED_STAT_OF_ERROR.get(code, "stream_check")
                        by_error[key] = by_error.get(key, 0) + 1
                    continue
                writer.add_packed(sym, blob, n)
                totals += np.array([stat[k] for k in STATS], np.int64)
                for k in extra:
                    extra[k] += stat[k]
        finally:
            if pool:
                pool.shutdown()
        absent = [s for s in symbols if s in set(absent)]                 # back in the order of the request
        feed_stats = {"messages": counts["itch_messages_seen"], "selected": len(have),
                      **{k: by_error.get(k, 0) for k in ("missing_ref", "unknown", "rejected", "dup_ref", "clamped")}}
        index = writer.close(
            raw_file=", ".join(f.name for f in files), absent=absent, failed=failed, mpids=[""],
            feed_stats=feed_stats, seconds={"parse": round(t_read, 1), "total": round(time.time() - t0, 1)},
            source="dbn",
            dbn={"dataset": DATASET, "files": [{"name": f.name, "bytes": f.stat().st_size, "start": h["start"],
                                               "end": h["end"], "dbn_version": h["version"]}
                                              for f, h in zip(files, headers)],
                 "symbology": "file" if symbology is not None else "dbn header", "seq_offset": SEQ_OFFSET,
                 "records_read": counts["records_read"], "snapshot_records": counts["snapshot_records"],
                 "outside_the_day": counts["outside_the_day"], "records_kept": counts["records_kept"],
                 "by_action": counts["by_action"], "failed_by_reason": by_error,
                 "counters": {**dict(zip(STATS, totals.tolist())), **extra}})
    finally:
        _chunks.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"pack {date} (from vendor records): {index['n_symbols']:,} symbols, {index['n_messages']:,} messages, "
        f"{index['pack_bytes'] / 1e9:.2f} GB ({index['pack_bytes'] / max(index['n_messages'], 1):.1f} bytes per message), "
        f"read {t_read:.0f} s, total {index['seconds']['total']:.0f} s; absent {len(absent)}, failed {len(failed)}")
    return index


# ----------------------------------------------------------------------------- the other direction
# What the vendor would have sent for a stream, according to the mapping at the top. Used by
# tests/test_dbn.py and by the rehearsals in experiments/13_dbn_days. It encodes the same
# reading of the documentation as the converter, in different code (array arithmetic here, a
# book and a loop there), so converting its output back proves that the two agree with each
# other. It does not prove that the reading is right: only a real vendor file can.

def _last_remaining(s, ids):
    """Shares left in the orders `ids` after the last message that names them as order_id."""
    if len(ids) == 0:
        return np.zeros(0, np.int64)
    order = np.argsort(s["order_id"], kind="stable")
    sorted_ids = s["order_id"][order]
    last = np.searchsorted(sorted_ids, ids, side="right") - 1
    if (sorted_ids[last] != ids).any():
        raise ValueError("a replace refers to an order that no message created")
    return s["remaining"][order][last].astype(np.int64)


def records_from_stream(s: dict, date: str, instrument_id: int, hidden_trades: dict | None = None,
                        trade_side: str = "aggressor", cancel_price: str = "resting",
                        recv_delay_ns: int = 180_000) -> np.ndarray:
    """The MBO records the vendor would send for stream `s` (structured array, MBO_DTYPE).

    hidden_trades: {"seq", "ts", "price", "size"} of the day's P and Q messages of the symbol
    (lobzip.data.load_trades has them); each becomes one Trade record with side N.
    trade_side, cancel_price: the two points the documentation leaves open, so that a test can
    show the converter does not depend on them: the Trade of an execution carries the
    aggressor's side ("aggressor"), none ("none") or the resting order's ("resting"); a Cancel
    carries the order's limit price ("resting") or no price ("undef").
    """
    t, n = s["type"], len(s["type"])
    midnight = data.midnight_utc_ns(date)
    per_type = np.array([1, 1, 1, 1, 3, 3, 2])           # A F D X E C U
    k = per_type[t]
    k[(t == T_C) & (s["printable"] == 0)] = 2             # no Trade record for a non-printable C
    first = np.cumsum(k) - k
    msg = np.repeat(np.arange(n), k)                      # the message each record comes from
    place = np.arange(int(k.sum())) - first[msg]          # its place among that message's records
    tm = t[msg]
    rec = np.zeros(len(msg), MBO_DTYPE)
    rec["length"], rec["rtype"], rec["publisher_id"] = MBO_DTYPE.itemsize // 4, RTYPE_MBO, 2
    rec["instrument_id"] = instrument_id
    rec["ts_event"] = s["ts"][msg] + midnight
    rec["ts_recv"] = rec["ts_event"] + np.uint64(recv_delay_ns)
    rec["ts_in_delta"] = recv_delay_ns
    rec["sequence"] = s["seq"][msg] - SEQ_OFFSET
    rec["flags"] = np.where(place == k[msg] - 1, F_LAST, 0)

    # the order's own limit price: on D, X, E rows the stream has it; C and U rows carry another price
    rest_px = s["price"].copy()
    c_rows, u_rows = t == T_C, t == T_U
    rest_px[c_rows] = _creation_price(s, s["order_id"][c_rows])
    rest_px[u_rows] = _creation_price(s, s["old_order_id"][u_rows])          # of the order being replaced
    old_left = np.zeros(n, np.int64)
    old_left[u_rows] = _last_remaining(s, s["old_order_id"][u_rows])
    side_letter = np.where(s["side"] == data.SIDE_BID, V_BID, V_ASK)
    aggressor = {"aggressor": np.where(s["side"] == data.SIDE_BID, V_ASK, V_BID), "none": np.full(n, V_NONE),
                 "resting": side_letter}[trade_side]
    px = s["price"] * PRICE_DIV
    cancel_px = rest_px * PRICE_DIV if cancel_price == "resting" else np.full(n, UNDEF_PRICE)

    action = np.zeros(len(msg), np.uint8)
    side = side_letter[msg]
    price = px[msg]
    size = s["size"].astype(np.int64)[msg]
    oid = s["order_id"][msg]
    add = tm <= T_F
    action[add] = A_ADD
    cancel = (tm == T_D) | (tm == T_X)
    action[cancel] = A_CANCEL
    price[cancel] = cancel_px[msg][cancel]
    execs = (tm == T_E) | (tm == T_C)
    role = place + 3 - k[msg]                             # 0 Trade, 1 Fill, 2 Cancel
    is_t, is_f, is_c = execs & (role == 0), execs & (role == 1), execs & (role == 2)
    action[is_t], action[is_f], action[is_c] = A_TRADE, A_FILL, A_CANCEL
    side[is_t] = aggressor[msg][is_t]
    oid[is_t] = 0                                         # "Nasdaq does not identify the aggressor's order"
    price[is_c] = cancel_px[msg][is_c]                    # Trade and Fill keep the execution price
    u_old, u_new = (tm == T_U) & (place == 0), (tm == T_U) & (place == 1)
    action[u_old], action[u_new] = A_CANCEL, A_ADD
    oid[u_old] = s["old_order_id"][msg][u_old]
    price[u_old] = cancel_px[msg][u_old]
    size[u_old] = old_left[msg][u_old]
    rec["action"], rec["side"], rec["price"], rec["size"], rec["order_id"] = action, side, price, size, oid

    if hidden_trades is not None:
        matched = np.asarray(hidden_trades["size"]) > 0   # a cross without matched shares is not in MBO
        h = np.zeros(int(matched.sum()), MBO_DTYPE)
        h["length"], h["rtype"], h["publisher_id"], h["instrument_id"] = 14, RTYPE_MBO, 2, instrument_id
        h["ts_event"] = np.asarray(hidden_trades["ts"])[matched] + midnight
        h["ts_recv"] = h["ts_event"] + np.uint64(recv_delay_ns)
        h["ts_in_delta"] = recv_delay_ns
        h["sequence"] = np.asarray(hidden_trades["seq"])[matched] - SEQ_OFFSET
        h["action"], h["side"], h["flags"] = A_TRADE, V_NONE, F_LAST
        h["price"] = np.asarray(hidden_trades["price"])[matched] * PRICE_DIV
        h["size"] = np.asarray(hidden_trades["size"])[matched]
        rec = merge_records([rec, h])
    return rec


def merge_records(parts: list) -> np.ndarray:
    """Records of several symbols (or sources) as one feed: ordered by sequence number, the
    records of one message staying together."""
    rec = np.concatenate(parts)
    return rec[np.argsort(rec["sequence"], kind="stable")]


def snapshot_records(s: dict, date: str, instrument_id: int, at_utc_ns: int) -> np.ndarray:
    """The synthetic book snapshot the vendor inserts at 00:00 UTC, for the orders of `s` that
    are live then: a Clear record, then one Add per order, all with the snapshot flag."""
    cut = int(np.searchsorted(s["ts"] + data.midnight_utc_ns(date), at_utc_ns))
    t = s["type"][:cut]
    made = (t <= T_F) | (t == T_U)
    gone = np.concatenate([s["order_id"][:cut][(~made) & (s["remaining"][:cut] == 0)],
                           s["old_order_id"][:cut][t == T_U]])
    rows = np.flatnonzero(made)
    rows = rows[~np.isin(s["order_id"][rows], gone)]
    head = {k: v[:cut] for k, v in s.items()}
    rec = np.zeros(len(rows) + 1, MBO_DTYPE)
    rec["length"], rec["rtype"], rec["publisher_id"], rec["instrument_id"] = 14, RTYPE_MBO, 2, instrument_id
    rec["ts_recv"] = at_utc_ns
    rec["flags"] = F_SNAPSHOT | F_BAD_TS_RECV
    rec["flags"][-1] |= F_LAST
    rec["action"][0], rec["side"][0], rec["price"][0] = A_CLEAR, V_NONE, UNDEF_PRICE
    rec["ts_event"][0] = at_utc_ns
    rec["action"][1:] = A_ADD
    rec["side"][1:] = np.where(s["side"][rows] == data.SIDE_BID, V_BID, V_ASK)
    rec["price"][1:] = s["price"][rows] * PRICE_DIV
    rec["size"][1:] = _last_remaining(head, s["order_id"][rows])
    rec["order_id"][1:] = s["order_id"][rows]
    rec["ts_event"][1:] = s["ts"][rows] + data.midnight_utc_ns(date)
    rec["sequence"][1:] = s["seq"][rows] - SEQ_OFFSET
    return rec


def insert_snapshot(rec: np.ndarray, snap: np.ndarray) -> np.ndarray:
    """Put snapshot records where the vendor does: before the first record received at or
    after the snapshot's time."""
    at = int(np.searchsorted(rec["ts_recv"], snap["ts_recv"][0]))
    return np.concatenate([rec[:at], snap, rec[at:]])


def write_dbn(path, rec, mappings: dict | None, start_ns: int, end_ns: int, level: int = 1, threads: int = 2) -> None:
    """Write MBO records as a DBN file (zstd-compressed when the name ends in .zst), with a
    header made by the vendor's own library. rec: one array of MBO_DTYPE, or an iterable of
    them (written one after the other, for files larger than memory). mappings: {symbol:
    [(first date, end date, id)]}, or None for a file without a symbol mapping, as a download
    of all symbols is."""
    import databento_dbn as d
    from types import SimpleNamespace as NS

    maps = [NS(raw_symbol=sym, intervals=[NS(start_date=dt.date.fromisoformat(a), end_date=dt.date.fromisoformat(b),
                                             symbol=str(i)) for a, b, i in ivs])
            for sym, ivs in (mappings or {}).items()]
    head = d.Metadata(dataset=DATASET, start=int(start_ns), end=int(end_ns), stype_in=d.SType.RAW_SYMBOL,
                      stype_out=d.SType.INSTRUMENT_ID, schema=d.Schema.MBO,
                      symbols=sorted(mappings) if mappings else ["ALL_SYMBOLS"], partial=[], not_found=[],
                      mappings=maps).encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = [rec] if isinstance(rec, np.ndarray) else rec
    with open(path, "wb") as f:
        if path.name.endswith(".zst"):
            import zstandard
            f = zstandard.ZstdCompressor(level=level, threads=threads).stream_writer(f, closefd=False)
        f.write(head)
        for block in blocks:
            if block.dtype != MBO_DTYPE:
                raise ValueError("write_dbn takes records of MBO_DTYPE")
            f.write(memoryview(np.ascontiguousarray(block)).cast("B"))
        if path.name.endswith(".zst"):
            f.close()                                     # ends the zstd frame; the file itself closes below
