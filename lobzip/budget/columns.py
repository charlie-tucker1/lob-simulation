"""Byte representations of one symbol-day, as handed to general-purpose compressors.

Five representations, from "what is on disk" to "what a book-aware engineer would store":

    a  csv        lobzip.data.csv_bytes
    b  packed     lobzip.data.packed_bytes: one 43-byte record per message
    c  columns    the same ten fields, each stored as its own array (same widths as b)
    d  delta      c after the stateless transforms of a tick database: time deltas, price
                  deltas and id deltas against the previous row (signed values zigzag-coded)
    e  canon      the canonical RELATIVE events of lobzip.book (offsets from the touch, level
                  index and queue rank instead of order ids), dense columns (a column holds
                  only the messages for which the field exists) in the narrowest of 1, 2, 4
                  or 8 bytes that fits. Track B; Track A adds the new order ids.

Each function returns an ordered dict {column name: bytes}. "Columns together" is the
concatenation in that order. canon_from_columns inverts representation e, which is what makes
"e + xz" a real codec: xz -d, then canon_from_columns, then book.decode_canonical.
"""
from __future__ import annotations

import numpy as np

from .. import data
from ..book import NO_REF

# representation c / d: (column, dtype) in packed-struct order
RAW_COLUMNS = (("ts", "<u8"), ("type", "u1"), ("side", "u1"), ("price", "<u4"), ("size", "<u4"),
               ("remaining", "<u4"), ("printable", "u1"), ("order_id", "<u8"),
               ("old_order_id", "<u8"), ("mpid", "<u4"))

# The raw stream has no clean "ref" / "id" split (order_id is both), so c and d are reported
# per column and mapped to these coarse groups.
RAW_GROUP = {"ts": "time", "type": "type", "side": "side", "price": "price", "size": "size",
             "remaining": "size", "printable": "misc", "order_id": "ref+id",
             "old_order_id": "ref+id", "mpid": "misc"}

# representation e: column -> field group
CANON_GROUP = {"dt": "time", "type": "type", "side_new": "side", "off": "price",
               "price_abs": "price", "sub": "price", "size": "size", "ref_side": "ref",
               "ref_level": "ref", "ref_rank": "ref", "mpid": "misc", "printable": "misc",
               "new_id": "id"}


def zigzag(v):
    """Signed -> unsigned: 0, -1, 1, -2, 2 -> 0, 1, 2, 3, 4 (numpy int64 in, uint64 out)."""
    v = np.asarray(v, dtype=np.int64)
    return ((v << 1) ^ (v >> 63)).astype(np.uint64)


def unzigzag(u):
    u = np.asarray(u, dtype=np.uint64)
    return (u >> np.uint64(1)).astype(np.int64) ^ -(u & np.uint64(1)).astype(np.int64)


def narrow(u) -> np.ndarray:
    """A non-negative integer array in the narrowest little-endian unsigned type that fits."""
    u = np.asarray(u)
    top = int(u.max()) if u.size else 0
    for dt in ("u1", "<u2", "<u4", "<u8"):
        if top <= np.iinfo(dt).max:
            return u.astype(dt)
    raise ValueError("value does not fit 64 bits")


def raw_columns(stream) -> dict[str, bytes]:
    """Representation c: the ten coded columns, one array each."""
    return {name: np.asarray(stream[name]).astype(dt).tobytes() for name, dt in RAW_COLUMNS}


def delta_columns(stream) -> dict[str, bytes]:
    """Representation d: time, price and id as differences from the previous row.

    ts            ts[i] - ts[i-1] (never negative)
    price         zigzag(price[i] - price[i-1])
    order_id      zigzag(order_id[i] - order_id[i-1])
    old_order_id  order_id - old_order_id on a replace (the new id is the larger), else 0
    The first row is differenced against 0. Everything else is unchanged. Widths as in c.
    """
    def diff(a):
        a = np.asarray(a, dtype=np.int64)
        return np.diff(a, prepend=np.int64(0))

    out = raw_columns(stream)
    is_u = stream["type"] == data.T_U
    out["ts"] = diff(stream["ts"]).astype("<u8").tobytes()
    out["price"] = zigzag(diff(stream["price"])).astype("<u4").tobytes()
    out["order_id"] = zigzag(diff(stream["order_id"])).astype("<u8").tobytes()
    gap = np.where(is_u, stream["order_id"] - stream["old_order_id"], 0)
    out["old_order_id"] = zigzag(gap).astype("<u8").tobytes()
    return out


def undelta_columns(cols: dict[str, bytes]) -> dict[str, np.ndarray]:
    """Inverse of delta_columns: the ten coded columns with the stream dtypes."""
    get = lambda name, dt: np.frombuffer(cols[name], dtype=dt)
    s = {"ts": np.cumsum(get("ts", "<u8").astype(np.int64)),
         "type": get("type", "u1").copy(), "side": get("side", "u1").copy(),
         "price": np.cumsum(unzigzag(get("price", "<u4"))),
         "size": get("size", "<u4").astype(np.int32),
         "remaining": get("remaining", "<u4").astype(np.int32),
         "printable": get("printable", "u1").copy(),
         "order_id": np.cumsum(unzigzag(get("order_id", "<u8"))),
         "mpid": get("mpid", "<u4").copy()}
    gap = unzigzag(get("old_order_id", "<u8"))
    s["old_order_id"] = np.where(s["type"] == data.T_U, s["order_id"] - gap, 0)
    return s


def canon_columns(canon, track="B") -> dict[str, np.ndarray]:
    """Representation e as arrays (use canon_bytes for the bytes).

    dt         every message, ns
    type       every message
    side_new   A F: side of the new order
    ref_side   D X E C U: side of the referenced order
    ref_level  D X E C U: level index of the referenced order (0 = best)
    ref_rank   D X E C U: queue position from the front
    off        A F U C: zigzag of the tick offset from the same-side best; from the opposite
               best when the same side is empty; 0 when both are empty
    price_abs  A F arriving in an empty book: the price itself
    sub        A F U C: price % 100
    size       all but D
    mpid       F
    printable  C
    new_id     A F U (Track A only): zigzag of the difference from the previous new id
    """
    t = canon["type"]
    add = t <= data.T_F
    ref = ~add
    priced = add | (t == data.T_U) | (t == data.T_C)
    same, opp = canon["off_same"].astype(np.int64), canon["off_opp"].astype(np.int64)
    empty = (same == NO_REF) & (opp == NO_REF)
    off = np.where(same != NO_REF, same, np.where(opp != NO_REF, opp, 0))
    cols = {
        "dt": canon["dt"], "type": t, "side_new": canon["side"][add],
        "ref_side": canon["side"][ref], "ref_level": canon["ref_level"][ref],
        "ref_rank": canon["ref_rank"][ref], "off": zigzag(off[priced]),
        "price_abs": canon["price"][priced & empty], "sub": canon["sub"][priced],
        "size": canon["size"][t != data.T_D], "mpid": canon["mpid"][t == data.T_F],
        "printable": canon["printable"][t == data.T_C],
    }
    if track == "A":
        new = add | (t == data.T_U)
        cols["new_id"] = zigzag(np.diff(canon["new_id"][new], prepend=np.int64(0)))
    elif track != "B":
        raise ValueError("track must be 'A' or 'B'")
    return {k: narrow(v) for k, v in cols.items()}


def canon_bytes(canon, track="B") -> dict[str, bytes]:
    return {k: v.tobytes() for k, v in canon_columns(canon, track).items()}


def canon_from_columns(cols: dict[str, np.ndarray]):
    """Inverse of canon_columns: (canon, new_ids).

    `canon` holds the fields book.decode_canonical(mode="relative") reads. new_ids is None for
    Track B columns. The price offset is written to both off_same and off_opp; the decoder
    picks whichever its own book says applies, exactly as the encoder did."""
    t = np.asarray(cols["type"], dtype=np.uint8)
    n = len(t)
    add = t <= data.T_F
    ref = ~add
    priced = add | (t == data.T_U) | (t == data.T_C)
    c = {"dt": np.asarray(cols["dt"], dtype=np.int64), "type": t,
         "side": np.zeros(n, np.uint8), "price": np.zeros(n, np.int64),
         "off_same": np.zeros(n, np.int32), "off_opp": np.zeros(n, np.int32),
         "sub": np.zeros(n, np.uint8), "size": np.zeros(n, np.int32),
         "mpid": np.zeros(n, np.uint32), "printable": np.ones(n, np.uint8),
         "ref_level": np.zeros(n, np.int32), "ref_rank": np.zeros(n, np.int32)}
    c["side"][add] = cols["side_new"]
    c["side"][ref] = cols["ref_side"]
    c["ref_level"][ref] = cols["ref_level"]
    c["ref_rank"][ref] = cols["ref_rank"]
    off = unzigzag(cols["off"])
    c["off_same"][priced] = off
    c["off_opp"][priced] = off
    c["sub"][priced] = cols["sub"]
    c["size"][t != data.T_D] = cols["size"]
    c["mpid"][t == data.T_F] = cols["mpid"]
    c["printable"][t == data.T_C] = cols["printable"]
    _deal_absolute_prices(c, np.asarray(cols["price_abs"], dtype=np.int64))
    new_ids = None
    if "new_id" in cols:
        new = add | (t == data.T_U)
        new_ids = np.zeros(n, np.int64)
        new_ids[new] = np.cumsum(unzigzag(cols["new_id"]))
    return c, new_ids


def _deal_absolute_prices(c, prices) -> None:
    """Write the absolute prices into c["price"] at the adds that arrive in an empty book.

    Which adds those are is only known by replaying the book. So replay: with price 0 the
    relative decoder stops at the first add that finds both sides empty (a price must be
    positive). That message gets the next absolute price, and the replay is repeated. It is
    one full decode per empty-book arrival, which is slow but rare (508 in 50 M adds)."""
    from .. import book

    for p in prices:
        try:
            book.decode_canonical(c, mode="relative")
        except ValueError as exc:
            words = str(exc).split()
            if words[:2] != ["canonical", "event"]:
                raise
            c["price"][int(words[2])] = p
        else:
            raise ValueError("more absolute prices than empty-book arrivals")
