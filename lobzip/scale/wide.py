"""Message streams of ANY list of symbols, straight from a raw day file, stored compressed.

    convert_day(date, symbols)     one pass over the raw file -> a "pack" (two files per day)
    pack = Pack(date)              open it
    pack.read("INTC")              the stream, exactly what lobzip.data.load_stream returns
    pack.n("INTC")                 its number of messages, without reading it

Why not lobzip.data.convert_day + load_stream. That route writes a Parquet table of the
chosen symbols and then reads it once per symbol with a filter. For 24 symbols that is fine;
for 2,000 it would scan a table of 230 million rows 2,000 times, and it needs a second pass
over the raw file for the MPID names. Here the parser (itch_book.Feed, the same C core the
itch2parquet command runs) hands its batches to us directly, they are sorted by symbol in
chunks that go to temporary files, and at the end every symbol's rows are gathered, turned
into a stream by the same rules as lobzip.data.build_stream, checked by the same
`_check_stream`, compressed and appended to the pack. Memory stays near two chunks.

A pack is `streams_<date>.pack` (the compressed streams, one after the other) and
`streams_<date>.json` (where each symbol starts, how many messages it has, the MPID names of
the day, the parser's counters, a SHA-256 of the pack file). One day of 2,000 symbols is a
few GB, so the six or eight days fit in a storage bucket and copy as a handful of big files.

Compression is lossless and simple: columns that count upwards (ts, seq, order_id) are stored
as differences, then every column goes through zstd. Each stream is read back and compared
with the original before it counts as written.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from lobzip import data
from lobzip.scale.universe import raw_file

PACK_DIR = data.DATA_DIR / "wide" / "packs"
PACK_VERSION = 1
DTYPES = {"ts": np.int64, "type": np.uint8, "side": np.uint8, "price": np.int64, "size": np.int32,
          "remaining": np.int32, "printable": np.uint8, "order_id": np.int64,
          "old_order_id": np.int64, "mpid": np.uint32, "seq": np.int64}
assert tuple(DTYPES) == data.STREAM_COLUMNS
DELTA = ("ts", "order_id", "seq")              # stored as differences from the row before
ZSTD_LEVEL = 3                 # measured on three symbol-days: 8 % larger than level 9, 4.6 times faster
# what the parser hands over per message, as kept in the temporary chunk files
_FEED_COLS = ("locate", "ts_event", "seq", "type", "action", "side", "price", "size", "remaining",
              "printable", "order_id", "old_order_id", "mpid")


# ----------------------------------------------------------------------------- one stream <-> bytes

def pack_stream(s: dict, level: int = ZSTD_LEVEL) -> bytes:
    """A stream as compressed bytes. `unpack_stream` gives every array back exactly."""
    import zstandard

    parts = []
    for name, dtype in DTYPES.items():
        a = np.ascontiguousarray(s[name], dtype)
        if name in DELTA:                       # int64 differences wrap around and so does cumsum
            a = np.diff(a, prepend=np.zeros(1, dtype))
        parts.append(a.tobytes())
    return zstandard.ZstdCompressor(level=level).compress(b"".join(parts))


def unpack_stream(blob: bytes, n: int) -> dict:
    """Inverse of pack_stream for a stream of n messages."""
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress(blob, max_output_size=n * 64 + 64)
    out, pos = {}, 0
    for name, dtype in DTYPES.items():
        size = n * np.dtype(dtype).itemsize
        a = np.frombuffer(raw, dtype, count=n, offset=pos)
        pos += size
        out[name] = np.cumsum(a, dtype=dtype) if name in DELTA else a.copy()
    if pos != len(raw):
        raise ValueError("pack entry has the wrong length")
    return out


# ----------------------------------------------------------------------------- rows -> stream

_TYPE_CODE = np.full(256, 255, np.uint8)
for _ch, _code in data.TYPE_CODE.items():
    _TYPE_CODE[ord(_ch)] = _code
_SIDE_CODE = np.full(256, 255, np.uint8)
_SIDE_CODE[ord("B")], _SIDE_CODE[ord("S")] = data.SIDE_BID, data.SIDE_ASK


def mpid_table(names) -> np.ndarray:
    """MPID names of a day, in the parser's index order -> their codes (four ASCII letters as
    a big-endian integer, the bytes on the wire). A name shorter than four letters is padded
    with spaces on the right, which is how ITCH pads it."""
    return np.array([data.mpid_code(str(x).strip().ljust(4)) if str(x).strip() else 0 for x in names],
                    dtype=np.uint32)


def stream_from_rows(c: dict, mpid_of_index: np.ndarray, date: str, tag: str) -> dict:
    """The parser's columns for ONE symbol (in feed order) -> a stream.

    The same arithmetic and the same checks as lobzip.data.build_stream, which reads these
    columns from Parquet instead."""
    for name in ("order_id", "old_order_id", "size", "remaining"):
        limit = 2**63 if name.endswith("id") else 2**31
        if len(c[name]) and int(c[name].max()) >= limit:
            raise ValueError(f"{tag}: {name} does not fit its stream dtype")
    s = {
        "ts": c["ts_event"].astype(np.int64) - data.midnight_utc_ns(date),
        "type": _TYPE_CODE[c["type"]],
        "side": _SIDE_CODE[c["side"]],
        "price": c["price"].astype(np.int64),
        "size": c["size"].astype(np.int32),
        "remaining": c["remaining"].astype(np.int32),
        "printable": c["printable"].astype(np.uint8),
        "order_id": c["order_id"].astype(np.int64),
        "old_order_id": c["old_order_id"].astype(np.int64),
        "mpid": mpid_of_index[c["mpid"]],
        "seq": c["seq"].astype(np.int64),
    }
    data._check_stream(s, c["action"], tag)
    return s


# ----------------------------------------------------------------------------- the pass

def _spill(parts: list, folder: Path, k: int) -> np.ndarray:
    """Sort the collected batches by symbol (feed order kept inside a symbol), write one file
    per column, return where each locate code starts."""
    loc = np.concatenate([p["locate"] for p in parts])
    order = np.argsort(loc, kind="stable")
    for name in _FEED_COLS:
        col = np.concatenate([p[name] for p in parts])
        if col.dtype.kind in "Sb":                       # one-letter columns and the flag: as bytes
            col = col.view(np.uint8)
        np.save(folder / f"{k}_{name}.npy", col[order])
    return np.searchsorted(loc[order], np.arange(65537))


def pack_paths(date: str, pack_dir=None) -> tuple[Path, Path]:
    d = Path(pack_dir) if pack_dir else PACK_DIR
    return d / f"streams_{date}.pack", d / f"streams_{date}.json"


class PackWriter:
    """Writes the pack of one day: add() the streams one by one, then close() with whatever
    else the index should record. The pack counts as written when its index exists."""

    def __init__(self, date: str, pack_dir=None, verify: bool = True):
        self.date, self.verify = date, verify
        self.pack_file, self.index_file = pack_paths(date, pack_dir)
        self.pack_file.parent.mkdir(parents=True, exist_ok=True)
        self.index_file.unlink(missing_ok=True)
        self.part = self.pack_file.with_name(self.pack_file.name + ".part")
        self.out = open(self.part, "wb")
        self.sha = hashlib.sha256()
        self.entries, self.offset = {}, 0

    def add(self, symbol: str, s: dict) -> None:
        n = len(s["ts"])
        blob = pack_stream(s)
        if self.verify:
            back = unpack_stream(blob, n)
            if not all(np.array_equal(back[k], s[k]) and back[k].dtype == DTYPES[k] for k in DTYPES):
                raise RuntimeError(f"{symbol} {self.date}: the compressed stream does not read back")
        self.out.write(blob)
        self.sha.update(blob)
        self.entries[symbol] = [self.offset, len(blob), n]
        self.offset += len(blob)

    def close(self, **extra) -> dict:
        self.out.close()
        self.part.replace(self.pack_file)
        index = {"version": PACK_VERSION, "date": self.date, "columns": list(DTYPES), "delta": list(DELTA),
                 "n_symbols": len(self.entries), "n_messages": int(sum(e[2] for e in self.entries.values())),
                 "pack_bytes": self.offset, "pack_sha256": self.sha.hexdigest(),
                 "absent": [], "failed": {}, **extra, "symbols": self.entries}
        tmp = self.index_file.with_name(self.index_file.name + ".part")
        tmp.write_text(json.dumps(index))
        tmp.replace(self.index_file)                      # the index is written last: no index, no pack
        return index


def convert_day(date: str, symbols, raw=None, pack_dir=None, tmp_dir=None, spill_rows: int = 16_000_000,
                verify: bool = True, log=print) -> dict:
    """Write the pack of `symbols` for one day. Returns the index (also saved as JSON).

    A symbol that is not in the day's stock directory or has no visible-book message is
    listed under "absent" and has no stream. A symbol whose rows break one of the stream
    checks is listed under "failed" with the reason, and has no stream either.
    tmp_dir: where the sorted chunks go (deleted at the end); about 60 bytes per message.
    """
    import itch_book

    symbols = [str(s).upper() for s in symbols]
    if len(set(symbols)) != len(symbols):
        raise ValueError("a symbol is listed twice")
    path = raw_file(date, raw)
    pack_file, _ = pack_paths(date, pack_dir)
    pack_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tmp_dir) if tmp_dir else pack_file.parent / f"tmp_{date}_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    feed = itch_book.Feed(str(path), date=dt.date.fromisoformat(date), price_type="fixed")
    locate, parts, held, bounds = {}, [], 0, []
    try:
        for batch in feed.batches(tables=("messages", "symbols"), rows=2_000_000, symbols=tuple(symbols)):
            locate.update(zip(batch.symbols["symbol"], batch.symbols["locate"]))
            if len(batch.messages["seq"]):
                parts.append(batch.messages)
                held += len(batch.messages["seq"])
            if held >= spill_rows:
                bounds.append(_spill(parts, tmp, len(bounds)))
                parts, held = [], 0
        if parts:
            bounds.append(_spill(parts, tmp, len(bounds)))
        stats = feed.stats
        mpid_names = [str(x) for x in feed.mpids]
        t_parse = time.time() - t0
        mpid_of_index = mpid_table(mpid_names)
        chunks = [{name: np.load(tmp / f"{k}_{name}.npy", mmap_mode="r") for name in _FEED_COLS if name != "locate"}
                  for k in range(len(bounds))]
        writer = PackWriter(date, pack_dir, verify)
        absent, failed = [], {}
        for sym in symbols:
            loc = locate.get(sym)
            segs = [(k, int(b[loc]), int(b[loc + 1])) for k, b in enumerate(bounds)] if loc is not None else []
            if sum(hi - lo for _, lo, hi in segs) == 0:
                absent.append(sym)
                continue
            cols = {name: np.concatenate([chunks[k][name][lo:hi] for k, lo, hi in segs if hi > lo])
                    for name in chunks[0]}
            try:
                writer.add(sym, stream_from_rows(cols, mpid_of_index, date, f"{sym} {date}"))
            except ValueError as exc:
                failed[sym] = str(exc)
        index = writer.close(
            raw_file=path.name, absent=absent, failed=failed, mpids=mpid_names,
            feed_stats={k: stats[k] for k in ("messages", "missing_ref", "crossed_books", "unknown", "malformed",
                                              "rejected", "dup_ref", "clamped", "selected") if k in stats},
            seconds={"parse": round(t_parse, 1), "total": round(time.time() - t0, 1)})
    finally:
        feed.close()
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"pack {date}: {index['n_symbols']:,} symbols, {index['n_messages']:,} messages, "
        f"{index['pack_bytes'] / 1e9:.2f} GB ({index['pack_bytes'] / max(index['n_messages'], 1):.1f} bytes per message), "
        f"parse {t_parse:.0f} s, total {index['seconds']['total']:.0f} s; "
        f"absent {len(absent)}, failed {len(failed)}")
    return index


# ----------------------------------------------------------------------------- reading

class Pack:
    """The streams of one day, read one symbol at a time."""

    def __init__(self, date: str, pack_dir=None):
        self.file, index_file = pack_paths(date, pack_dir)
        self.index = json.loads(index_file.read_text())
        if self.index["version"] != PACK_VERSION or self.index["columns"] != list(DTYPES):
            raise ValueError(f"{index_file}: written by another version of lobzip.scale.wide")
        self.date = date
        self.symbols = self.index["symbols"]

    def __contains__(self, symbol) -> bool:
        return symbol in self.symbols

    def n(self, symbol: str) -> int:
        return int(self.symbols[symbol][2])

    def read(self, symbol: str) -> dict:
        offset, length, n = self.symbols[symbol]
        with open(self.file, "rb") as f:
            f.seek(offset)
            blob = f.read(length)
        if len(blob) != length:
            raise ValueError(f"{self.file} is shorter than its index says")
        return unpack_stream(blob, n)

    def check_file(self) -> bool:
        """True when the pack file has the size and the SHA-256 its index records (after a copy)."""
        if self.file.stat().st_size != self.index["pack_bytes"]:
            return False
        sha = hashlib.sha256()
        with open(self.file, "rb") as f:
            while chunk := f.read(8 << 20):
                sha.update(chunk)
        return sha.hexdigest() == self.index["pack_sha256"]
