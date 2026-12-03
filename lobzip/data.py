"""Data layer: the symbol panel, the ITCH conversion, and per symbol-day message streams.

A "stream" is the full-day visible-book message stream of ONE symbol on ONE day, as a dict of
numpy arrays that all have the same length (one entry per message, in feed order):

    ts            int64   nanoseconds since midnight US/Eastern (the ITCH timestamp itself)
    type          uint8   0 A add, 1 F add with MPID, 2 D delete, 3 X partial cancel,
                          4 E execution, 5 C execution at a price, 6 U replace
    side          uint8   0 bid (ITCH 'B'), 1 ask (ITCH 'S'); for D/X/E/C/U the resting order's side
    price         int64   dollars x 10,000. A/F: limit price. U: new limit price. C: execution price.
                          D/X/E: the resting order's limit price.
    size          int32   A/F: shares. U: new shares. X: cancelled shares. E/C: executed shares.
                          D: the shares removed (= what the order had left).
    remaining     int32   shares left in the order after the message (A/F/U: = size, D: 0)
    printable     uint8   1 except for a non-printable C
    order_id      int64   A/F: the new order. U: the NEW order. D/X/E/C: the order referred to.
    old_order_id  int64   U: the order being replaced. 0 otherwise.
    mpid          uint32  F: the market participant id, its four ASCII letters read as a big-endian
                          integer (as on the wire; see mpid_str). 0 otherwise.
    seq           int64   position of the message in the whole day file (all symbols). Not part of
                          the benchmark stream: it describes the rest of the market. Kept for joins.

Which of these a codec has to transmit and which follow from the earlier stream is worked out in
BENCHMARK.md (section "Free and derivable columns") and enforced by lobzip.book.decode_canonical.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo
import datetime as dt

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default) -> Path:
    """`default`, unless the environment variable `name` is set (a machine that is not the
    laptop this project was written on: see experiments/08_scale_up)."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


def _itch2parquet() -> Path:
    """The itch2parquet executable: $LOBZIP_ITCH2PARQUET, else the project's own environment,
    else whatever is on PATH (a fresh environment on another machine)."""
    local = ROOT / ".venv/bin/itch2parquet"
    if os.environ.get("LOBZIP_ITCH2PARQUET"):
        return Path(os.environ["LOBZIP_ITCH2PARQUET"]).expanduser()
    if local.exists():
        return local
    found = shutil.which("itch2parquet")
    return Path(found) if found else local


# Where things live. Each can be moved with an environment variable; the defaults are
# folders under data/ in the repository root (data/ is not part of the repository).
#   LOBZIP_RAW_DIR      the raw gzipped ITCH day files
#   LOBZIP_LOBSTER_DIR  the INTC LOBSTER-format files
#   LOBZIP_DATA_DIR     every cache this package writes (default ROOT/data)
#   LOBZIP_ITCH2PARQUET the itch2parquet executable
RAW_DIR = _env_path("LOBZIP_RAW_DIR", ROOT / "data" / "raw")              # READ-ONLY
LOBSTER_DIR = _env_path("LOBZIP_LOBSTER_DIR", ROOT / "data" / "lobster")  # READ-ONLY
DATA_DIR = _env_path("LOBZIP_DATA_DIR", ROOT / "data")
ITCH_DIR = DATA_DIR / "itch"
STREAM_DIR = DATA_DIR / "streams"
ITCH2PARQUET = _itch2parquet()

# The 24 requested symbols. All 24 are present on all five days (measured), so none was dropped.
PANEL = ("INTC", "CSCO", "MU", "AMD", "BAC", "F", "GE", "T", "PFE", "SIRI", "MSFT", "AAPL", "FB",
         "NVDA", "QCOM", "JPM", "AMZN", "GOOGL", "TSLA", "NFLX", "BKNG", "SPY", "QQQ", "IWM")

DATES = ("2019-07-30", "2019-08-30", "2019-10-30", "2019-12-30", "2020-01-30")
TRAIN_DATES = DATES[:3]
VAL_DATE = DATES[3]
TEST_DATE = DATES[4]

# Compact integer codes.
TYPE_CHARS = "AFDXECU"
T_A, T_F, T_D, T_X, T_E, T_C, T_U = range(7)
TYPE_CODE = {c: i for i, c in enumerate(TYPE_CHARS)}
SIDE_BID, SIDE_ASK = 0, 1
SIDE_CHARS = "BS"
# The table's `action` column is a pure function of `type` (measured on all five days), so it is
# not stored: A,F -> 'A' (add); D,X -> 'C' (cancel); E,C -> 'F' (fill); U -> 'M' (modify).
ACTION_OF_TYPE = "AACCFFM"

PRICE_SCALE = 10_000   # price integer = dollars x 10,000
TICK = 100             # one cent, the minimum price increment of every panel symbol. Outside the
                       # panel a stock below $1 may be quoted in steps of $0.0001: its prices are
                       # still handled exactly (tick number price // TICK plus the remainder
                       # price % TICK, see book.price_offsets), only less compactly.

STREAM_COLUMNS = ("ts", "type", "side", "price", "size", "remaining", "printable",
                  "order_id", "old_order_id", "mpid", "seq")
# The columns that make up the benchmark stream (everything except the market-wide `seq`).
CODED_COLUMNS = STREAM_COLUMNS[:-1]


# Native ITCH 5.0 message lengths in bytes, indexed by stream type code (A F D X E C U).
# Measured from the 2-byte length prefixes of the raw day files (12.6 M messages on each of two
# days; every type has exactly one length). The day files add 2 bytes of framing per message.
ITCH_MSG_BYTES = np.array([36, 40, 19, 23, 31, 36, 35], dtype=np.int64)
ITCH_FRAME_BYTES = 2

# The "packed struct" reference: the ten coded columns as one fixed-width little-endian record
# with no padding, 43 bytes per message.
PACKED_DTYPE = np.dtype([("ts", "<i8"), ("type", "u1"), ("side", "u1"), ("price", "<u4"),
                         ("size", "<u4"), ("remaining", "<u4"), ("printable", "u1"),
                         ("order_id", "<u8"), ("old_order_id", "<u8"), ("mpid", "<u4")])


def native_itch_bytes(stream) -> int:
    """Bytes these messages occupy in native ITCH 5.0 (message bodies, without file framing)."""
    return int(ITCH_MSG_BYTES[stream["type"]].sum())


def packed_bytes(stream) -> bytes:
    """The stream as fixed-width binary records (PACKED_DTYPE, 43 bytes per message)."""
    rec = np.empty(len(stream["ts"]), dtype=PACKED_DTYPE)
    for name in PACKED_DTYPE.names:
        rec[name] = stream[name]
    return rec.tobytes()


def unpack_bytes(blob: bytes) -> dict[str, np.ndarray]:
    """Inverse of packed_bytes (the ten coded columns, with the stream dtypes)."""
    rec = np.frombuffer(blob, dtype=PACKED_DTYPE)
    dtypes = {"ts": np.int64, "type": np.uint8, "side": np.uint8, "price": np.int64,
              "size": np.int32, "remaining": np.int32, "printable": np.uint8,
              "order_id": np.int64, "old_order_id": np.int64, "mpid": np.uint32}
    return {k: rec[k].astype(d) for k, d in dtypes.items()}


def csv_bytes(stream) -> bytes:
    """The stream as CSV text: a header line, then one line per message with the ten coded
    columns in CODED_COLUMNS order. type and side are the ITCH letters, mpid is its four
    letters (empty when there is none), everything else is a decimal integer; fields are
    separated by commas and lines end in a single newline."""
    import pandas as pd

    df = pd.DataFrame({k: stream[k] for k in CODED_COLUMNS})
    df["type"] = np.array(list(TYPE_CHARS))[stream["type"]]
    df["side"] = np.array(list(SIDE_CHARS))[stream["side"]]
    codes, inverse = np.unique(stream["mpid"], return_inverse=True)
    df["mpid"] = np.array([mpid_str(c) for c in codes])[inverse]
    return df.to_csv(index=False, lineterminator="\n").encode()


def raw_path(date: str) -> Path:
    """Path of the raw gzipped ITCH day file for a 'YYYY-MM-DD' date."""
    y, m, d = date.split("-")
    return RAW_DIR / f"{m}{d}{y}.NASDAQ_ITCH50.gz"


def midnight_utc_ns(date: str) -> int:
    """UTC nanoseconds of 00:00 US/Eastern on `date` (daylight saving handled by zoneinfo)."""
    y, m, d = (int(x) for x in date.split("-"))
    midnight = dt.datetime(y, m, d, tzinfo=ZoneInfo("America/New_York"))
    return int(midnight.timestamp()) * 1_000_000_000


def convert_day(date: str, symbols=PANEL, tables=("messages", "trades", "halts")) -> None:
    """Run itch2parquet for one day (about 60 to 95 s; the five days can run in parallel).

    Writes ROOT/data/itch/<date>/{messages,trades,halts,symbols,system_events}.parquet.
    `messages` is the canonical benchmark source (visible-book events A F D X E C U).
    `trades` additionally holds what never touches the visible book: P (execution against a
    hidden order) and Q (opening/closing/halt cross), plus E and printable C with match numbers.
    """
    out = ITCH_DIR / date
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ITCH2PARQUET), "convert", str(raw_path(date)), str(out),
                    "--tables", ",".join(tables), "--symbols", ",".join(symbols),
                    "--price-type", "fixed"], check=True)


def extract_mpids(date: str, symbols=PANEL) -> list[str]:
    """Recover the MPID strings behind the `mpid` index column and save them as mpids.json.

    itch2parquet stores only an index; the names live in the Feed object. This replays the day
    with the same table and symbol selection as convert_day and reads feed.mpids at the end.
    The index order is day-specific, so the names are needed to compare MPIDs across days.
    """
    import itch_book

    feed = itch_book.Feed(str(raw_path(date)), price_type="fixed")
    counts: dict[int, int] = {}
    tables = ("messages", "trades", "halts", "symbols", "system_events")
    for batch in feed.batches(tables=tables, rows=1_000_000, symbols=tuple(symbols)):
        idx, n = np.unique(batch.messages["mpid"], return_counts=True)
        for i, c in zip(idx.tolist(), n.tolist()):
            counts[i] = counts.get(i, 0) + c
    names = [str(s).strip() for s in feed.mpids]
    out = {"names": names, "f_rows_per_index": {str(k): v for k, v in sorted(counts.items()) if k != 0}}
    (ITCH_DIR / date / "mpids.json").write_text(json.dumps(out, indent=1))
    return names


def mpid_names(date: str) -> list[str]:
    """MPID strings of a day in the order of the Parquet table's index column (index 0 = none).

    The index order is specific to the day (first appearance in the whole-market feed), which
    is why streams carry the four letters themselves instead (see mpid_code)."""
    return json.loads((ITCH_DIR / date / "mpids.json").read_text())["names"]


def mpid_code(name: str) -> int:
    """'NITE' -> 0x4E495445: the four ASCII letters as a big-endian integer; '' -> 0."""
    if not name:
        return 0
    if len(name) != 4 or not name.isascii():
        raise ValueError(f"MPID {name!r} is not four ASCII characters")
    return int.from_bytes(name.encode("ascii"), "big")


def mpid_str(code: int) -> str:
    """Inverse of mpid_code."""
    return int(code).to_bytes(4, "big").decode("ascii") if code else ""


def _read_symbol(date: str, symbol: str, table: str, columns=None):
    import pyarrow.parquet as pq

    return pq.read_table(ITCH_DIR / date / f"{table}.parquet", columns=columns,
                         filters=[("symbol", "=", symbol)])


def _letters(column) -> np.ndarray:
    """A Parquet column of one-letter strings -> the letters' ASCII codes (uint8)."""
    codes = np.frombuffer("".join(column.to_pylist()).encode("ascii"), dtype=np.uint8)
    if len(codes) != len(column):
        raise ValueError("expected exactly one letter per row")
    return codes


def build_stream(symbol: str, date: str) -> dict[str, np.ndarray]:
    """Build one symbol-day stream from messages.parquet (no cache). See the module docstring."""
    t = _read_symbol(date, symbol, "messages")
    if t.num_rows == 0:
        raise ValueError(f"{symbol} has no messages on {date}")
    num = lambda name: t.column(name).to_numpy()
    type_code = np.full(256, 255, dtype=np.uint8)
    for ch, code in TYPE_CODE.items():
        type_code[ord(ch)] = code
    side_code = np.full(256, 255, dtype=np.uint8)
    side_code[ord("B")], side_code[ord("S")] = SIDE_BID, SIDE_ASK
    mpid_of_index = np.array([mpid_code(x) for x in mpid_names(date)], dtype=np.uint32)
    ts_utc = num("ts_event").astype("datetime64[ns]").astype(np.int64)
    for name in ("order_id", "old_order_id", "size", "remaining"):
        limit = 2**63 if name.endswith("id") else 2**31
        if int(num(name).max()) >= limit:
            raise ValueError(f"{symbol} {date}: {name} does not fit its stream dtype")
    s = {
        "ts": ts_utc - midnight_utc_ns(date),
        "type": type_code[_letters(t.column("type"))],
        "side": side_code[_letters(t.column("side"))],
        "price": num("price").astype(np.int64),
        "size": num("size").astype(np.int32),
        "remaining": num("remaining").astype(np.int32),
        "printable": num("printable").astype(np.uint8),
        "order_id": num("order_id").astype(np.int64),
        "old_order_id": num("old_order_id").astype(np.int64),
        "mpid": mpid_of_index[num("mpid")],
        "seq": num("seq").astype(np.int64),
    }
    _check_stream(s, _letters(t.column("action")), f"{symbol} {date}")
    return s


def _check_stream(s, action_letters, tag) -> None:
    """Fail loudly if a conversion assumption does not hold for this symbol-day."""
    if (s["type"] == 255).any() or (s["side"] == 255).any():
        # side 'N' would mean a message that referred to an unknown order
        raise ValueError(f"{tag}: unknown type or side code")
    if (np.diff(s["seq"]) <= 0).any() or (np.diff(s["ts"]) < 0).any():
        raise ValueError(f"{tag}: stream is not in feed order")
    if s["ts"].min() < 0 or s["ts"].max() >= 86_400 * 10**9:
        raise ValueError(f"{tag}: timestamp outside the day; wrong UTC offset?")
    expected = np.frombuffer(ACTION_OF_TYPE.encode(), dtype=np.uint8)[s["type"]]
    if (expected != action_letters).any():
        raise ValueError(f"{tag}: action is not a function of type")


def stream_path(symbol: str, date: str) -> Path:
    return STREAM_DIR / date / f"{symbol}.npz"


def load_stream(symbol: str, date: str, rebuild: bool = False) -> dict[str, np.ndarray]:
    """The full-day message stream of one symbol as a dict of numpy arrays (cached as .npz)."""
    path = stream_path(symbol, date)
    if path.exists() and not rebuild:
        with np.load(path) as z:
            return {k: z[k] for k in STREAM_COLUMNS}
    s = build_stream(symbol, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")   # unique per process
    np.savez(tmp, **s)
    tmp.rename(path)
    return s


def load_trades(symbol: str, date: str) -> dict[str, np.ndarray]:
    """Trade prints of one symbol-day from trades.parquet (not part of the benchmark stream).

    kind: 'E' execution of a visible order, 'C' printable execution at a price, 'P' execution
    against a hidden (non-displayed) order, 'Q' cross. ts is ns since midnight US/Eastern.
    """
    t = _read_symbol(date, symbol, "trades")
    col = {name: t.column(name).to_numpy(zero_copy_only=False) for name in t.column_names
           if name != "symbol"}
    out = {
        "ts": col["ts_event"].astype("datetime64[ns]").astype(np.int64) - midnight_utc_ns(date),
        "seq": col["seq"].astype(np.int64),
        "kind": np.array(col["kind"].tolist(), dtype="U1"),
        "price": col["price"].astype(np.int64),
        "size": col["size"].astype(np.int64),
        "side": np.array(col["side"].tolist(), dtype="U1"),
        "order_id": col["order_id"].astype(np.int64),
        "match_number": col["match_number"].astype(np.int64),
        "cross_type": np.array(col["cross_type"].tolist(), dtype="U1"),
        "broken": col["broken"].astype(np.uint8),
    }
    return out


def lobster_paths(date: str, symbol: str = "INTC") -> tuple[Path, Path]:
    """(message csv, orderbook csv) of the LOBSTER-format export, 09:30 to 16:00, 10 levels."""
    stem = f"{symbol}_{date}_34200000_57600000"
    d = LOBSTER_DIR / date
    return d / f"{stem}_message_10.csv", d / f"{stem}_orderbook_10.csv"


def build_all(dates=DATES, symbols=PANEL, processes: int = 12) -> None:
    """Build and cache every symbol-day stream of the panel."""
    from multiprocessing import Pool

    jobs = [(s, d) for d in dates for s in symbols]
    with Pool(processes) as pool:
        pool.starmap(_build_one, jobs, chunksize=1)


def _build_one(symbol, date):
    load_stream(symbol, date, rebuild=True)


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "convert":
        convert_day(sys.argv[2])
    elif cmd == "mpids":
        print(len(extract_mpids(sys.argv[2])), "mpid names")
    elif cmd == "streams":
        build_all()
    else:
        print("usage: python -m lobzip.data convert|mpids <YYYY-MM-DD>   or   streams")
