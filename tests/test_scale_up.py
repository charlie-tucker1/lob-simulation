"""Tests of what experiment 08 (scale-up) added: packed streams, pools written straight from
packs, the universe rule, the trainer's new options, the scoring helper, and the rules the
job script must never break (the test day, the read-only raw folder). Everything runs on CPU
with tiny inputs; nothing here reads a raw day file.

The last part (token schema v2 and positions by message count in the pipeline) was added with
the second brief of experiment 08: pools of either schema, what a pool remembers and when it
is rebuilt, the count positions against experiment 09's way of feeding them, scoring by the
model's schema, and what a run records.
"""
import hashlib
import http.server
import importlib.util
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from lobzip import book, data
from lobzip.scale import score, universe, wide

ROOT = Path(__file__).resolve().parent.parent
DAY = data.TRAIN_DATES[0]


def _prefix(symbol, n, have_data=None):
    s = data.load_stream(symbol, DAY)
    return {k: v[:n].copy() for k, v in s.items()}


def _vocab():
    return np.array(json.loads((ROOT / "experiments/08_scale_up/assets/mpid_vocab.json").read_text())["codes"], np.int64)


@pytest.fixture(scope="module")
def job():
    spec = importlib.util.spec_from_file_location("job08", ROOT / "experiments/08_scale_up/job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- packs

def test_packed_stream_reads_back_exactly(have_data):
    for sym, n in (("SIRI", 5000), ("AMZN", 5000), ("INTC", 1)):
        s = _prefix(sym, n)
        back = wide.unpack_stream(wide.pack_stream(s), n)
        assert set(back) == set(data.STREAM_COLUMNS)
        for k in data.STREAM_COLUMNS:
            assert back[k].dtype == s[k].dtype and np.array_equal(back[k], s[k]), k


def test_packed_stream_survives_extreme_values():
    """Differences of int64 columns may overflow; cumsum wraps back to the same numbers."""
    big = np.iinfo(np.int64)
    s = {k: np.zeros(4, dt) for k, dt in wide.DTYPES.items()}
    s["order_id"] = np.array([big.max, 1, big.max - 5, 7], np.int64)
    s["seq"] = np.array([0, big.max, big.max, 3], np.int64)
    s["ts"] = np.array([5, 5, 86_399 * 10**9, 86_399 * 10**9], np.int64)
    s["mpid"] = np.array([0, 0xFFFFFFFF, 1, 0], np.uint32)
    s["price"] = np.array([1, 1_999_999_900, 4_294_967_295, 100], np.int64)
    back = wide.unpack_stream(wide.pack_stream(s), 4)
    assert all(np.array_equal(back[k], s[k]) for k in s)


def test_pack_file_index_and_checksum(tmp_path, have_data):
    w = wide.PackWriter(DAY, tmp_path)
    streams = {"SIRI": _prefix("SIRI", 3000), "BRK.B": _prefix("INTC", 2000)}      # an odd name is only a key
    for sym, s in streams.items():
        w.add(sym, s)
    index = w.close(note="test")
    pack = wide.Pack(DAY, tmp_path)
    assert pack.n("SIRI") == 3000 and "BRK.B" in pack and "INTC" not in pack and index["n_messages"] == 5000
    assert all(np.array_equal(pack.read(sym)[k], s[k]) for sym, s in streams.items() for k in data.STREAM_COLUMNS)
    assert pack.check_file()
    assert hashlib.sha256(pack.file.read_bytes()).hexdigest() == index["pack_sha256"]
    with open(pack.file, "r+b") as f:                       # one flipped byte is noticed
        f.seek(100)
        byte = f.read(1)
        f.seek(100)
        f.write(bytes([byte[0] ^ 1]))
    assert not pack.check_file()


def test_mpid_table_pads_short_names_as_the_wire_does():
    t = wide.mpid_table(["", "NITE", "UBS", "AB  "])
    assert t.dtype == np.uint32 and t[0] == 0 and t[1] == data.mpid_code("NITE")
    assert t[2] == data.mpid_code("UBS ") and t[3] == data.mpid_code("AB  ")


def test_stream_from_rows_matches_the_stream_columns_and_checks(have_data):
    """Feed the function the parser's column layout rebuilt from a cached stream."""
    s = _prefix("INTC", 4000)
    names = [""] + sorted({data.mpid_str(int(c)) for c in np.unique(s["mpid"]) if c})
    index_of = {data.mpid_code(n): i for i, n in enumerate(names)}
    rows = {"ts_event": s["ts"] + data.midnight_utc_ns(DAY), "seq": s["seq"].astype(np.uint64),
            "type": np.frombuffer(data.TYPE_CHARS.encode(), np.uint8)[s["type"]],
            "action": np.frombuffer(data.ACTION_OF_TYPE.encode(), np.uint8)[s["type"]],
            "side": np.frombuffer(data.SIDE_CHARS.encode(), np.uint8)[s["side"]],
            "price": s["price"], "size": s["size"].astype(np.uint32), "remaining": s["remaining"].astype(np.uint32),
            "printable": s["printable"], "order_id": s["order_id"].astype(np.uint64),
            "old_order_id": s["old_order_id"].astype(np.uint64),
            "mpid": np.array([index_of[int(c)] for c in s["mpid"]], np.uint16)}
    out = wide.stream_from_rows(rows, wide.mpid_table(names), DAY, "t")
    for k in data.STREAM_COLUMNS:
        assert out[k].dtype == s[k].dtype and np.array_equal(out[k], s[k]), k
    rows["seq"] = rows["seq"][::-1].copy()                   # not in feed order: refused
    with pytest.raises(ValueError):
        wide.stream_from_rows(rows, wide.mpid_table(names), DAY, "t")


# ---------------------------------------------------------------- pools from packs

def test_pool_from_packs_matches_tokdata(tmp_path, monkeypatch, have_data):
    from lobzip.nn import prep, tokens as T
    from lobzip.scale import pool, widepool
    vocab = _vocab()
    streams = {"SIRI": _prefix("SIRI", 1500), "INTC": _prefix("INTC", 2500)}
    broken = _prefix("AMZN", 800)
    broken["order_id"][400:] += 10**12                       # references to orders that were never added
    w = wide.PackWriter(DAY, tmp_path / "packs")
    for sym, s in (("SIRI", streams["SIRI"]), ("AMZN", broken), ("INTC", streams["INTC"])):
        w.add(sym, s)
    w.close()
    monkeypatch.setattr(pool, "POOLS", tmp_path / "pools")
    pairs = [("SIRI", DAY), ("AMZN", DAY), ("INTC", DAY)]
    meta = widepool.build_pool("t", pairs, tmp_path / "packs", vocab, workers=2, extras=True, symbols=["INTC", "SIRI", "AMZN"])
    assert list(meta["failed"]) == [f"AMZN {DAY}"] and meta["n_messages"] == 4000
    assert meta["layout"]["bytes_per_message"] == 2 * T.N_SLOTS + T.N_FEAT + T.N_CTX
    pd = pool.PoolData("t")
    good = [("SIRI", DAY), ("INTC", DAY)]
    parts = [T.tokenize(streams[s], vocab) for s, _ in good]
    td = prep.TokData(good, symbols=["INTC", "SIRI", "AMZN"], parts=parts)
    assert pd.pairs == good and np.array_equal(pd.rows, td.rows) and np.array_equal(pd.sym, td.sym)
    assert pd.start[0] == 0 and pd.start[1] == 1501 + 801     # the day that failed leaves a gap
    for day in range(2):
        lo, n = int(pd.start[day]), int(pd.rows[day])
        for a, b in ((pd.tok, td.tok), (pd.feat, td.feat), (pd.ctx, td.ctx)):
            assert np.array_equal(a.numpy()[lo:lo + n], b.numpy()[int(td.start[day]):int(td.start[day]) + n])
        ex = pd.extras(day)
        assert np.array_equal(ex["ts"], streams[good[day][0]]["ts"]) and np.array_equal(ex["chg"], parts[day]["chg"])
        assert np.array_equal(ex["rawbits"], parts[day]["rawbits"]) and np.array_equal(ex["typ"], parts[day]["tok"][:, 0])
    idx, _ = pd.sample(64, 128, np.random.default_rng(0))     # no window touches the gap
    assert ((idx < 1501) | (idx >= 1501 + 801)).all()
    again = widepool.build_pool("t", pairs, tmp_path / "packs", vocab, workers=2, extras=True, symbols=["INTC", "SIRI", "AMZN"])
    assert again == meta                                      # the same request: nothing is rebuilt


# ---------------------------------------------------------------- universe

def _counts(rows, test_symbols=()):
    return {"book_messages": sum(rows.values()), "per_symbol": sorted(rows.items(), key=lambda r: -r[1]),
            "info": {s: {"authenticity": "T" if s in test_symbols else "P"} for s in rows}}


def test_universe_rule():
    base = {s: 1000 + i for i, s in enumerate(data.PANEL)}
    days = data.TRAIN_DATES
    counts = {
        days[0]: _counts({**base, "BIG": 9000, "MID": 5000, "ZVZZT": 99999, "GONE": 7000, "TIE_B": 10, "TIE_A": 10}, {"ZVZZT"}),
        days[1]: _counts({**base, "BIG": 9000, "MID": 5000, "ZVZZT": 99999, "TIE_B": 10, "TIE_A": 10}, {"ZVZZT"}),
        days[2]: _counts({**base, "BIG": 9000, "MID": 100, "ZVZZT": 99999, "GONE": 7000, "TIE_B": 10, "TIE_A": 10}, {"ZVZZT"}),
    }
    u = universe.fix_universe(27, counts=counts)
    assert u["symbols"][:24] == list(data.PANEL)             # the panel first, in its own order
    assert u["symbols"][24:] == ["BIG", "MID", "TIE_A"]       # by summed count, ties by name
    assert "GONE" not in u["symbols"]                         # missing on one train day
    assert u["excluded"] == {"ZVZZT": "test_symbol"} and u["excluded_that_would_have_ranked"] == ["ZVZZT"]
    assert u["messages"][days[0]] == sum(base.values()) + 9000 + 5000 + 10
    assert universe.fix_universe(24, counts=counts)["symbols"] == list(data.PANEL)
    with pytest.raises(ValueError):
        universe.fix_universe(23, counts=counts)
    for bad in (data.VAL_DATE, data.TEST_DATE):               # the universe never sees these days
        with pytest.raises(ValueError):
            universe.fix_universe(30, train_dates=(days[0], bad), counts=counts)


# ---------------------------------------------------------------- trainer options

def _tiny_td(have_data=None):
    from lobzip.nn import prep, tokens as T
    return prep.TokData([("SIRI", DAY), ("INTC", DAY)],
                        parts=[T.tokenize(_prefix("SIRI", 1500)), T.tokenize(_prefix("INTC", 2500))])


def test_trainer_prefetch_and_two_slots_give_the_same_run(tmp_path, have_data):
    import torch
    from lobzip.nn.model import Config, LobModel
    from lobzip.scale.trainer import slot_paths, train_resumable
    torch.set_num_threads(1)
    td = _tiny_td()
    cfg = Config(n_ctx=32, d_model=16, n_layer=1, n_head=2, d_head=16, d_feat=2)

    def fresh():
        torch.manual_seed(0)
        return LobModel(cfg)

    kw = dict(warmup=2, seed=5, amp=False, log=lambda m: None)
    check = lambda m: float(sum(p.detach().abs().sum() for p in m.parameters()))
    whole = fresh()
    done, ref = train_resumable(whole, td, 8, 4, 1e-3, tmp_path / "a.pt", check=check, check_every=2, keep_best=False, **kw)
    assert done
    # the same run in pieces, with a thread gathering batches ahead and two state files
    saves = []
    pieces, calls = fresh(), 0
    while True:
        done, info = train_resumable(pieces, td, 8, 4, 1e-3, tmp_path / "b.pt", time_limit=0.0, prefetch=3, slots=2,
                                     check=check, check_every=2, keep_best=False, extra_checks={"twice": lambda m: 2 * check(m)},
                                     on_save=lambda st: saves.append(st["step"]), **kw)
        calls += 1
        if done:
            break
        if calls == 3:                                       # the newest state file is cut short, as by a kill
            newest = max(slot_paths(tmp_path / "b.pt", 2), key=lambda q: Path(q).stat().st_mtime)
            Path(newest).write_bytes(Path(newest).read_bytes()[:200])
        pieces = fresh()
    assert calls == 9                                         # 8 steps, one of them done twice after the cut
    for (k, x), (_, y) in zip(whole.state_dict().items(), pieces.state_dict().items()):
        assert torch.allclose(x, y, atol=1e-6), k
    assert [c["step"] for c in info["curve"]] == [2, 4, 6, 8]
    assert all(abs(c["twice"] - 2 * c["val_bpm"]) < 1e-3 for c in info["curve"])
    assert [round(c["val_bpm"], 3) for c in info["curve"]] == [round(c["val_bpm"], 3) for c in ref["curve"]]
    assert saves and not Path(tmp_path / "b.pt").exists()     # only the two slot files were written


def test_gatherer_is_fancy_indexing(tmp_path):
    from lobzip.scale.fastgather import Gatherer, gather_rows
    rng = np.random.default_rng(0)
    for threads in (1, 3):
        g = Gatherer(threads)
        for dtype, width in ((np.int16, 19), (np.uint8, 164), (np.uint8, 6)):
            src = rng.integers(-5 if dtype == np.int16 else 0, 100, (5000, width)).astype(dtype)
            np.save(tmp_path / "a.npy", src)
            mapped = np.load(tmp_path / "a.npy", mmap_mode="c")       # as PoolData maps its files
            windows = rng.integers(0, 5000 - 129, (37, 1)) + np.arange(129)[None, :]   # runs of rows, as in training
            anywhere = rng.integers(0, 5000, (37, 129))
            for idx in (windows, anywhere, windows[:1], anywhere[:0]):
                out = g(mapped, idx)
                assert out.dtype == dtype and out.shape == idx.shape + (width,) and np.array_equal(out, src[idx])
        g.close()
    assert np.array_equal(gather_rows(src, anywhere, threads=2), src[anywhere])


def test_load_state_prefers_the_newest_readable_file(tmp_path):
    import torch
    from lobzip.scale.trainer import load_state, slot_paths
    a, b = slot_paths(tmp_path / "s.pt", 2)
    assert load_state(tmp_path / "s.pt", 2) is None
    torch.save({"st": {"step": 5}}, a)
    torch.save({"st": {"step": 9}}, b)
    assert load_state(tmp_path / "s.pt", 2)["st"]["step"] == 9
    Path(b).write_bytes(b"not a state")
    assert load_state(tmp_path / "s.pt", 2, log=lambda m: None)["st"]["step"] == 5
    Path(tmp_path / "one.pt").write_bytes(b"not a state")   # with ONE file a broken state is an error, as before
    with pytest.raises(Exception):
        load_state(tmp_path / "one.pt", 1)


# ---------------------------------------------------------------- scoring helper

def test_fixed_spans_lie_on_the_scoring_grid():
    for n in (1, 63, 2048, 8191, 8192, 100_000, 2_108_264):
        spans = score.fixed_spans(n)
        assert all(0 <= lo < hi <= n for lo, hi in spans)
        assert all(lo % 64 == 0 and (hi % 64 == 0 or hi == n) for lo, hi in spans)
        assert spans == score.fixed_spans(n)
    assert len(score.fixed_spans(100_000)) == 3 and sum(hi - lo for lo, hi in score.fixed_spans(100_000)) == 3 * 2048


def test_frozen_bits_is_day_nll_plus_raw_bits(monkeypatch, have_data):
    import torch
    from lobzip.nn import prep, tokens as T
    from lobzip.nn.evaluate import day_nll, group_bits
    from lobzip.nn.model import Config, LobModel
    torch.set_num_threads(1)
    torch.manual_seed(0)
    z = T.tokenize(_prefix("INTC", 1000))
    td = prep.TokData([("INTC", DAY)], parts=[z])
    model = LobModel(Config(n_ctx=32, d_model=16, n_layer=1, n_head=2, d_head=16, d_feat=2)).eval()
    whole = score.frozen_bits(model, td, 0, z["rawbits"], every=1)
    ref = group_bits(day_nll(model, td, 0, amp=False, windows_per_batch=score.WPB), z["rawbits"])
    assert whole.shape == (1000, 8) and np.allclose(whole, ref, atol=1e-5)
    monkeypatch.setattr(score, "BLOCK", 128)
    part = score.frozen_bits(model, td, 0, z["rawbits"], every=2)     # blocks 0, 2, 4, ... of 128 messages
    scored = ~np.isnan(part[:, 0])
    assert np.array_equal(scored, (np.arange(1000) // 128) % 2 == 0)
    assert np.allclose(part[scored], ref[scored], atol=1e-4)          # a block is scored as inside the whole day
    s = score.summary(part, np.full(1000, 40_000 * 10**9))
    assert s["n"] == int(scored.sum()) and s["n_day"] == 1000 and s["rth_n"] == s["n"]
    assert abs(s["total"] - part[scored].sum() / scored.sum()) < 1e-3
    tot = score.panel_total({"A": {"n": 1, "total": 10.0, "groups": dict.fromkeys(T.GROUPS, 1.0)},
                             "B": {"n": 3, "total": 20.0, "groups": dict.fromkeys(T.GROUPS, 2.0)}})
    assert tot["total"] == 17.5 and tot["n"] == 4 and tot["groups"]["time"] == 1.75


# ---------------------------------------------------------------- the job script's rules

@pytest.mark.parametrize("argv", [
    ["score", "--bucket", "B", "--universe", "24", "--run", "x", "--date", data.TEST_DATE],
    ["prep", "--bucket", "B", "--universe", "24", "--val-days", data.TEST_DATE],
    ["prep", "--bucket", "B", "--universe", "24", "--train-days", data.TEST_DATE],
    ["prep", "--bucket", "B", "--universe", "24", "--train-days", data.TRAIN_DATES[0], data.VAL_DATE],
    ["fetch", "--bucket", "B", "--work", "W", "--days", data.TEST_DATE],
])
def test_job_refuses_the_test_day(job, argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOBZIP_RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("LOBZIP_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(SystemExit) as exc:
        job.main(argv)
    assert "TEST day" in str(exc.value) or "cannot be train days" in str(exc.value)
    assert not (tmp_path / "B").exists() and not (tmp_path / "raw").exists()     # refused before anything was touched


def test_job_never_writes_raw_files_without_a_work_folder(job, monkeypatch):
    monkeypatch.delenv("LOBZIP_RAW_DIR", raising=False)
    with pytest.raises(SystemExit) as exc:
        job.writable_raw_dir()
    assert "--work" in str(exc.value)


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """A file server that honours Range requests (the standard one does not)."""
    files = {}

    def _send(self, body_wanted):
        name = self.path.lstrip("/")
        if name not in self.files:
            self.send_error(404)
            return
        blob = self.files[name]
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(blob) - 1}/{len(blob)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(blob) - start))
        self.end_headers()
        if body_wanted:
            self.wfile.write(blob[start:])

    def do_GET(self):
        self._send(True)

    def do_HEAD(self):
        self._send(False)

    def log_message(self, *a):
        pass


def test_fetch_resumes_checks_and_records(job, tmp_path, monkeypatch):
    blob = np.random.default_rng(0).integers(0, 256, 300_000, dtype=np.uint8).tobytes()
    name = "01022019.NASDAQ_ITCH50.gz"                       # a day the laptop does not have
    known = "07302019.NASDAQ_ITCH50.gz"                      # a day it has: the content here is NOT that file
    _RangeHandler.files = {name: blob, name + ".md5sum": (hashlib.md5(blob).hexdigest() + "  " + name).encode(),
                           known: blob}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        monkeypatch.setenv("LOBZIP_RAW_DIR", str(tmp_path / "work" / "raw"))
        monkeypatch.setenv("LOBZIP_DATA_DIR", str(tmp_path / "work" / "data"))     # --work would set it for good
        (tmp_path / "work" / "raw").mkdir(parents=True)
        (tmp_path / "work" / "raw" / (name + ".part")).write_bytes(blob[:100_000])      # an interrupted download
        argv = ["fetch", "--bucket", str(tmp_path / "bucket"), "--work", str(tmp_path / "work"), "--base-url", url]
        assert job.main(argv + ["--days", "2019-01-02"]) == 0
        index = json.loads((tmp_path / "bucket" / "raw" / "raw_index.json").read_text())
        e = index["2019-01-02"]
        assert (tmp_path / "bucket" / "raw" / name).read_bytes() == blob
        assert e["bytes"] == len(blob) and e["sha256"] == hashlib.sha256(blob).hexdigest()
        assert any("published by the server" in c for c in e["checks"])
        assert job.main(argv + ["--days", "2019-01-02"]) == 0                           # again: skipped
        with pytest.raises(SystemExit) as exc:                                         # wrong content for a known day
            job.main(argv + ["--days", "2019-07-30"])
        assert "laptop's copy" in str(exc.value) and not (tmp_path / "bucket" / "raw" / known).exists()
        _RangeHandler.files[name + ".md5sum"] = b"0" * 32                               # a wrong published checksum
        (tmp_path / "bucket" / "raw" / "raw_index.json").unlink()
        with pytest.raises(SystemExit) as exc:
            job.main(argv + ["--days", "2019-01-02"])
        assert "NOT the published" in str(exc.value)
    finally:
        server.shutdown()


# ---------------------------------------------------------------- schema v2 and count positions in the pipeline

def _v2_packs(tmp_path, monkeypatch):
    """A pack of two short streams and an empty pool folder. Returns (streams, pairs, vocab)."""
    from lobzip.scale import pool
    streams = {"SIRI": _prefix("SIRI", 1500), "INTC": _prefix("INTC", 2500)}
    w = wide.PackWriter(DAY, tmp_path / "packs")
    for sym, s in streams.items():
        w.add(sym, s)
    w.close()
    monkeypatch.setattr(pool, "POOLS", tmp_path / "pools")
    return streams, [("SIRI", DAY), ("INTC", DAY)], _vocab()


def test_v2_pool_from_packs_is_tokenize2(tmp_path, monkeypatch, have_data):
    from lobzip.nn import tokens as T, tokens2 as T2
    from lobzip.scale import pool, widepool
    streams, pairs, vocab = _v2_packs(tmp_path, monkeypatch)
    meta = widepool.build_pool("t", pairs, tmp_path / "packs", vocab, workers=2, extras=True, schema="v2", variant="pcl")
    assert not meta["failed"] and meta["n_messages"] == 4000
    assert meta["layout"]["schema"] == "v2" and meta["layout"]["variant"] == "pcl"
    assert meta["layout"]["bytes_per_message"] == 2 * T2.N_SLOTS + T.N_FEAT + T.N_CTX == 216
    assert widepool.bytes_per_message() == 208 and widepool.bytes_per_message(schema="v2") == 216
    pd = pool.PoolData("t")
    assert (pd.schema, pd.variant) == ("v2", "pcl") and pd.tok.shape[1] == 23 and pd.extra == {}
    for day, (sym, _) in enumerate(pairs):
        ref = T2.tokenize2(streams[sym], mpid_vocab=vocab)             # experiment 09's tokenizer, all switches on
        lo, n = int(pd.start[day]), int(pd.rows[day])
        assert (pd.tok.numpy()[lo] == -1).all() and not pd.feat.numpy()[lo].any()      # the start-of-day row
        for a, k in ((pd.tok, "tok"), (pd.feat, "feat"), (pd.ctx, "ctx")):
            assert np.array_equal(a.numpy()[lo + 1:lo + n], ref[k]), k
        ex = pd.extras(day)
        assert np.array_equal(ex["rawbits"], ref["rawbits"]) and np.array_equal(ex["chg"], ref["chg"])
        assert np.array_equal(ex["ts"], streams[sym]["ts"]) and np.array_equal(ex["typ"], ref["tok"][:, 0])
    # another variant is another tokenization: its rows differ from pcl's somewhere
    widepool.build_pool("p", pairs, tmp_path / "packs", vocab, workers=1, schema="v2", variant="p")
    assert not np.array_equal(pool.PoolData("p").tok.numpy(), pd.tok.numpy())
    with pytest.raises(ValueError):
        widepool.build_pool("x", pairs, tmp_path / "packs", vocab, workers=1, schema="v2", variant="")
    with pytest.raises(ValueError):
        widepool.build_pool("x", pairs, tmp_path / "packs", vocab, workers=1, schema="v1", variant="pcl")
    with pytest.raises(ValueError):
        widepool.build_pool("x", pairs, tmp_path / "packs", vocab, workers=1, schema="v3")
    assert not (tmp_path / "pools" / "x").exists()            # refused before anything was written


def test_a_pool_remembers_its_schema_and_is_rebuilt_for_another(tmp_path, monkeypatch, have_data):
    from lobzip.scale import pool, widepool
    _, pairs, vocab = _v2_packs(tmp_path, monkeypatch)
    build = lambda **kw: widepool.build_pool("t", pairs, tmp_path / "packs", vocab, workers=1, **kw)
    meta_file = tmp_path / "pools" / "t" / "meta.json"
    v1 = build()
    assert v1["layout"]["schema"] == "v1" and v1["layout"]["variant"] == "" and pool.PoolData("t").tok.shape[1] == 19
    tok_v1 = pool.PoolData("t").tok.numpy().copy()
    # a pool written before the layout named a schema is v1: it is kept, its meta.json untouched
    old = json.loads(meta_file.read_text())
    del old["layout"]["schema"], old["layout"]["variant"]
    old["marker"] = "written by the old code"
    meta_file.write_text(json.dumps(old))
    assert build()["marker"] == "written by the old code" and pool.schema_of(old) == ("v1", "")
    assert pool.PoolData("t").schema == "v1"
    # the same name asked for in v2: rebuilt, and back again
    v2 = build(schema="v2", variant="pcl")
    assert "marker" not in v2 and pool.PoolData("t").tok.shape[1] == 23 and pool.PoolData("t").variant == "pcl"
    assert build(schema="v2", variant="pcl") == v2            # the same request: nothing is rebuilt
    assert build(schema="v2", variant="pc")["layout"]["variant"] == "pc"
    back = build()
    assert back["layout"]["schema"] == "v1" and np.array_equal(pool.PoolData("t").tok.numpy(), tok_v1)
    # a meta.json that names one schema over a token file of the other is refused when opened
    meta_file.write_text(json.dumps({**back, "layout": {**back["layout"], "schema": "v2", "variant": "pcl"}}))
    with pytest.raises(ValueError):
        pool.PoolData("t")


def test_pool_from_caches_takes_a_variant(tmp_path, monkeypatch, have_data):
    """lobzip.scale.pool.build_pool (the pool made of token caches) in both schemas."""
    from lobzip.nn import prep, tokens as T, tokens2 as T2
    from lobzip.scale import pool
    z1 = T.tokenize(_prefix("INTC", 900))
    z2 = T2.from_v1(z1)
    monkeypatch.setattr(prep, "load_tokens", lambda s, d, mmap=True, variant=None: z1 if variant is None else z2)
    monkeypatch.setattr(pool, "POOLS", tmp_path)
    pairs = [("INTC", DAY)]
    pool.build_pool(pairs, "a", log=lambda m: None)
    assert json.loads((tmp_path / "a" / "meta.json").read_text()) == {"pairs": [["INTC", DAY]], "rows": [901], "total_rows": 901}
    assert pool.PoolData("a").schema == "v1" and np.array_equal(pool.PoolData("a").tok.numpy()[1:], z1["tok"])
    pool.build_pool(pairs, "a", log=lambda m: None, variant="pcl")       # the same name in v2: written again
    pd = pool.PoolData("a")
    assert (pd.schema, pd.variant) == ("v2", "pcl") and np.array_equal(pd.tok.numpy()[1:], z2["tok"])
    assert np.array_equal(pd.feat.numpy()[1:], z1["feat"]) and np.array_equal(pd.ctx.numpy()[1:], z1["ctx"])


def test_count_positions_are_the_row_within_the_day(tmp_path, monkeypatch, have_data):
    import torch
    from lobzip.scale import pool, widepool
    rc = pool.RowCount([0, 10, 25])                           # three days of 10, 15 and some rows
    idx = np.array([[0, 1, 9], [10, 11, 24], [25, 26, 40]])
    want = np.array([[0, 1, 9], [0, 1, 14], [0, 1, 15]], np.float64)
    assert rc.numpy()[idx].dtype == np.float64 and np.array_equal(rc.numpy()[idx], want)
    got = rc[torch.from_numpy(idx)]
    assert got.dtype == torch.float64 and np.array_equal(got.numpy(), want)
    # in a pool: 0 on the start-of-day row, k on the day's k-th message (experiment 09's pos_count), also behind a gap
    streams, pairs, vocab = _v2_packs(tmp_path, monkeypatch)
    broken = _prefix("AMZN", 800)
    broken["order_id"][400:] += 10**12
    w = wide.PackWriter(data.TRAIN_DATES[1], tmp_path / "packs")
    w.add("AMZN", broken)
    w.close()
    three = [pairs[0], ("AMZN", data.TRAIN_DATES[1]), pairs[1]]
    meta = widepool.build_pool("t", three, tmp_path / "packs", vocab, workers=1, schema="v2", variant="pcl")
    assert list(meta["failed"]) == [f"AMZN {data.TRAIN_DATES[1]}"]
    pd = pool.PoolData("t", pos="count")
    assert pool.PoolData("t").extra == {} and set(pd.extra) == {"pos"}
    for day in range(2):
        rows = int(pd.start[day]) + np.arange(int(pd.rows[day]))
        assert np.array_equal(pd.extra["pos"].numpy()[rows], np.arange(len(rows), dtype=np.float64))
    idx, _ = pd.sample(16, 32, np.random.default_rng(0))
    assert (np.diff(pd.extra["pos"].numpy()[idx], axis=1) == 1).all()   # a window never crosses a day
    with pytest.raises(ValueError):
        pool.PoolData("t", pos="time")                        # the clocks of experiment 09 are not in a pool


def _tiny_v2(pos="index"):
    import torch
    from lobzip.nn.model import Config, LobModel
    torch.manual_seed(0)
    return LobModel(Config(n_ctx=32, d_model=16, n_layer=1, n_head=2, d_head=16, d_feat=2, schema="v2", variant="pcl", pos=pos))


def test_v2_and_count_positions_through_trainer_and_scoring(tmp_path, monkeypatch, have_data):
    import torch
    from lobzip.nn import prep, tokens2 as T2
    from lobzip.nn.evaluate import day_nll, group_bits
    from lobzip.scale import pool, widepool
    from lobzip.scale.trainer import train_resumable
    torch.set_num_threads(1)
    streams, pairs, vocab = _v2_packs(tmp_path, monkeypatch)
    widepool.build_pool("t", pairs, tmp_path / "packs", vocab, workers=1, extras=True, schema="v2", variant="pcl")
    widepool.build_pool("one", pairs, tmp_path / "packs", vocab, workers=1)                  # the same days in v1
    pd, pd_count = pool.PoolData("t"), pool.PoolData("t", pos="count")
    # the reference: experiment 09's data set, with the message count as an array (gpu_score.py, pool9.py)
    parts = [dict(T2.tokenize2(streams[s], mpid_vocab=vocab)) for s, _ in pairs]
    for z in parts:
        z["pos"] = np.arange(1, len(z["tok"]) + 1, dtype=np.float64)
    td = prep.TokData(pairs, symbols=["SIRI", "INTC"], parts=parts, extra=("pos",))
    for pos, mine in (("index", pd), ("count", pd_count)):
        model = _tiny_v2(pos).eval()
        for day in range(2):
            ref = day_nll(model, td, day, amp=False)
            got = day_nll(model, mine, day, amp=False)
            assert got.shape == (len(parts[day]["tok"]), 23) and np.allclose(got, ref, atol=1e-5), (pos, day)
            bits = score.frozen_bits(model, mine, day, mine.extras(day)["rawbits"])
            assert np.allclose(bits, group_bits(ref, parts[day]["rawbits"]), atol=1e-4)
    # the count really reaches the model: without it the rotary model cannot run, with other counts it differs
    model = _tiny_v2("count").eval()
    with pytest.raises(Exception):
        day_nll(model, pd, 0, amp=False)
    # scoring: the groups of the model's schema, and the raw part of each group by itself
    ex = pd_count.extras(1)
    bits = score.frozen_bits(model, pd_count, 1, ex["rawbits"])
    nll = day_nll(model, pd_count, 1, amp=False, windows_per_batch=score.WPB)
    price = [i for i, g in enumerate(T2.SLOT_GROUP) if g == T2.G_PRICE]
    assert T2.S_PMOVE in price and T2.S_PCACHE in price and T2.S_PCENTS in price
    assert np.allclose(bits[:, T2.G_PRICE], nll[:, price].sum(1) + ex["rawbits"][:, T2.G_PRICE], atol=1e-4)
    rec = score.summary(bits, np.asarray(ex["ts"]), ex["rawbits"])
    assert abs(rec["raw_total"] - ex["rawbits"].sum() / len(bits)) < 1e-4
    assert abs(sum(rec["raw_groups"].values()) - rec["raw_total"]) < 1e-3
    assert all(rec["raw_groups"][g] <= rec["groups"][g] + 1e-6 for g in rec["groups"])
    assert "raw_groups" not in score.summary(bits, np.asarray(ex["ts"]))          # as before without the raw bits
    both = score.panel_total({"A": rec, "B": rec})
    assert both["raw_groups"] == rec["raw_groups"] and both["total"] == rec["total"]
    with pytest.raises(ValueError):                           # a v1 pool under a v2 model
        score.frozen_bits(model, pool.PoolData("one"), 0, ex["rawbits"])
    # training: the same run with the batches gathered in the loop and by the prefetch thread
    kw = dict(warmup=2, seed=5, amp=False, log=lambda m: None, keep_best=False)

    def run(prefetch, name):
        m = _tiny_v2("count")
        done, _ = train_resumable(m, pool.PoolData("t", pos="count"), 6, 4, 1e-3, tmp_path / name, prefetch=prefetch, **kw)
        assert done
        return m

    a, b = run(0, "a.pt"), run(2, "b.pt")
    for (k, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y), k
    assert not torch.equal(a.state_dict()["out.weight"], _tiny_v2("count").state_dict()["out.weight"])    # it trained
    with pytest.raises(ValueError):                           # the pool was opened without the count
        train_resumable(_tiny_v2("count"), pd, 2, 4, 1e-3, tmp_path / "c.pt", **kw)
    with pytest.raises(ValueError):                           # v2 model, v1 pool
        train_resumable(_tiny_v2(), pool.PoolData("one"), 2, 4, 1e-3, tmp_path / "d.pt", **kw)


def test_job_names_pools_by_schema_and_reads_old_configs(job):
    import argparse
    ns = lambda **kw: argparse.Namespace(universe=24, **kw)
    days = list(data.TRAIN_DATES)
    v1 = job.pool_name("train", ns(schema="v1", variant=""), days, data.PANEL)
    assert v1 == "train_u24_3d_7d520007"                      # the name the pool had before there were schemas
    assert job.pool_name("train", ns(schema="v2", variant="pcl"), days, data.PANEL) == v1 + "_v2pcl"
    assert job.tokens_of(ns(schema="v2", variant="pcl", pos="count")) == {"schema": "v2", "variant": "pcl", "pos": "count"}
    assert job.tokens_of({"size": "S"}) == job.TOKENS_DEFAULT == {"schema": "v1", "variant": "", "pos": "index"}
    # a run started by the code before schemas existed can be continued as v1, and only as v1
    new = {"name": "r", "size": "S", "lr": 1e-3, **job.TOKENS_DEFAULT}
    old = {"name": "r", "size": "S", "lr": 1e-3}
    assert job.other_settings(None, new) is None and job.other_settings(old, new) is None
    assert job.other_settings(old, {**new, "schema": "v2", "variant": "pcl"}) == {"schema": ("v1", "v2"), "variant": ("", "pcl")}
    assert job.other_settings({**new, "pos": "count"}, new) == {"pos": ("count", "index")}
    assert job.other_settings({**old, "lr": 2e-3}, new) == {"lr": (2e-3, 1e-3)}


@pytest.mark.parametrize("argv", [
    ["pool", "--bucket", "B", "--universe", "24", "--schema", "v1", "--variant", "pcl"],
    ["pool", "--bucket", "B", "--universe", "24", "--schema", "v2", "--variant", "xyz"],
    ["pool", "--bucket", "B", "--universe", "24", "--variant", "p", "--schema", "v3"],
    ["train", "--bucket", "B", "--universe", "24", "--name", "r", "--size", "S", "--message-steps", "4096", "--lr", "1e-3",
     "--schema", "v2", "--pos", "time"],
    ["score", "--bucket", "B", "--universe", "24", "--run", "r", "--variant", "pcl"],
])
def test_job_refuses_schemas_it_does_not_know(job, argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOBZIP_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(SystemExit) as exc:
        job.main(argv)
    assert exc.value.code == 2 and not (tmp_path / "B").exists()


def test_checkpoint_records_schema_variant_and_positions(job, tmp_path):
    import torch
    from lobzip.nn import tokens as T, tokens2 as T2
    from lobzip.nn.model import Config, LobModel, load_model
    tiny = dict(n_ctx=32, d_model=16, n_layer=1, n_head=2, d_head=16, d_feat=2)
    for kw, vocab in ((dict(schema="v2", variant="pcl", pos="count"), T2.VOCAB), ({}, T.VOCAB)):
        torch.manual_seed(1)
        model = LobModel(Config(**tiny, **kw))
        job.save_checkpoint(model, tmp_path / "m.pt", {"run": "m", "config": {"size": "tiny", **kw}})
        ck = torch.load(tmp_path / "m.pt", map_location="cpu", weights_only=False)
        assert tuple(ck["vocab"]) == tuple(vocab) and np.array_equal(ck["mpid_vocab"], _vocab())
        back = load_model(tmp_path / "m.pt", "cpu")                       # the package's own loader reads it
        want = {**job.TOKENS_DEFAULT, **kw}
        assert {k: getattr(back.cfg, k) for k in want} == want and back.extra["run"] == "m"
        assert all(torch.equal(x, back.state_dict()[k]) for k, x in model.state_dict().items())
        job.pool_can_feed(back.cfg)                                       # index and count positions: a pool can feed them
    with pytest.raises(SystemExit):                                       # an input arm of experiment 09: not in a pool
        job.pool_can_feed(Config(**tiny, schema="v2", variant="pcl", ref_exact=True))
    with pytest.raises(SystemExit):
        job.pool_can_feed(Config(**tiny, schema="v2", variant="pcl", pos="time"))


def test_pool_sample_never_draws_a_segment_shorter_than_a_window():
    """Whole-market pools hold symbol-days with fewer messages than a window (added 2026-12-01)."""
    import types
    import numpy as np
    from lobzip.scale.pool import PoolData
    rows = np.array([500, 40, 128, 129, 3, 2000], np.int64)          # 40, 128 and 3 rows cannot hold 128 messages + 1
    start = np.concatenate([[0], np.cumsum(rows)[:-1]])
    td = types.SimpleNamespace(rows=rows, start=start, sym=np.arange(len(rows)))
    idx, sym = PoolData.sample(td, 4000, 128, np.random.default_rng(0))
    seg = np.searchsorted(start, idx[:, 0], side="right") - 1
    assert set(np.unique(sym)) <= {0, 3, 5} and (seg == sym).all()
    assert (idx[:, 0] >= start[seg]).all() and (idx[:, -1] < start[seg] + rows[seg]).all()   # every window inside its segment
    # with every segment long enough the windows are the ones the old rule drew
    rows2 = np.array([500, 300, 2000], np.int64)
    td2 = types.SimpleNamespace(rows=rows2, start=np.concatenate([[0], np.cumsum(rows2)[:-1]]), sym=np.arange(3))
    a, _ = PoolData.sample(td2, 64, 128, np.random.default_rng(1))
    rng = np.random.default_rng(1)
    day = rng.choice(3, size=64, p=rows2 / rows2.sum())
    r0 = (rng.random(64) * (rows2[day] - 128)).astype(np.int64)
    assert (a == td2.start[day][:, None] + r0[:, None] + np.arange(129)[None, :]).all()
