# Author: Claude Code, 2026-12-01
"""Tests of experiments/15_pace_anchor (tests/conftest.py puts this experiment's package first):

    cd experiments/15_pace_anchor && ../../.venv/bin/python -m pytest -q

CPU only, small. Real data read: the four-symbol pack of TRAIN day 2019-10-30 (data/sim12/cloud, read only)
and the 7.6M window-128 checkpoint data/hf_ckpt/ladder_M_5d_2p.pt (read only). The comparisons with the
untouched package (old_vs_new.py) start two interpreters, one per package.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
SRC = EXP / "src"
PACK_DIR = ROOT / "data" / "sim12" / "cloud"
DAY = "2019-10-30"                                      # a train day

import lobzip                                            # noqa: E402
assert Path(lobzip.__file__).resolve().parent == SRC / "lobzip", "run from experiments/15_pace_anchor (its conftest puts src first)"
from lobzip.nn import pace, tokens as T, tokens2 as T2   # noqa: E402
from lobzip.scale import wide                            # noqa: E402


def _vocab():
    return np.array(json.loads((SRC / "experiments/08_scale_up/assets/mpid_vocab.json").read_text())["codes"], np.int64)


@pytest.fixture(scope="module")
def stream():
    s = wide.Pack(DAY, PACK_DIR).read("AMZN")
    return {k: v[:60000].copy() for k, v in s.items()}


# ---------------------------------------------------------------- the anchor

def _anchor_slow(ts, i):
    """The definition of the README, one message at a time."""
    if i == 0:
        return 0
    t = int(ts[i - 1])
    n = sum(1 for j in range(i) if ts[j] > t - 30 * 60 * 10**9)
    d = max(min(30 * 60 * 10**9, t - int(ts[0])), 60 * 10**9)
    return int(np.clip(np.rint(8 * np.log2(n / (d / 1e9))) + 96, 1, 255))


def test_anchor_of_a_steady_stream():
    ts = (np.arange(3 * 3600) * 10**9 + 4 * 3600 * 10**9).astype(np.int64)        # one message per second from 04:00
    a = pace.anchor_codes(ts)
    assert a[0] == 0                                    # no message yet
    assert a[1] == int(np.rint(8 * np.log2(1 / 60))) + 96 == 49       # one message so far, counted over a minute
    assert a[31] == int(np.rint(8 * np.log2(31 / 60))) + 96          # messages 0..30, 30 s after the first: still a minute
    assert a[120] == 96                                 # 120 messages in the 119 s since the first: one per second
    assert (a[200:] == 96).all()
    assert pace.anchor_rate(96) == 1.0 and pace.anchor_rate(104) == 2.0
    fast = np.concatenate([ts[:3600], ts[3599] + (np.arange(1, 36001) * 10**8)])   # then ten per second for an hour
    b = pace.anchor_codes(fast)
    assert b[3600 + 18000 + 5] == 96 + int(np.rint(8 * np.log2(10)))  # half an hour later the window holds only fast messages
    assert 96 < b[3600 + 6000] < 96 + 27                # in between it lies in between


def test_anchor_of_a_real_stream_at_known_places(stream):
    ts = stream["ts"]
    a = pace.anchor_codes(ts)
    assert a.dtype == np.uint8 and len(a) == len(ts)
    for i in (0, 1, 2, 57, 1000, 20000, 43210, 59999):
        assert a[i] == _anchor_slow(ts, i), i
    # causal: the code of message i does not change when the future is cut off
    assert np.array_equal(pace.anchor_codes(ts[:30000]), a[:30000])
    # and it is a slow feature: in the regular session it moves by at most one code between neighbours
    rth = np.flatnonzero(ts > 34_500 * 10**9)             # after 09:35
    assert np.abs(np.diff(a[rth].astype(int))).max() <= 1


def test_the_dial():
    c = np.array([0, 1, 96, 250], np.uint8)
    assert pace.shifted_anchor(c).tolist() == [0, 1, 96, 250]
    assert pace.shifted_anchor(c, 8).tolist() == [0, 9, 104, 255]
    assert pace.shifted_anchor(c, -8).tolist() == [0, 1, 88, 242]
    assert pace.shifted_anchor(c, value=100).tolist() == [0, 100, 100, 100]


# ---------------------------------------------------------------- the noise

def _dt_tokens(dts):
    tok = np.full((len(dts), T.N_SLOTS), -1, np.int16)
    rawv = np.zeros((len(dts), T.N_RAW), np.int64)
    for i, dt in enumerate(dts):
        T._put_dt(tok, rawv, i, int(dt))
    return tok[:, T.S_DT_OCT], tok[:, T.S_DT_M1], tok[:, T.S_DT_M2]


def _top9(dt):
    """dt with everything below its nine leading bits cleared: what the three time slots hold of it."""
    dt = int(dt)
    n = dt.bit_length()
    return dt if n <= 9 else (dt >> (n - 9)) << (n - 9)


def test_integer_shift_of_every_gap_is_the_tokenization_of_the_scaled_gap():
    rng = np.random.default_rng(0)
    dts = np.concatenate([[0, 1, 2, 3, 5, 31, 32, 255, 256, 257, 511], (2.0 ** rng.uniform(0, 40, 4000)).astype(np.int64)])
    o, m1, m2 = (torch.from_numpy(x.copy()) for x in _dt_tokens(dts))
    for k in (-3, -1, 0, 1, 2, 3):
        o2, a2, b2, dt, dt2 = pace.warp_gaps(o, m1, m2, torch.full((len(dts),), float(k), dtype=torch.float64), 0.0, 0.0)
        want = [(_top9(d) << k) if k >= 0 else max(_top9(d) >> -k, 1) if d > 0 else 0 for d in dts]
        wo, wm1, wm2 = _dt_tokens(want)
        assert np.array_equal(o2.numpy(), wo), k
        assert np.array_equal(a2.numpy(), wm1), k
        assert np.array_equal(b2.numpy(), wm2), k
        assert o2.dtype == o.dtype
        if k == 0:                                      # nothing moved: the very same tokens
            assert np.array_equal(o2.numpy(), o.numpy()) and np.array_equal(a2.numpy(), m1.numpy())
        live = dts > 0
        assert np.allclose(dt.numpy()[live], [_top9(d) for d in dts[live]])
    # the classes stay inside the slot: 1 .. 47 for a nonzero gap, 0 for a zero gap
    big = torch.tensor([47, 46, 1, 0, -1], dtype=torch.int16)
    z = torch.zeros(5, dtype=torch.int16)
    o2 = pace.warp_gaps(big, z.clone(), z.clone(), torch.full((5,), 3.0, dtype=torch.float64), 0.0, 0.0)[0]
    assert o2.tolist() == [47, 47, 4, 0, -1]
    o2 = pace.warp_gaps(big, z.clone(), z.clone(), torch.full((5,), -3.0, dtype=torch.float64), 0.0, 0.0)[0]
    assert o2.tolist() == [44, 43, 1, 0, -1]


def test_warp_leaves_fast_gaps_and_scales_slow_ones():
    rng = np.random.default_rng(1)
    dts = (2.0 ** rng.uniform(7, 36, 5000)).astype(np.int64)
    o, m1, m2 = (torch.from_numpy(x.copy()) for x in _dt_tokens(dts))
    for k in (-3.0, -1.3, 0.7, 2.9):
        o2, a2, b2, dt, dt2 = pace.warp_gaps(o, m1, m2, torch.full((len(dts),), k, dtype=torch.float64), 20.0, 23.0)
        fast, slow = dts < 2**20, dts >= 2**23
        assert np.array_equal(o2.numpy()[fast], o.numpy()[fast]) and np.array_equal(a2.numpy()[fast], m1.numpy()[fast])
        assert np.array_equal(b2.numpy()[fast], m2.numpy()[fast])
        ratio = (dt2 / dt).numpy()
        assert np.allclose(ratio[slow], 2.0 ** k, rtol=0.01)          # to the 8 mantissa bits
        mid = ~fast & ~slow
        assert ((ratio[mid] >= min(1.0, 2.0 ** k) * 0.99) & (ratio[mid] <= max(1.0, 2.0 ** k) * 1.01)).all()
        order = np.argsort(dts, kind="stable")                           # the warp keeps the order of gaps
        assert (np.diff(dt2.numpy()[order]) >= -1e-9 * dt2.numpy()[order][1:]).all()


def _batch(stream, starts, n):
    z = T2.from_v1(T.tokenize(stream, _vocab()), T2.ALL, _vocab())
    rows = np.array(starts)[:, None] + np.arange(n + 1)[None, :]
    return tuple(torch.from_numpy(z[k][rows]) for k in ("tok", "ctx", "feat")), z


def test_noise_touches_inputs_only(stream):
    (tok, ctx, feat), _ = _batch(stream, [100, 20000, 41000, 52000], 512)
    keep = tok.clone(), ctx.clone(), feat.clone()
    gen = torch.Generator().manual_seed(5)
    out = pace.noisy_inputs(tok, ctx, feat, gen, k_max=3.0, lo=20.0, hi=23.0)
    # the arguments (and so the targets tok[:, 1:], ctx[:, 1:]) are untouched
    assert torch.equal(tok, keep[0]) and torch.equal(ctx, keep[1]) and torch.equal(feat, keep[2])
    assert out["tok_in"].shape == tok[:, :-1].shape and out["feat_in"].shape == feat[:, 1:].shape
    assert out["tok_in"].dtype == tok.dtype and out["feat_in"].dtype == feat.dtype and out["ctx_in"].dtype == ctx.dtype
    # only the time slots, the age-in-ns columns and the time-of-day bin differ
    time_slots = [T.S_DT_OCT, T.S_DT_M1, T.S_DT_M2]
    other = [s for s in range(tok.shape[2]) if s not in time_slots]
    assert torch.equal(out["tok_in"][..., other], tok[:, :-1][..., other])
    assert not torch.equal(out["tok_in"][..., time_slots], tok[:, :-1][..., time_slots])
    f_other = [c for c in range(T.N_FEAT) if c not in pace.AGE_COLS and c != T.F_TOD]
    assert torch.equal(out["feat_in"][..., f_other], feat[:, 1:][..., f_other])
    assert not torch.equal(out["feat_in"][..., list(pace.AGE_COLS)], feat[:, 1:][..., list(pace.AGE_COLS)])
    assert torch.equal(out["ctx_in"][..., :5], ctx[:, :-1][..., :5])
    # fast gaps (under 1 ms) keep their tokens; a zero gap stays zero; inactive stays inactive
    o, o2 = tok[:, :-1, T.S_DT_OCT], out["tok_in"][..., T.S_DT_OCT]
    assert torch.equal(o2[o <= 20], o[o <= 20])
    assert ((o2 == 0) == (o == 0)).all() and ((o2 < 0) == (o < 0)).all()
    # codes stay in range
    assert int(o2.max()) <= 47 and int(out["feat_in"][..., list(pace.AGE_COLS)].max()) <= 48
    # the time-of-day bin starts true and never runs backwards
    tod = out["feat_in"][..., T.F_TOD].long()
    assert torch.equal(tod[:, 0], feat[:, 1, T.F_TOD].long()) and (tod[:, 1:] >= tod[:, :-1]).all()


def test_no_shift_is_no_change(stream):
    (tok, ctx, feat), _ = _batch(stream, [100, 30000], 512)
    gen = torch.Generator().manual_seed(1)
    zero = torch.zeros((2, 1), dtype=torch.float64)
    for lo, hi in ((20.0, 23.0), (0.0, 0.0)):
        out = pace.noisy_inputs(tok, ctx, feat, gen, lo=lo, hi=hi, k=zero)
        assert torch.equal(out["tok_in"], tok[:, :-1]) and torch.equal(out["ctx_in"], ctx[:, :-1])
        assert torch.equal(out["feat_in"], feat[:, 1:])
    # a ramp that starts above every gap: also nothing
    out = pace.noisy_inputs(tok, ctx, feat, gen, lo=60.0, hi=61.0, k=zero + 2.5)
    assert torch.equal(out["tok_in"], tok[:, :-1]) and torch.equal(out["feat_in"], feat[:, 1:]) and torch.equal(out["ctx_in"], ctx[:, :-1])


def test_integer_shift_moves_octaves_ages_and_bins_together(stream):
    (tok, ctx, feat), _ = _batch(stream, [30000, 45000], 1024)
    gen = torch.Generator().manual_seed(2)
    k = torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
    out = pace.noisy_inputs(tok, ctx, feat, gen, lo=0.0, hi=0.0, k=k)
    o, o2 = tok[:, :-1, T.S_DT_OCT].long(), out["tok_in"][..., T.S_DT_OCT].long()
    for b, kk in enumerate((2, -1)):
        live = o[b] >= 1
        assert torch.equal(o2[b][live], (o[b][live] + kk).clamp(1, 47))
        a, a2 = feat[b, 1:][:, list(pace.AGE_COLS)].long(), out["feat_in"][b][:, list(pace.AGE_COLS)].long()
        assert torch.equal(a2[a >= 2], (a[a >= 2] - 1 + kk).clamp(1, 47) + 1) and torch.equal(a2[a < 2], a[a < 2])
        c, c2 = ctx[b, :-1, 5].long(), out["ctx_in"][b, :, 5].long()
        assert torch.equal(c2[c >= 2], (c[c >= 2] - 1 + kk).clamp(1, 47) + 1) and torch.equal(c2[c < 2], c[c < 2])
    # bins passed inside the window: about 4 times as many on the clock that runs 4 times slower
    tod, tod2 = feat[:, 1:, T.F_TOD].long(), out["feat_in"][..., T.F_TOD].long()
    true_span = (tod[0, -1] - tod[0, 0]).item()
    assert 4 * true_span - 4 <= (tod2[0, -1] - tod2[0, 0]).item() <= 4 * true_span + 4


def test_a_days_first_message_is_not_warped(stream):
    z = T2.from_v1(T.tokenize(stream, _vocab()), T2.ALL, _vocab())
    n = 300
    tok = np.concatenate([np.full((1, T2.N_SLOTS), -1, np.int16), z["tok"][:n]])[None]     # the pool's start-of-day row, then the day
    ctx = np.concatenate([np.zeros((1, T.N_CTX), np.uint8), z["ctx"][:n]])[None]
    feat = np.concatenate([np.zeros((1, T.N_FEAT), np.uint8), z["feat"][:n]])[None]
    tok, ctx, feat = (torch.from_numpy(x) for x in (tok, ctx, feat))
    out = pace.noisy_inputs(tok, ctx, feat, torch.Generator().manual_seed(0), lo=0.0, hi=0.0, k=torch.tensor([[3.0]], dtype=torch.float64))
    assert torch.equal(out["tok_in"][0, :2], tok[0, :2])                 # the start row and the first message
    assert int(tok[0, 1, T.S_DT_OCT]) > 40                               # (its "gap" is the time since midnight)


# ---------------------------------------------------------------- the model

def _model(n_clock=0, n_ctx=64):
    from lobzip.nn.model import Config, LobModel
    torch.manual_seed(0)
    return LobModel(Config(n_ctx=n_ctx, d_model=64, n_layer=2, n_head=4, d_head=64, d_feat=4, schema="v2", variant="pcl",
                           pos="count", n_clock=n_clock))


def test_model_reads_input_copies_and_the_anchor(stream):
    (tok, ctx, feat), _ = _batch(stream, [30000, 45000], 64)
    pos = (torch.tensor([30000, 45000])[:, None] + torch.arange(65)[None, :]).double()
    m = _model(0)
    base = m(tok, ctx, feat, total_only=True, extra={"pos": pos})
    same = m(tok, ctx, feat, total_only=True, extra={"pos": pos, "tok_in": tok[:, :-1], "ctx_in": ctx[:, :-1], "feat_in": feat[:, 1:]})
    assert base.item() == same.item()
    gen = torch.Generator().manual_seed(0)
    noised = m(tok, ctx, feat, total_only=True, extra={"pos": pos, **pace.noisy_inputs(tok, ctx, feat, gen, lo=0.0, hi=0.0, integer=True)})
    assert noised.item() != base.item()
    # with the anchor: the clock feature changes the loss, row 0's value is never read (aligned like feat)
    m1 = _model(1)
    clock = torch.full((2, 65, 1), 96, dtype=torch.uint8)
    a = m1(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock})
    clock2 = clock.clone(); clock2[:, 0] = 7
    assert m1(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock2}).item() == a.item()
    clock3 = clock.clone(); clock3[:, 1:] = 104
    assert m1(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock3}).item() != a.item()


# ---------------------------------------------------------------- the pool

def test_pool_with_the_anchor(tmp_path, monkeypatch):
    from lobzip.scale import pool as P, widepool
    monkeypatch.setattr(P, "POOLS", tmp_path / "pools")
    # a small pack of two symbols' first messages
    src = wide.Pack(DAY, PACK_DIR)
    w = wide.PackWriter(DAY, tmp_path / "packs")
    streams = {}
    for sym, n in (("INTC", 30000), ("AMZN", 20000)):
        streams[sym] = {k: v[:n].copy() for k, v in src.read(sym).items()}
        w.add(sym, streams[sym])
    w.close(note="test")
    pairs = [("INTC", DAY), ("AMZN", DAY)]
    kw = dict(workers=1, schema="v2", variant="pcl", log=lambda *x: None)
    plain = widepool.build_pool("plain", pairs, tmp_path / "packs", _vocab(), **kw)
    with_pace = widepool.build_pool("paced", pairs, tmp_path / "packs", _vocab(), pace=True, **kw)
    assert "pace" not in plain and with_pace["pace"] is True
    for k in ("tok", "feat", "ctx"):                    # the three old files are the same bytes
        assert (P.POOLS / "plain" / f"{k}.npy").read_bytes() == (P.POOLS / "paced" / f"{k}.npy").read_bytes()
    assert not (P.POOLS / "plain" / "pace.npy").exists()
    td = P.PoolData("paced", pos="count", pace=True)
    clock = td.extra["clock"]
    assert clock.shape == (50002, 1) and clock.dtype == torch.uint8
    for day, sym in enumerate(("INTC", "AMZN")):
        lo = int(td.start[day])
        assert clock[lo, 0] == 0                        # the start-of-day row
        assert np.array_equal(clock[lo + 1:lo + int(td.rows[day]), 0].numpy(), pace.anchor_codes(streams[sym]["ts"]))
    assert "clock" not in P.PoolData("paced", pos="count").extra and "clock" not in P.PoolData("plain").extra
    with pytest.raises(ValueError):
        P.PoolData("plain", pace=True)
    # the evaluation path gathers it with the batch, and the trainer runs with and without noise
    from lobzip.nn.evaluate import day_nll, gather_extra
    idx = td.start[0] + 1000 + np.arange(65)[None, :]
    ex = gather_extra(td, idx, "cpu")
    assert ex["clock"].shape == (1, 65, 1) and ex["pos"].shape == (1, 65)
    m = _model(1)
    assert np.isfinite(day_nll(m, td, 0, 0, 256, amp=False)).all()
    from lobzip.scale.trainer import train_resumable
    for noise in (None, {"k_max": 3.0, "lo": 20.0, "hi": 23.0, "integer": False}):
        m = _model(1)
        done, info = train_resumable(m, td, 3, 2, 1e-3, tmp_path / f"state_{bool(noise)}.pt", amp=False, log=lambda *x: None,
                                     pace_noise=noise)
        assert done and info["steps_done"] == 3


# ---------------------------------------------------------------- options off = the untouched package

def _run_both(args, tmp_path):
    out = {}
    for name, path in (("old", ROOT), ("new", SRC)):
        f = tmp_path / f"{name}.npz"
        env = {**os.environ, "PYTHONPATH": str(path), "LOBZIP_DATA_DIR": str(tmp_path / f"data_{name}")}
        r = subprocess.run([sys.executable, str(HERE / "old_vs_new.py"), *args, "--out", str(f), "--expect", str(path)],
                           env=env, capture_output=True, text=True, cwd=str(tmp_path))
        assert r.returncode == 0, r.stderr[-2000:]
        out[name] = dict(np.load(f))
    return out


def test_options_off_same_loss_as_the_untouched_package(tmp_path):
    res = _run_both(["loss"], tmp_path)
    assert set(res["old"]) == set(res["new"]) and len(res["old"]) >= 4
    for k in res["old"]:
        assert np.array_equal(res["old"][k], res["new"][k]), k      # bit for bit


def test_options_off_same_rollouts_as_the_untouched_package(tmp_path):
    res = _run_both(["sample"], tmp_path)
    assert set(res["old"]) == set(res["new"]) and len(res["old"]) >= 10
    for k in res["old"]:
        assert np.array_equal(res["old"][k], res["new"][k]), k


# ---------------------------------------------------------------- the sampler with the anchor

CKPT = ROOT / "data" / "hf_ckpt" / "ladder_M_5d_2p.pt"      # the trained 7.6M window-128 model (no anchor)


def _grafted(scale):
    """The trained model with an anchor input added: its own weights, and an anchor branch whose output
    layer is `scale` times a random matrix (scale 0: the anchor is read and changes nothing)."""
    from dataclasses import replace
    from lobzip.nn.model import LobModel, load_model
    base = load_model(CKPT, "cpu")
    torch.manual_seed(3)
    m = LobModel(replace(base.cfg, n_clock=1))
    m.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        m.pc.weight.mul_(scale * 50.0)
        m.pc.bias.zero_()
    m.mpid_vocab, m.extra = base.mpid_vocab, {}
    return base, m.eval()


@pytest.fixture(scope="module")
def two_streams():
    from lobzip import book
    pack = wide.Pack(DAY, PACK_DIR)
    return {s: book.relabel_ids({k: v[:30000].copy() for k, v in pack.read(s).items()}) for s in ("AMZN", "INTC")}


def test_an_anchor_that_changes_nothing_gives_the_old_rollouts(two_streams):
    from lobzip.nn import api2
    base, m = _grafted(0.0)
    torch.set_num_threads(4)
    want, _ = api2.generate2(base, api2.Day2(base, two_streams["AMZN"]), [9000, 28000], n_messages=30, seed=0)
    got, info = api2.generate2(m, api2.Day2(m, two_streams["AMZN"]), [9000, 28000], n_messages=30, seed=0)
    assert all(np.array_equal(want[k], got[k]) for k in want)
    codes = pace.anchor_codes(two_streams["AMZN"]["ts"])
    assert info["anchor_codes_real"] == [int(codes[9000]), int(codes[28000])] == info["anchor_codes_used"]


def test_the_sampler_reads_the_anchor_where_training_does(two_streams):
    """The first generated message's distribution is the one `forward` (the training path) gives for that
    message from the real rows and the pool's anchor column; the stream then keeps the start's anchor."""
    from lobzip.nn import api2
    _, m = _grafted(1.0)
    day = api2.Day2(m, two_streams["AMZN"])
    g0, c = 20000, 64
    codes = pace.anchor_codes(two_streams["AMZN"]["ts"])
    assert np.array_equal(day.pace[:-1], codes)
    stp = api2.start_stepper(day, [g0], context=c)
    assert stp.clock.tolist() == [[int(codes[g0])]]
    stp.begin()
    p_type = m.head_probs(stp.z0, T2.S_TYPE)[0].detach().numpy()
    rows = np.arange(g0 - c - 1, g0 + 1)                    # the window whose last target is message g0
    tok, ctx, feat = (torch.from_numpy(day.z[k][rows])[None] for k in ("tok", "ctx", "feat"))
    extra = {"pos": torch.from_numpy(rows + 1.0)[None], "clock": torch.from_numpy(codes[rows])[None, :, None]}
    with torch.no_grad():
        nll = m(tok, ctx, feat, extra=extra)[0, -1, T2.S_TYPE].item()
    real_type = int(day.z["tok"][g0, T2.S_TYPE])
    assert abs(-np.log(p_type[real_type]) - nll) < 2e-4
    # the anchor matters to this grafted model, and the dial moves it for the context rows and the stream
    up = api2.start_stepper(api2.Day2(m, two_streams["AMZN"]), [g0], context=c, anchor_shift=8)
    assert up.clock.tolist() == [[int(codes[g0]) + 8]]
    up.begin()
    assert not np.allclose(m.head_probs(up.z0, T2.S_TYPE)[0].detach().numpy(), p_type, atol=1e-6)
    extra["clock"] = extra["clock"] + 8
    with torch.no_grad():
        nll_up = m(tok, ctx, feat, extra=extra)[0, -1, T2.S_TYPE].item()
    assert abs(-np.log(m.head_probs(up.z0, T2.S_TYPE)[0].detach().numpy()[real_type]) - nll_up) < 2e-4
    fixed = api2.start_stepper(api2.Day2(m, two_streams["AMZN"]), [g0], context=c, anchor_value=100)
    assert fixed.clock.tolist() == [[100]]


def test_long_sampler_with_the_anchor_is_generate2(two_streams):
    import importlib.util
    from lobzip.nn import api2
    spec = importlib.util.spec_from_file_location("csl15", str(EXP / "sim" / "cloud_sample_long.py"))
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    _, m = _grafted(1.0)
    torch.set_num_threads(4)
    c = m.cfg.n_ctx // 2
    pos = [9000, 20000]
    for shift in (0, -8):
        ref = {s: api2.generate2(m, api2.Day2(m, two_streams[s]), pos, n_messages=25, seed=0, anchor_shift=shift)[0] for s in two_streams}
        prep = {s: C.prepare_symbol(api2, m, two_streams[s], pos, c, anchor_shift=shift) for s in two_streams}
        jobs = [(s, j) for j in range(2) for s in two_streams]
        stp = C.start_many(m, prep, jobs)
        rngs = [np.random.default_rng([0, int(prep[s]["idx"][j])]) for s, j in jobs]
        out, info, n_valid, stopped = C.sample_long(api2, stp, 25, rngs)
        for (s, j), rows in zip(jobs, out):
            for k, (name, t) in enumerate(zip(api2.T.STREAM_COLS, api2.T.STREAM_TYPES)):
                assert np.array_equal(rows[:, k].astype(t), ref[s][name][j]), (shift, s, j, name)
    # the clock record: block times as long_score.py defines them
    store = {}
    real_ts = np.asarray(two_streams["AMZN"]["ts"])
    sim_ts = real_ts[9000:9000 + 900] + 5                    # a "rollout" that is the real continuation, 5 ns late
    C.clock_times(store, sim_ts, real_ts, {"g0": 9000, "real_id": 1, "deep": False}, [0, 400, 2000], (96, 96))
    assert sorted(store) == ["0", "400"]                     # depth 2,000 is beyond this rollout
    assert store["0"]["real_block_s"][0] == (real_ts[9399] - real_ts[8999]) / 1e9
    assert store["0"]["sim_block_s"][0] == (real_ts[9399] + 5 - real_ts[8999]) / 1e9
    assert store["400"]["sim_block_s"][0] == store["400"]["real_block_s"][0] == (real_ts[9799] - real_ts[9399]) / 1e9
    assert store["400"]["real_cum_s"][0] == (real_ts[9799] - real_ts[8999]) / 1e9
    # the split into how often and how long: slow gaps (1.05 ms or more) of the block, their number and their sum
    gaps = np.diff(real_ts[9399:9800])
    assert len(gaps) == 400 and store["400"]["real_slow_n"][0] == int((gaps >= 2**20).sum()) == store["400"]["sim_slow_n"][0]
    assert store["400"]["real_slow_s"][0] == float(gaps[gaps >= 2**20].sum() / 1e9)
    assert store["400"]["real_slow_s"][0] > 0.95 * store["400"]["real_block_s"][0]          # the slow gaps hold nearly all the time
    summ = C.clock_summary({"AMZN": store}, {"sets": {"main": {"depths": [0, 400], "symbols": {"AMZN": 1}}}}, None)
    assert summ["main"]["400"]["slow_count_ratio"] == 1.0 and summ["main"]["400"]["slow_length_ratio"] == 1.0
    assert abs(summ["main"]["0"]["time_ratio"] - 1.0) < 1e-6


# ---------------------------------------------------------------- the forward pace ("goal"), added later

def test_goal_codes_and_their_stand_in(stream):
    ts = (np.arange(6000) * 10**9 + 4 * 3600 * 10**9).astype(np.int64)           # one message per second
    g, s = pace.goal_codes(ts), pace.goal_stand_in(ts)
    assert g[0] == 0 and (g[1:] == 96).all()            # also at the end of the day, where fewer messages are left
    assert s[0] == 0 and s[1] == 0 and (s[2:] == 96).all()
    ts = stream["ts"]
    g, s = pace.goal_codes(ts), pace.goal_stand_in(ts)
    n, m = len(ts), pace.GOAL_MESSAGES
    code = lambda count, ns: int(np.clip(np.rint(8 * np.log2(count / (max(int(ns), 1) / 1e9))) + 96, 1, 255))
    for i in (1, 2, 500, 30000, n - m, n - 100, n - 1):
        last = min(i + m - 1, n - 1)
        assert g[i] == code(last - i + 1, ts[last] - ts[i - 1]), i               # messages i .. last, from the previous message on
    for i in (2, 3, 500, m + 1, m + 2, 30000, n - 1):
        first = max(i - 1 - m, 0)
        assert s[i] == code(i - 1 - first, ts[i - 1] - ts[first]), i             # the gaps of the m messages before i
    assert np.array_equal(pace.goal_stand_in(ts[:30000]), s[:30000])             # the stand-in reads the past only
    assert not np.array_equal(pace.goal_codes(ts[:30000]), g[:30000])            # the goal reads the future
    # where the pace is steady the two agree: the stand-in at i is the goal of m messages earlier, exactly
    assert np.array_equal(s[m + 1:], g[1:n - m])


def test_pool_with_the_forward_pace(tmp_path, monkeypatch):
    from lobzip.scale import pool as P, widepool
    monkeypatch.setattr(P, "POOLS", tmp_path / "pools")
    src = wide.Pack(DAY, PACK_DIR)
    w = wide.PackWriter(DAY, tmp_path / "packs")
    s = {k: v[:20000].copy() for k, v in src.read("AMZN").items()}
    w.add("AMZN", s)
    w.close(note="test")
    meta = widepool.build_pool("fwd", [("AMZN", DAY)], tmp_path / "packs", _vocab(), workers=1, schema="v2", variant="pcl",
                               log=lambda *x: None, pace="forward")
    assert meta["pace"] == "forward" and not (P.POOLS / "fwd" / "pace.npy").exists()
    td = P.PoolData("fwd", pos="count", pace="forward")
    assert td.extra["clock"][0, 0] == 0 and np.array_equal(td.extra["clock"][1:, 0].numpy(), pace.goal_codes(s["ts"]))
    with pytest.raises(ValueError):
        P.PoolData("fwd", pace=True)


def test_a_forward_model_is_sampled_with_the_stand_in_on_every_row(two_streams):
    from lobzip.nn import api2
    _, m = _grafted(1.0)
    m.extra = {"config": {"anchor": "forward"}}
    day = api2.Day2(m, two_streams["AMZN"])
    g0, c = 20000, 64
    held = int(pace.goal_stand_in(two_streams["AMZN"]["ts"])[g0])
    stp = api2.start_stepper(day, [g0], context=c)
    assert stp.clock.tolist() == [[held]]
    stp.begin()
    p_type = m.head_probs(stp.z0, T2.S_TYPE)[0].detach().numpy()
    rows = np.arange(g0 - c - 1, g0 + 1)
    tok, ctx, feat = (torch.from_numpy(day.z[k][rows])[None] for k in ("tok", "ctx", "feat"))
    extra = {"pos": torch.from_numpy(rows + 1.0)[None], "clock": torch.full((1, len(rows), 1), held, dtype=torch.uint8)}
    with torch.no_grad():
        nll = m(tok, ctx, feat, extra=extra)[0, -1, T2.S_TYPE].item()
    assert abs(-np.log(p_type[int(day.z["tok"][g0, T2.S_TYPE])]) - nll) < 2e-4


# ---------------------------------------------------------------- censoring (variant H, added later)

def test_censoring_hides_only_the_length_of_slow_gaps(stream):
    (tok, ctx, feat), _ = _batch(stream, [20000, 45000], 512)
    keep = tok.clone(), ctx.clone(), feat.clone()
    t, c, f = pace.censor_inputs(tok[:, :-1], ctx[:, :-1], feat[:, 1:], 21)
    assert torch.equal(tok, keep[0]) and torch.equal(ctx, keep[1]) and torch.equal(feat, keep[2])
    o = tok[:, :-1, T.S_DT_OCT]
    slow = o >= 21
    assert slow.any() and (~slow).any()
    assert (t[..., T.S_DT_OCT][slow] == 21).all() and (t[..., T.S_DT_M1][slow] == -1).all() and (t[..., T.S_DT_M2][slow] == -1).all()
    assert torch.equal(t[~slow], tok[:, :-1][~slow])                       # a fast gap's whole row is untouched
    other = [s for s in range(tok.shape[2]) if s not in (T.S_DT_OCT, T.S_DT_M1, T.S_DT_M2)]
    assert torch.equal(t[..., other], tok[:, :-1][..., other])
    ages = list(pace.AGE_COLS)
    assert torch.equal(f[..., ages], feat[:, 1:][..., ages].clamp(max=22)) and int(feat[:, 1:][..., ages].max()) > 22
    rest = [k for k in range(T.N_FEAT) if k not in ages]
    assert torch.equal(f[..., rest], feat[:, 1:][..., rest])                # the time-of-day bin too
    assert torch.equal(c[..., :5], ctx[:, :-1][..., :5]) and torch.equal(c[..., 5], ctx[:, :-1][..., 5].clamp(max=22))
    again = pace.censor_inputs(t, c, f, 21)
    assert all(torch.equal(x, y) for x, y in zip(again, (t, c, f)))        # censoring twice is censoring once


def test_a_censored_model_cannot_see_how_long_a_slow_gap_was(stream):
    from dataclasses import replace
    from lobzip.nn.model import LobModel
    (tok, ctx, feat), _ = _batch(stream, [30000, 45000], 64)
    pos = (torch.tensor([30000, 45000])[:, None] + torch.arange(65)[None, :]).double()
    plain = _model(1)
    torch.manual_seed(0)
    m = LobModel(replace(plain.cfg, censor=21))
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), m.state_dict().values()))    # same weights: no new ones
    clock = torch.full((2, 65, 1), 100, dtype=torch.uint8)
    base = m(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock})
    assert base.item() != plain(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock}).item()
    # every gap of 1.05 ms or more made 4 times as long in the inputs (ages with it; the time-of-day bins kept):
    gen = torch.Generator().manual_seed(0)
    moved = pace.noisy_inputs(tok, ctx, feat, gen, lo=20.0, hi=20.0, k=torch.full((2, 1), 2.0, dtype=torch.float64))
    assert not torch.equal(moved["tok_in"], tok[:, :-1])
    moved["feat_in"][..., T.F_TOD] = feat[:, 1:, T.F_TOD]
    same = m(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock, **moved})
    assert same.item() == base.item()                                       # the censored model: not a bit of difference
    seen = plain(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock, **moved}).item()
    assert seen != plain(tok, ctx, feat, total_only=True, extra={"pos": pos, "clock": clock}).item()     # the plain model sees it


def test_a_censored_model_is_sampled_as_it_is_trained(two_streams):
    from dataclasses import replace
    from lobzip.nn import api2
    from lobzip.nn.model import LobModel
    _, g = _grafted(1.0)
    m = LobModel(replace(g.cfg, censor=21))
    m.load_state_dict(g.state_dict())
    m.mpid_vocab, m.extra = g.mpid_vocab, {}
    m.eval()
    day = api2.Day2(m, two_streams["AMZN"])
    g0, c = 9000, 64                                    # before the open: slow gaps in view
    stp = api2.start_stepper(day, [g0], context=c)
    stp.begin()
    p_type = m.head_probs(stp.z0, T2.S_TYPE)[0].detach().numpy()
    rows = np.arange(g0 - c - 1, g0 + 1)
    tok, ctx, feat = (torch.from_numpy(day.z[k][rows])[None] for k in ("tok", "ctx", "feat"))
    extra = {"pos": torch.from_numpy(rows + 1.0)[None], "clock": torch.from_numpy(day.pace[rows])[None, :, None]}
    with torch.no_grad():
        nll = m(tok, ctx, feat, extra=extra)[0, -1, T2.S_TYPE].item()
        nll_plain = g(tok, ctx, feat, extra=extra)[0, -1, T2.S_TYPE].item()
    assert abs(-np.log(p_type[int(day.z["tok"][g0, T2.S_TYPE])]) - nll) < 2e-4 and abs(nll - nll_plain) > 1e-6
    out, info = api2.generate2(m, api2.Day2(m, two_streams["AMZN"]), [9000, 20000], n_messages=20, seed=0)
    assert out["ts"].shape == (2, 20) and (np.diff(out["ts"], axis=1) >= 0).all()


# ---------------------------------------------------------------- the anchor governor (added 22:50)

def _csl():
    import importlib.util
    spec = importlib.util.spec_from_file_location("csl15g", str(EXP / "sim" / "cloud_sample_long.py"))
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    return C


def test_anchor_governor_rule():
    C = _csl()
    k = 4
    hist = np.array([[0, 10, 20, 30, 40], [0, 10, 20, 30, 40]], np.int64) * 10**6       # the last 5 real messages: 10 ms apart
    g = C.AnchorGovernor(np.array([100, 0]), hist, k, slope=-0.1, c0=-8.0, phi=1.0, bound=32.0)
    assert g.goal.tolist() == [40e6, 40e6]
    assert g.clock().tolist() == [[92], [0]]             # real anchor + c0; a missing anchor (0) stays missing
    alive = np.array([True, True])
    # the next message comes 10 ms later: the last 4 messages took 40 ms, as the goal: nothing moves
    g.update(0, np.array([50, 50]) * 10**6, alive)
    assert np.allclose(g.c, -8.0)
    # then a message 1 ms later: the last 4 took 31 ms: fast: e = log(40 / 31) > 0, the anchor goes DOWN (slope < 0)
    g.update(1, np.array([51, 51]) * 10**6, alive)
    want = -8.0 + np.log(40 / 31) / (-0.1 * k)
    assert np.allclose(g.c, want) and want < -8.0
    # a stopped rollout keeps its offset; the bound holds
    g.update(2, np.array([51, 51]) * 10**6, np.array([True, False]))
    assert g.c[1] == want and g.c[0] < want
    for m in range(3, 4000):
        g.update(m, np.array([51, 51]) * 10**6, np.array([True, False]))
    assert g.c[0] == -40.0 and g.clock()[0, 0] == 60
    assert g.trace[0][0] == 0 and len(g.trace) == 40


def test_long_sampler_with_the_governor_moves_the_stream_anchor(two_streams):
    from lobzip.nn import api2
    C = _csl()
    _, m = _grafted(1.0)
    torch.set_num_threads(4)
    c = m.cfg.n_ctx // 2
    k = 8
    pos = [20000, 28000]
    prep = {"INTC": C.prepare_symbol(api2, m, two_streams["INTC"], pos, c, anchor_shift=-3)}
    jobs = [("INTC", 0), ("INTC", 1)]
    stp = C.start_many(m, prep, jobs)
    ts = np.asarray(two_streams["INTC"]["ts"], np.int64)
    hist = np.stack([ts[p - k - 1:p] for p in pos])
    assert (hist[:, -1] > hist[:, 0]).all()                 # (real gaps before these starts, not one time stamp)
    gov = C.AnchorGovernor(prep["INTC"]["anchor_real"], hist, k, slope=-0.07, c0=-3.0)
    stp.clock = gov.clock()
    assert np.array_equal(stp.clock, prep["INTC"]["clock"])                 # starts where the shifted start does
    rngs = [np.random.default_rng([0, p]) for p in pos]
    out, info, n_valid, stopped = C.sample_long(api2, stp, 30, rngs, gov=gov)
    assert (n_valid == 30).all() and (np.diff(out[:, :, 0], axis=1) >= 0).all()
    assert np.array_equal(stp.clock, gov.clock()) and not np.allclose(gov.c, -3.0)   # the offsets moved, and the stream holds them
    # without a governor the same call is the dial: the anchor stays where the start put it
    stp2 = C.start_many(m, prep, jobs)
    out2, _, _, _ = C.sample_long(api2, stp2, 30, [np.random.default_rng([0, p]) for p in pos])
    assert np.array_equal(stp2.clock, prep["INTC"]["clock"])
