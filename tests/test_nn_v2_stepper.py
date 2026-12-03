"""Tests of the schema v2 Stepper and arithmetic coder (lobzip.nn.stepper.Stepper2, lobzip.nn.accode),
written by the check experiments/09b_tokenization_check.

What is tested, on CPU with tiny random models:
  - driven one slot at a time, a v2 model asks for exactly the slots the tokenizer wrote, sees the
    features and the ctx the tokenizer computed, costs what the whole-window scorer says, and the
    arithmetic-coded bytes decode to the stream (every combination of switches that matters);
  - the stream used for that really exercises every new slot (hits, misses, escapes);
  - the file path of accode (encode -> code.bin -> decode -> check) works for a v2 checkpoint and
    for a v1 checkpoint;
  - models with other inputs are refused with a message that names the input;
  - the whole-window scorer is causal WITHIN a message: changing the class of slot k leaves the
    losses of the slots before k bit-identical, and the two halves of ctx do not reach the slots
    before `rank` and `szeq`;
  - the decoders of tokens2 lose a stream whose best bid is under one cent (found by the check on
    non-panel symbols): two expected failures that turn into passes once tokens2.py is fixed.
"""
import numpy as np
import pytest
import torch

from lobzip import ac, book, data
from lobzip.nn import accode, tokens as T, tokens2 as T2
from lobzip.nn.evaluate import day_nll
from lobzip.nn.model import Config, LobModel, save_model
from lobzip.nn.prep import TokData
from lobzip.nn.stepper import Stepper, Stepper2, make_stepper

DTYPES = {"ts": np.int64, "type": np.uint8, "side": np.uint8, "price": np.int64, "size": np.int32,
          "remaining": np.int32, "printable": np.uint8, "order_id": np.int64, "old_order_id": np.int64,
          "mpid": np.uint32}
TINY = dict(n_ctx=16, d_model=32, n_layer=2, n_head=2, d_head=32, d_feat=4)


@pytest.fixture(scope="module")
def vocab():
    return np.array([data.mpid_code("UBSS"), data.mpid_code("GSCO")], np.int64)


def deep_stream(n, seed):
    """A valid random stream built to use every new slot of schema v2: 90 price levels a side (so
    that orders are named at level 63 and deeper), adds far from the touch at prices that come back
    (price-list hits) and at new ones (misses), replaces that move a little and a lot, prices off
    the cent, long time gaps, every message type."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in data.CODED_COLUMNS}
    live, ids = {}, []                                # id -> [side, price, shares left]; live ids
    state = {"ts": 34_200 * 10**9, "id": 100}
    mid, gap = 5_000, 60                              # ticks; the bids start `gap` ticks under the mid

    def emit(t, side, price, size, rem, pr, oid, old, mpid):
        state["ts"] += int(rng.choice([0, 1, 250, 10_000, 3_000_000, 5_000_000_000], p=[.2, .2, .2, .2, .15, .05]))
        for k, v in zip(data.CODED_COLUMNS, (state["ts"], t, side, price, size, rem, pr, oid, old, mpid)):
            cols[k].append(v)

    def price_at(side, off, sub=0):                   # `off` ticks behind the mid on that side
        return (mid - off if side == 0 else mid + off) * 100 + sub

    last_add = [0, 0]                                 # price of the latest add of each side

    def add(side, price, size, is_f=False):
        state["id"] += int(rng.integers(1, 5))
        live[state["id"]] = [side, price, size]
        ids.append(state["id"])
        last_add[side] = price
        emit(1 if is_f else 0, side, price, size, size, 1, state["id"], 0,
             int(rng.choice([data.mpid_code("UBSS"), data.mpid_code("NITE")])) if is_f else 0)

    for k in range(90):
        for side in (0, 1):
            add(side, price_at(side, gap + k), 100)
    far_again = (600, 1234, 2500, 4000)               # far prices that are used again and again
    while len(cols["ts"]) < n:
        u = rng.random()
        if u < 0.40 or len(ids) < 100:
            side, v = int(rng.integers(0, 2)), rng.random()
            best = max((o[1] for o in live.values() if o[0] == 0), default=0) // 100 if side == 0 else \
                min((o[1] for o in live.values() if o[0] == 1), default=10**9) // 100
            if v < 0.55:
                off = gap + int(rng.integers(0, 110))
            elif v < 0.75:
                off = int(rng.choice(far_again))
            elif v < 0.90:
                off = int(rng.integers(400, 4900))
            else:                                     # better than the own best by more than 32 ticks, not crossing
                room = mid - best if side == 0 else best - mid
                if room < 45:                         # no room left: clear the top of that side first
                    for oid in [o for o in ids if live[o][0] == side and abs(live[o][1] // 100 - mid) < 50]:
                        ids.remove(oid)
                        _, pr, rem = live.pop(oid)
                        emit(2, side, pr, rem, 0, 1, oid, 0, 0)
                    best = max((o[1] for o in live.values() if o[0] == 0), default=0) // 100 if side == 0 else \
                        min((o[1] for o in live.values() if o[0] == 1), default=10**9) // 100
                    room = mid - best if side == 0 else best - mid
                off = room - int(rng.integers(33, 40)) if 0 < best < 10**7 else gap
                off = max(off, 8)
            sub = int(rng.integers(1, 100)) if rng.random() < 0.04 else 0
            add(side, price_at(side, off, sub), int(rng.choice([1, 100, 100, 250, 1234, 20_000])), rng.random() < 0.05)
            continue
        k = len(ids) - 1 - int(min(rng.geometric(0.3) - 1, len(ids) - 1)) if rng.random() < 0.4 else int(rng.integers(0, len(ids)))
        if rng.random() < 0.25:                       # an older order at the price of a recent add (a price-list hit)
            sd = int(rng.integers(0, 2))
            same = [j for j, o in enumerate(ids[:-16]) if live[o][0] == sd and live[o][1] == last_add[sd]]
            if same:
                k = same[int(rng.integers(0, len(same)))]
        oid = ids[k]
        side, price, rem = live[oid]
        if u < 0.62:                                  # delete
            del live[oid]
            ids.pop(k)
            emit(2, side, price, rem, 0, 1, oid, 0, 0)
        elif u < 0.68 and rem > 1:                    # partial cancel
            qty = int(rng.integers(1, rem))
            live[oid][2] -= qty
            emit(3, side, price, qty, rem - qty, 1, oid, 0, 0)
        elif u < 0.78:                                # execution, with its own price one time in three
            qty = rem if rng.random() < 0.5 else int(rng.integers(1, rem + 1))
            live[oid][2] -= qty
            if rem == qty:
                del live[oid]
                ids.pop(k)
            if rng.random() < 0.33:
                emit(5, side, max(1, price + 100 * int(rng.integers(-3, 4))), qty, rem - qty, int(rng.random() < 0.8), oid, 0, 0)
            else:
                emit(4, side, price, qty, rem - qty, 1, oid, 0, 0)
        else:                                         # replace: a small move, or one out of pmove's range
            w = rng.random()
            move = int(rng.integers(-5, 6)) if w < 0.6 else int(rng.integers(65, 900)) * int(rng.choice([-1, 1]))
            new_price = max(100, (price // 100 - move if side == 0 else price // 100 + move) * 100) + \
                (int(rng.integers(1, 100)) if rng.random() < 0.03 else 0)
            if side == 0:
                new_price = min(new_price, (mid - 8) * 100)
            else:
                new_price = max(new_price, (mid + 8) * 100)
            size = rem if rng.random() < 0.5 else int(rng.choice([1, 100, 300]))
            state["id"] += int(rng.integers(1, 5))
            del live[oid]
            live[state["id"]] = [side, new_price, size]
            ids[k] = state["id"]
            emit(6, side, new_price, size, size, 1, state["id"], oid, 0)
    return {k: np.array(v[:n], dtype=DTYPES[k]) for k, v in cols.items()}


def tiny_model(variant, vocab, seed=1, **extra):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = LobModel(Config(schema="v2", variant=variant, **TINY, **extra)).eval()
    m.mpid_vocab = vocab
    return m


def _td(z, pos="index"):
    if pos == "index":
        return TokData([("X", "d")], symbols=["X"], parts=[z])
    z = dict(z, pos=np.arange(1, len(z["tok"]) + 1, dtype=np.float64))     # experiment 09's pos_count
    return TokData([("X", "d")], symbols=["X"], parts=[z], extra=("pos",))


def _counts(tok):
    c = lambda mask: int(mask.sum())
    return {"lcache_hit": c((tok[:, T2.S_LCACHE] >= 0) & (tok[:, T2.S_LCACHE] < T2.LIST_MISS)),
            "lcache_miss": c(tok[:, T2.S_LCACHE] == T2.LIST_MISS),
            "pmove_exact": c((tok[:, T2.S_PMOVE] >= 0) & (tok[:, T2.S_PMOVE] <= 2 * T2.MOVE_MAX)),
            "pmove_escape": c(tok[:, T2.S_PMOVE] >= T2.PMOVE_NEG),
            "pcache_hit": c((tok[:, T2.S_PCACHE] >= 0) & (tok[:, T2.S_PCACHE] < T2.LIST_MISS)),
            "pcache_miss": c(tok[:, T2.S_PCENTS] >= 0),
            "far_better": c((tok[:, T2.S_POFF] == T.POFF_NEG) & (tok[:, T2.S_PCACHE] >= 0)),
            "sub_cent": c(tok[:, T2.S_SUB] == 1)}


def test_the_test_stream_uses_every_new_slot(vocab):
    s = deep_stream(1500, 7)
    book.replay(s)                                             # raises if a message does not fit
    z = T2.tokenize2(s, mpid_vocab=vocab)
    got = _counts(z["tok"][500:])
    assert all(v >= 5 for v in got.values()), got
    ref = book.relabel_ids(s)
    assert book.streams_equal(ref, T2.detokenize2(z["tok"], z["rawv"], T2.ALL, vocab)[1])
    assert book.streams_equal(ref, T2.decode_serial(z["tok"], z["rawv"], z["rawbits"], T2.ALL, vocab))


def _start(model, s, t0, vocab):
    """A Stepper2 positioned after the first t0 messages of stream s."""
    flags = T2.variant_flags(model.cfg.variant)
    zp = T2.from_v1(T.tokenize({k: v[:t0] for k, v in s.items()}, vocab), flags, vocab)
    state = T2.State2(flags, vocab)
    assert state.apply(zp["tok"], zp["rawv"], np.zeros((t0, 12), np.int64), np.zeros((t0, 10), np.int64)) < 0
    stp = make_stepper(model, [state])
    assert type(stp) is Stepper2
    stp.prime(zp["tok"], zp["ctx"], zp["feat"], t0)
    return stp


@pytest.mark.parametrize("variant,n,pos", [("pcl", 700, "index"), ("p", 250, "index"), ("c", 250, "index"),
                                           ("l", 250, "index"), ("pl", 250, "index"), ("v1slots", 250, "index"),
                                           ("pcl", 700, "count"), ("p", 250, "count")])
def test_stepper2_matches_the_tokenizer_the_window_scorer_and_decodes(vocab, variant, n, pos):
    """Coding message by message asks for the tokenizer's slots, costs what the whole-window
    evaluation says, and the bytes decode to the stream. pos="count": the same for a model with
    rotary positions by message count, whose cached path has to carry each position's count."""
    t0 = 501
    s = deep_stream(t0 + n, 7)
    flags = T2.variant_flags(variant)
    model = tiny_model(variant, vocab, **({} if pos == "index" else {"pos": pos}))
    z = T2.from_v1(T.tokenize(s, vocab), flags, vocab)
    lo = (t0 // 8) * 8
    batched = day_nll(model, _td(z, pos), 0, lo, None, amp=False)[t0 - lo:]
    rows = np.zeros(1, np.int64)
    stp = _start(model, s, t0, vocab)
    st, buf = ac.new_encoder(64 * n)
    bits = np.zeros((n, T2.N_SLOTS))
    raw_bits = np.zeros(n)
    for g in range(t0, t0 + n):
        def choose(slot, r, probs):
            v = int(z["tok"][g, slot])
            assert v >= 0, f"message {g}: the stepper wants slot {T2.SLOT_NAMES[slot]}, the tokenizer left it inactive"
            assert probs.shape[1] == T2.VOCAB[slot]
            bits[g - t0, slot] = -np.log2(probs[0, v])
            accode.enc_symbol(st, buf, accode.make_cdf(probs[0]), v)
            return [v]

        def choose_raw(col, r, nb):
            accode.enc_raw(st, buf, int(z["rawv"][g, col]), int(nb[0]))
            raw_bits[g - t0] += int(nb[0])
            return [z["rawv"][g, col]]

        stp.begin()
        assert np.array_equal(stp.feat[0], z["feat"][g])
        assert not stp.run(rows, choose, choose_raw)[0]
        assert np.array_equal(stp.tok[0], z["tok"][g]), (g, stp.tok[0], z["tok"][g])
        assert np.array_equal(stp.ctx[0], z["ctx"][g])
        assert np.array_equal(stp.rawv[0], z["rawv"][g])
        assert not stp.commit(rows)[0]
        stp.advance()
    size = ac.finish_encoder(st, buf)
    assert np.allclose(bits, batched, atol=2e-3)
    assert np.array_equal(raw_bits, z["rawbits"][t0:].sum(1))           # the coder writes the bits that are charged
    ideal = bits.sum() + z["rawbits"][t0:].sum()
    assert abs(8 * size - ideal) < 0.002 * ideal + 16

    code = buf[:size].copy()
    dst = ac.new_decoder(code)
    stp = _start(model, s, t0, vocab)
    out = np.zeros((n, 10), np.int64)
    for i in range(n):
        stp.begin()
        dead = stp.run(rows, lambda slot, r, p: [accode.dec_symbol(dst, code, accode.make_cdf(p[0]))],
                       lambda col, r, nb: [accode.dec_raw(dst, code, int(nb[0]))])
        assert not dead[0] and not stp.commit(rows)[0]
        out[i] = stp.strm[0]
        stp.advance()
    ref = book.relabel_ids(s)
    assert book.streams_equal({k: v[t0:] for k, v in ref.items()}, T.rows_to_stream(out))
    if variant == "pcl":
        assert all(v >= 3 for v in _counts(z["tok"][t0:]).values()), _counts(z["tok"][t0:])


def test_stepper2_list_mask(vocab):
    s = deep_stream(400, 3)
    model = tiny_model("pcl", vocab)
    stp = _start(model, s, 400, vocab)
    st = stp.states[0]
    stp.tok[0, T2.S_SIDE], stp.tok[0, T2.S_RSIDE] = 0, 1
    m = stp.list_mask(T2.S_PCACHE, np.zeros(1, np.int64))
    assert m.shape == (1, 17) and m[0, 16] and m[0].sum() == len(st.price_list(0)) + 1
    m = stp.list_mask(T2.S_LCACHE, np.zeros(1, np.int64))
    assert m[0, 16] and m[0].sum() == len(st.price_list(1)) + 1


@pytest.mark.parametrize("extra,word", [(dict(ref_exact=True), "ref_exact"), (dict(n_clock=16), "clock"),
                                        (dict(pos="time"), "rotary"), (dict(pos="volume"), "rotary")])
def test_stepper2_refuses_other_inputs(vocab, extra, word):
    model = tiny_model("pcl", vocab, **extra)
    with pytest.raises(NotImplementedError, match=word):
        make_stepper(model, [T2.State2(T2.ALL, vocab)])
    with pytest.raises(NotImplementedError):
        Stepper(model, [T.State(vocab)])


def test_stepper_classes_and_states(vocab):
    v2 = tiny_model("p", vocab)
    with pytest.raises(NotImplementedError):                   # the v1 class does not take a v2 model
        Stepper(v2, [T2.State2(T2.PMOVE, vocab)])
    with pytest.raises(ValueError):                            # states made with other switches than the model's tokens
        Stepper2(v2, [T2.State2(T2.ALL, vocab)])
    with pytest.raises(ValueError):
        Stepper2(v2, [T.State(vocab)])
    torch.manual_seed(1)
    v1 = LobModel(Config(**TINY)).eval()
    assert type(make_stepper(v1, [T.State(vocab)])) is Stepper
    with pytest.raises(NotImplementedError):
        Stepper2(v1, [T2.State2(T2.ALL, vocab)])


@pytest.mark.parametrize("schema", ["v2", "v2count", "v1"])
def test_accode_files_round_trip(tmp_path, monkeypatch, schema):
    """encode -> code.bin -> decode -> check through the file interface, for a v2 checkpoint (and
    for a v1 checkpoint, which takes the path it always took)."""
    if not (data.DATA_DIR / "nn_tokens" / "mpid_vocab.npy").exists():
        pytest.skip("the MPID vocabulary of the panel is missing (save_model stores it)")
    s = deep_stream(900, 11)
    monkeypatch.setattr(data, "load_stream", lambda symbol, date, rebuild=False: s)
    torch.manual_seed(5)
    cfg = {"v2": lambda: Config(schema="v2", variant="pcl", **TINY),
           "v2count": lambda: Config(schema="v2", variant="pcl", pos="count", **TINY),
           "v1": lambda: Config(**TINY)}[schema]()
    ckpt = tmp_path / "tiny.pt"
    save_model(LobModel(cfg).eval(), ckpt)
    threads = torch.get_num_threads()
    try:
        accode.encode(str(ckpt), "X", "d", 600, 300, tmp_path / "enc", per_message=True)
        (tmp_path / "dec").mkdir()
        for name in ("code.bin", "prefix.npz"):                # the decoder's folder holds nothing else
            (tmp_path / "dec" / name).write_bytes((tmp_path / "enc" / name).read_bytes())
        accode.decode(str(ckpt), tmp_path / "dec")
        assert accode.check("X", "d", 600, 300, tmp_path / "dec")
    finally:                                                   # accode switches these on for the process
        torch.use_deterministic_algorithms(False)
        torch.set_num_threads(threads)
    per = np.load(tmp_path / "enc" / "encode_bits.npy")
    size = (tmp_path / "enc" / "code.bin").stat().st_size
    assert per.shape == (300, 2) and abs(8 * size - per.sum()) < 0.002 * per.sum() + 80


def test_window_scorer_is_causal_within_a_message(vocab):
    """Teacher forcing must not let a slot see its own class or a later slot's: change the class
    of slot k of one message and the losses of the slots before k (and of every earlier message)
    stay bit-identical, while a later slot moves. The same for the two halves of ctx, which a
    decoder knows from the rank slot and from the szeq slot on."""
    s = deep_stream(1200, 5)
    z = T2.tokenize2(s, mpid_vocab=vocab)
    model = tiny_model("pcl", vocab, seed=3)
    n_ctx = model.cfg.n_ctx
    rng = np.random.default_rng(0)
    tok = np.full((len(s["ts"]) + 1, T2.N_SLOTS), -1, np.int16)
    tok[1:] = z["tok"]
    ctx = np.zeros((len(tok), T.N_CTX), np.uint8)
    ctx[1:] = z["ctx"]
    feat = np.zeros((len(tok), T.N_FEAT), np.uint8)
    feat[1:] = z["feat"]

    def nll(tok_w, ctx_w, feat_w):
        with torch.no_grad():
            return model(torch.from_numpy(tok_w)[None], torch.from_numpy(ctx_w)[None], torch.from_numpy(feat_w)[None])[0].numpy()

    moved_later = 0
    seen = set()
    for m in rng.choice(np.arange(600, 1150), 60, replace=False):
        r0 = int(m) - 9                                        # the message is target 9 of a window of 16
        w = slice(r0, r0 + n_ctx + 1)
        base = nll(tok[w], ctx[w], feat[w])
        p = 9                                                  # row of the message among the targets
        active = np.flatnonzero(tok[w][p + 1] >= 0)
        for k in active:
            t2 = tok[w].copy()
            t2[p + 1, k] = (t2[p + 1, k] + 1 + rng.integers(0, T2.VOCAB[k] - 1)) % T2.VOCAB[k]
            assert t2[p + 1, k] != tok[w][p + 1, k]
            got = nll(t2, ctx[w], feat[w])
            assert np.array_equal(got[:p], base[:p])           # earlier messages
            assert np.array_equal(got[p, :k], base[p, :k])     # earlier slots of the message
            assert got[p, k] != base[p, k] or T2.VOCAB[k] == 1
            later = active[active > k]
            if len(later):
                moved_later += int((got[p, later] != base[p, later]).any())
            seen.add(int(k))
        s_rank, s_szeq = model.s_rank, model.s_szeq
        for cols, first in ((slice(0, T.CTX_LEVEL), s_rank), (slice(T.CTX_LEVEL, T.N_CTX), s_szeq)):
            c2 = ctx[w].copy()
            c2[p + 1, cols] = (c2[p + 1, cols].astype(np.int64) + 1 + rng.integers(0, 200, 3)) % 256
            got = nll(tok[w], c2, feat[w])
            assert np.array_equal(got[:p], base[:p])
            assert np.array_equal(got[p, :first], base[p, :first])
            if (active >= first).any():
                assert (got[p, first:] != base[p, first:]).any()
    assert moved_later > 100 and set(T2.NEW_SLOTS) <= seen     # the test had something to see


# ----------------------------------------------------------------------------- the defect found on non-panel symbols

def _stub_bid_then(price):
    """A bid at $0.0001 (the only bid), then a second bid at `price`."""
    rows = [(1000, 0, 0, 1, 100, 100, 1, 10, 0, 0), (2000, 0, 0, price, 100, 100, 1, 11, 0, 0)]
    return {k: np.array([r[j] for r in rows], dtype=DTYPES[k]) for j, k in enumerate(data.CODED_COLUMNS)}


def test_v1_handles_a_best_bid_under_one_cent(vocab):
    for price in (10_000, 500, 1):
        s = _stub_bid_then(price)
        z = T.tokenize(s, vocab)
        assert z["tok"][1, T.S_POFF] >= 0                      # the bid side is not empty: poff is sent
        assert book.streams_equal(book.relabel_ids(s), T.detokenize(z["tok"], z["rawv"], vocab)[1])


# The three tests below failed until 2026-11-19: tokens2 decided "own side empty" from the best price in whole
# cents, so a best bid under one cent (seen on 19 of 231 non-panel symbol-days) lost the stream. Fixed in
# tokens2.py (three lines, decoders only); reproduction: experiments/09b_tokenization_check/README.md.


def test_v2_row_decoder_with_a_best_bid_under_one_cent(vocab):
    s = _stub_bid_then(10_000)                                 # $1.00 against a best bid of $0.0001: a far add
    z = T2.tokenize2(s, mpid_vocab=vocab)
    assert z["tok"][1, T2.S_PCACHE] == T2.LIST_MISS
    assert book.streams_equal(book.relabel_ids(s), T2.detokenize2(z["tok"], z["rawv"], T2.ALL, vocab)[1])


def test_v2_serial_decoder_with_a_best_bid_under_one_cent(vocab):
    for price in (10_000, 500, 1):                             # far, near, and joining the stub quote
        s = _stub_bid_then(price)
        z = T2.tokenize2(s, pcache=False, lcache=False, mpid_vocab=vocab)
        assert book.streams_equal(book.relabel_ids(s), T2.decode_serial(z["tok"], z["rawv"], z["rawbits"], T2.PMOVE, vocab))


def _code_last_message(s, vocab):
    """Encode the last message of a short stream with Stepper2 (variant pcl) and decode it again."""
    t0 = len(s["ts"]) - 1
    model = tiny_model("pcl", vocab)
    z = T2.tokenize2(s, mpid_vocab=vocab)
    rows = np.zeros(1, np.int64)
    stp = _start(model, s, t0, vocab)
    st, buf = ac.new_encoder(4096)

    def choose(slot, r, probs):
        v = int(z["tok"][t0, slot])
        assert v >= 0, f"the stepper wants slot {T2.SLOT_NAMES[slot]}, the tokenizer left it inactive"
        accode.enc_symbol(st, buf, accode.make_cdf(probs[0]), v)
        return [v]

    def choose_raw(col, r, nb):
        accode.enc_raw(st, buf, int(z["rawv"][t0, col]), int(nb[0]))
        return [z["rawv"][t0, col]]

    stp.begin()
    assert not stp.run(rows, choose, choose_raw)[0]
    assert np.array_equal(stp.tok[0], z["tok"][t0]) and np.array_equal(stp.rawv[0], z["rawv"][t0])
    assert not stp.commit(rows)[0], "State2.apply refused the message"
    code = buf[:ac.finish_encoder(st, buf)].copy()
    dst = ac.new_decoder(code)
    stp = _start(model, s, t0, vocab)
    stp.begin()
    dead = stp.run(rows, lambda slot, r, p: [accode.dec_symbol(dst, code, accode.make_cdf(p[0]))],
                   lambda col, r, nb: [accode.dec_raw(dst, code, int(nb[0]))])
    assert not dead[0] and not stp.commit(rows)[0]
    ref = book.relabel_ids(s)
    assert book.streams_equal({k: v[t0:] for k, v in ref.items()}, T.rows_to_stream(stp.strm[:1].copy()))


def test_stepper2_with_a_best_bid_under_one_cent(vocab):
    """Stepper2 decides "own side empty" by the price, as the tokenizer does: an add next to a stub
    bid, and the first ask over a stub bid, are coded and decoded."""
    _code_last_message(_stub_bid_then(500), vocab)             # 5 ticks over the stub bid: an ordinary poff class
    _code_last_message(_stub_bid_then(1), vocab)               # joins the stub bid
    first_ask = _stub_bid_then(10_000)
    first_ask["side"][1], first_ask["price"][1] = 1, 1_999_999_900
    _code_last_message(first_ask, vocab)                       # own side empty, the other side's best under a cent


def test_stepper2_far_add_over_a_best_bid_under_one_cent(vocab):
    """Stepper2 asks for the right slots here too, but `commit` goes through tokens2.State2.apply,
    which refuses the row until tokens2.py is fixed."""
    _code_last_message(_stub_bid_then(10_000), vocab)
