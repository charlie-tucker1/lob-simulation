"""Fast tests of lobzip.nn: the tokenization is lossless and causal, the model is causal, the
one-message-at-a-time path agrees with the whole-window path, an arithmetic-coded round trip is
exact, and generated streams are valid. Models here are tiny and random; everything runs on CPU.
"""
import numpy as np
import pytest
import torch

from lobzip import ac, book, data
from lobzip.nn import accode, api, tokens as T
from lobzip.nn.evaluate import day_nll, group_bits, order0_bits, tables
from lobzip.nn.model import Config, LobModel
from lobzip.nn.prep import TokData
from lobzip.nn.stepper import Stepper

N = 6000


@pytest.fixture(scope="module")
def stream(have_data):                      # skipped when the cached streams under data/ are absent
    """The first N messages of a real symbol-day (a prefix of a stream is a valid stream)."""
    s = data.load_stream("INTC", data.TRAIN_DATES[0])
    return {k: v[:N].copy() for k, v in s.items()}


@pytest.fixture(scope="module")
def vocab():
    return np.array([data.mpid_code("UBSS"), data.mpid_code("GSCO")], np.int64)


@pytest.fixture(scope="module")
def model(vocab):
    torch.manual_seed(1)
    torch.set_num_threads(1)
    m = LobModel(Config(n_ctx=16, d_model=32, n_layer=2, n_head=2, d_head=32, d_feat=4)).eval()
    m.mpid_vocab = vocab
    return m


def test_helpers():
    assert [T.bitlen(v) for v in (0, 1, 2, 3, 4, 255, 256)] == [0, 1, 2, 2, 3, 8, 9]
    codes = [T.lc1(v) for v in range(0, 5000)]
    assert codes[:17] == list(range(1, 18))                    # exact below 16
    assert all(b >= a for a, b in zip(codes, codes[1:]))       # monotone
    assert T.lc1(2**31 - 1) <= 255 and T.lc1(-5) == 1


def test_tokenizer_is_lossless(stream, vocab):
    z = T.tokenize(stream, vocab)
    assert z["tok"].shape == (N, T.N_SLOTS) and (z["tok"].max(0) < np.array(T.VOCAB)).all()
    canon, strm = T.detokenize(z["tok"], z["rawv"], vocab)
    ref = book.relabel_ids(stream)
    assert book.streams_equal(ref, book.decode_canonical(canon, mode="relative"))
    assert book.streams_equal(ref, strm)
    c0 = book.encode_canonical(stream)
    for k in ("dt", "type", "side", "off_same", "off_opp", "sub", "size", "ref_level", "ref_rank"):
        assert np.array_equal(c0[k], canon[k]), k


def test_tokenizer_escapes_are_lossless(vocab):
    """A hand-made stream that hits the escapes: far prices, a sub-cent price, odd and huge
    sizes, an unknown MPID, a deep level, a long queue, an empty book."""
    rows = []                                                  # (type, side, price, size, id, old, mpid)
    oid = 10
    for k in range(80):                                        # 80 bid levels, one order each
        rows.append((0, 0, 500000 - 100 * k, 100, oid, 0, 0)); oid += 1
    for k in range(120):                                       # a queue of 120 at one ask price
        rows.append((0, 1, 600000, 7 + k, oid, 0, 0)); oid += 1
    rows.append((1, 1, 1999999900, 999999, oid, 0, 0x5A5A5A5A)); far = oid; oid += 1   # stub ask, unknown MPID
    rows.append((0, 0, 50, 12345, oid, 0, 0)); sub = oid; oid += 1               # sub-cent bid
    rows.append((2, 0, 0, 0, 10 + 70, 0, 0))                    # delete at level 70 (escape)
    rows.append((3, 1, 0, 3, 90 + 60, 0, 0))                    # partial cancel in the middle of the queue
    rows.append((4, 1, 0, 7, 90, 0, 0))                         # execute the front order fully
    rows.append((5, 1, 600050, 2, 91, 0, 0))                    # C at another price
    rows.append((6, 1, 700000, 250, oid, far, 0)); oid += 1     # replace the stub
    rows.append((2, 0, 0, 0, sub, 0, 0))
    n = len(rows)
    a = np.array(rows, np.int64)
    s = {"ts": 14_400_000_000_000 + np.cumsum(np.arange(n, dtype=np.int64) ** 3 % 7919 * 1000 + (np.arange(n) % 3 == 0)),
         "type": a[:, 0].astype(np.uint8), "side": a[:, 1].astype(np.uint8), "price": a[:, 2],
         "size": a[:, 3].astype(np.int32), "remaining": np.zeros(n, np.int32),
         "printable": np.ones(n, np.uint8), "order_id": a[:, 4], "old_order_id": a[:, 5],
         "mpid": a[:, 6].astype(np.uint32)}
    s["printable"][n - 3] = 0                                   # the C row
    s = book.decode_canonical(book.encode_canonical(s), s["order_id"])   # fills the derivable columns
    z = T.tokenize(s, vocab)
    assert z["tok"][:, T.S_LESC].max() >= 0 and z["tok"][:, T.S_PESC].max() >= 0
    assert z["tok"][:, T.S_MPID].max() == T.MPID_ESC and z["tok"][:, T.S_SIZE].max() >= T.SIZE_ESC0
    assert z["tok"][:, T.S_RESC].max() >= 0 and z["tok"][:, T.S_SUB].max() == 1
    canon, strm = T.detokenize(z["tok"], z["rawv"], vocab)
    assert book.streams_equal(book.relabel_ids(s), strm)
    assert book.streams_equal(book.relabel_ids(s), book.decode_canonical(canon, mode="relative"))


def test_raw_bits_match_the_tokens(stream, vocab):
    """The bits charged for the unmodelled remainders are what a decoder would read."""
    z = T.tokenize(stream, vocab)
    tok = z["tok"]
    tab = T.raw_bits_table()
    time_bits = tab["dt"][tok[:, T.S_DT_OCT]]
    assert np.array_equal(time_bits, z["rawbits"][:, T.G_TIME])
    size_bits = np.where(tok[:, T.S_SIZE] >= 0, tab["size"][np.maximum(tok[:, T.S_SIZE], 0)], 0)
    assert np.array_equal(size_bits, z["rawbits"][:, T.G_SIZE])
    ref_bits = np.maximum(tok[:, T.S_LESC], 0) + np.maximum(tok[:, T.S_RESC], 0)
    assert np.array_equal(ref_bits, z["rawbits"][:, T.G_REF])
    price_bits = np.maximum(tok[:, T.S_PESC], 0) + T.SUB_BITS * (tok[:, T.S_SUB] == 1)
    assert np.array_equal(price_bits, z["rawbits"][:, T.G_PRICE])
    assert (z["rawv"] >= 0).all() and (z["rawv"][:, T.R_DT] < 2.0 ** z["rawbits"][:, T.G_TIME]).all()


def test_tokenizer_is_causal(stream, vocab):
    """Changing the stream after message t changes nothing the tokenizer wrote up to t."""
    t = 3000
    z = T.tokenize(stream, vocab)
    cut = {k: v[:t + 1] for k, v in stream.items()}
    zc = T.tokenize(cut, vocab)
    other = {k: v.copy() for k, v in stream.items()}
    later = np.arange(N) > t
    other["ts"] = other["ts"] + np.cumsum(later * 1234567)             # later messages arrive later
    adds = later & (other["type"] <= 1)
    other["size"] = np.where(adds, other["size"] + 100, other["size"])  # and later adds are bigger
    zo = T.tokenize(other, vocab)
    for k in ("tok", "rawv", "rawbits", "feat", "ctx", "chg"):
        assert np.array_equal(z[k][:t + 1], zc[k]), k
        assert np.array_equal(z[k][:t + 1], zo[k][:t + 1]), k
    assert not np.array_equal(z["tok"][t + 1:], zo["tok"][t + 1:])      # the change was real


def _td(z):
    return TokData([("x", "")], symbols=["x"], parts=[z])


def test_model_is_causal(stream, vocab, model):
    """Codelengths up to message t do not move when every model input after t is replaced."""
    t = 1000
    z = T.tokenize({k: v[:2000] for k, v in stream.items()}, vocab)
    a = day_nll(model, _td(z), 0, amp=False)
    rng = np.random.default_rng(0)
    z2 = {k: v.copy() for k, v in z.items()}
    z2["tok"][t + 1:] = z["tok"][rng.permutation(np.arange(t + 1, 2000))]
    z2["feat"][t + 1:] = rng.integers(0, 200, z2["feat"][t + 1:].shape)
    z2["feat"][t + 1:, T.F_TOD] = 5
    z2["ctx"][t + 1:] = rng.integers(0, 200, z2["ctx"][t + 1:].shape)
    b = day_nll(model, _td(z2), 0, amp=False)
    assert np.allclose(a[:t + 1], b[:t + 1], atol=1e-5)
    assert not np.allclose(a[t + 1:], b[t + 1:], atol=1e-3)
    # the features of message t+1 (the state before it) and its own tokens are inputs of t+1 only
    z3 = {k: v.copy() for k, v in z.items()}
    z3["feat"][t + 1] = 7
    z3["ctx"][t] = 9                      # ctx of message t is used by its own head: must change t, not t-1
    c = day_nll(model, _td(z3), 0, amp=False)
    assert np.allclose(a[:t], c[:t], atol=1e-5)


def test_stepper_matches_windows_and_ac_round_trip(stream, vocab, model):
    """Coding message by message costs what the whole-window evaluation says, and the bytes
    decode to the stream."""
    n, t0 = 400, 137
    z = T.tokenize({k: v[:t0 + n] for k, v in stream.items()}, vocab)
    lo = (t0 // 8) * 8
    batched = day_nll(model, _td(z), 0, lo, None, amp=False)[t0 - lo:]
    prefix = {k: v[:t0] for k, v in stream.items()}

    def start():
        zp = T.tokenize(prefix, vocab)
        state = T.State(vocab)
        assert state.apply(zp["tok"], zp["rawv"], np.zeros((t0, 12), np.int64), np.zeros((t0, 10), np.int64)) < 0
        stp = Stepper(model, [state])
        stp.prime(zp["tok"], zp["ctx"], zp["feat"], t0)
        return stp

    rows = np.zeros(1, np.int64)
    stp = start()
    st, buf = ac.new_encoder(64 * n)
    bits = np.zeros((n, T.N_SLOTS))
    for g in range(t0, t0 + n):
        def choose(s, r, probs):
            v = int(z["tok"][g, s])
            assert v >= 0
            bits[g - t0, s] = -np.log2(probs[0, v])
            accode.enc_symbol(st, buf, accode.make_cdf(probs[0]), v)
            return [v]

        def choose_raw(col, r, nb):
            accode.enc_raw(st, buf, int(z["rawv"][g, col]), int(nb[0]))
            return [z["rawv"][g, col]]

        stp.begin()
        assert np.array_equal(stp.feat[0], z["feat"][g])
        assert not stp.run(rows, choose, choose_raw)[0]
        assert np.array_equal(stp.tok[0], z["tok"][g]) and np.array_equal(stp.ctx[0], z["ctx"][g])
        assert not stp.commit(rows)[0]
        stp.advance()
    size = ac.finish_encoder(st, buf)
    assert np.allclose(bits, batched, atol=2e-3)
    ideal = bits.sum() + z["rawbits"][t0:].sum()
    assert abs(8 * size - ideal) < 0.002 * ideal + 16

    code = buf[:size].copy()
    dst = ac.new_decoder(code)
    stp = start()
    out = np.zeros((n, 10), np.int64)
    for i in range(n):
        stp.begin()
        dead = stp.run(rows, lambda s, r, p: [accode.dec_symbol(dst, code, accode.make_cdf(p[0]))],
                       lambda col, r, nb: [accode.dec_raw(dst, code, int(nb[0]))])
        assert not dead[0] and not stp.commit(rows)[0]
        out[i] = stp.strm[0]
        stp.advance()
    ref = book.relabel_ids({k: v[:t0 + n] for k, v in stream.items()})
    assert book.streams_equal({k: v[t0:] for k, v in ref.items()}, T.rows_to_stream(out))


def test_generate_returns_valid_streams(stream, vocab, model):
    prime = {k: v[:500] for k, v in stream.items()}
    streams, info = api.generate(model, prime, 60, n_parallel=3, seed=4)
    assert len(streams) == 3 and info["messages"] == 180
    ref = book.relabel_ids(prime)
    for s in streams:
        assert len(s["ts"]) == 560 and (np.diff(s["ts"]) >= 0).all()
        assert all(np.array_equal(s[k][:500], ref[k]) for k in ref)
        book.replay(s)                                        # raises if a message does not fit
        z = T.tokenize(s, vocab)                              # and the result tokenizes back
        _, back = T.detokenize(z["tok"], z["rawv"], vocab)
        assert book.streams_equal(s, back)
    again, _ = api.generate(model, prime, 60, n_parallel=3, seed=4)
    assert all(book.streams_equal(a, b) for a, b in zip(streams, again))
    assert not book.streams_equal(streams[0], streams[1])


def test_codelengths_api(stream, vocab, model):
    bits = api.codelengths(model, {k: v[:800] for k, v in stream.items()})
    assert bits.shape == (800, 8) and bits.dtype == np.float32
    assert (bits >= 0).all() and (bits[:, T.G_ID] == 0).all() and bits.sum(1).min() > 0


def test_dynamic_evaluation_is_causal(stream, model):
    """Learning from a chunk only after it is coded: the first chunk costs what the frozen model
    says, later chunks do not, nothing up to the end of the chunk that holds message t moves when
    the stream is changed after it, and the caller's model is left alone."""
    n, chunk, t = 1200, 256, 700
    s = {k: v[:n] for k, v in stream.items()}
    before = {k: v.clone() for k, v in model.state_dict().items()}
    frozen = api.codelengths(model, s)
    a = api.codelengths(model, s, adapt=(chunk, 1e-3))
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert a.shape == (n, 8) and np.array_equal(a[:chunk], frozen[:chunk])
    assert not np.allclose(a[chunk:], frozen[chunk:], atol=1e-4)
    other = {k: v.copy() for k, v in s.items()}
    later = np.arange(n) > t
    other["ts"] = other["ts"] + np.cumsum(later * 1234567)
    other["size"] = np.where(later & (other["type"] <= 1), other["size"] + 100, other["size"])
    b = api.codelengths(model, other, adapt=(chunk, 1e-3))
    assert np.array_equal(a[:t + 1], b[:t + 1])
    assert not np.array_equal(a[t + 1:], b[t + 1:])


def test_order0_and_tables():
    rng = np.random.default_rng(0)
    n = 4000
    tok = np.full((n, T.N_SLOTS), -1, np.int16)
    tok[:, T.S_TYPE] = rng.integers(0, 2, n) * 2               # A or D, one bit each
    tok[:, T.S_DT_OCT] = 0
    b = order0_bits(tok)
    assert abs(b[:, T.S_TYPE].mean() - 1.0) < 0.02             # learns two equally likely types
    assert b[:, T.S_DT_OCT].mean() < 0.1                       # and a constant (learning cost only)
    assert np.isclose(b[0, T.S_TYPE], np.log2(7))              # first symbol: uniform over 7 classes
    g = group_bits(b, np.zeros((n, 8), np.float32))
    tab = tables(g, tok[:, T.S_TYPE], np.zeros(n, bool), np.full(n, 40_000_000_000_000))
    assert tab["all"]["n"] == n and tab["rth"]["n"] == n
    assert abs(tab["all"]["total"] - g.sum() / n) < 1e-3
    assert tab["by_class"]["add"]["n"] + tab["by_class"]["delete"]["n"] == n
