"""Fast tests of token schema v2 (lobzip.nn.tokens2) and of "v1 stays what it was".

v2: every combination of its three switches round-trips through two decoders (the row decoder
and the serial one that must name each slot before it gets it), the new slots do what the module
text says on a hand-made stream, nothing depends on later messages, and a model with every extra
input of experiment 09 is causal. v1: the default model has the parameters of experiment 03, a
fresh tokenization of INTC 2019-12-30 equals the cache, and the phase 2 checkpoint scores a slice
as the stored `nn_frozen` array says, within the tolerance documented in lobzip/nn/README.md.
"""
import numpy as np
import pytest
import torch

from conftest import random_stream
from lobzip import book, data
from lobzip.nn import api, prep, schema, tokens as T, tokens2 as T2
from lobzip.nn.evaluate import day_nll, group_bits, order0_bits
from lobzip.nn.model import Config, LobModel, load_model
from lobzip.nn.prep import TokData

N = 6000
ALL_FLAGS = list(range(8))


@pytest.fixture(scope="module")
def stream(have_data):                      # skipped when the cached streams under data/ are absent
    s = data.load_stream("INTC", data.TRAIN_DATES[0])
    return {k: v[:N].copy() for k, v in s.items()}


@pytest.fixture(scope="module")
def vocab():
    return np.array([data.mpid_code("UBSS"), data.mpid_code("GSCO")], np.int64)


def _both_ways(s, flags, vocab):
    """Tokenize with `flags`, decode with both decoders, compare with the Track B stream."""
    z = T2.from_v1(T.tokenize(s, vocab), flags, vocab)
    ref = book.relabel_ids(s)
    canon, strm = T2.detokenize2(z["tok"], z["rawv"], flags, vocab)
    assert book.streams_equal(ref, strm)
    assert book.streams_equal(ref, book.decode_canonical(canon, mode="relative"))
    assert book.streams_equal(ref, T2.decode_serial(z["tok"], z["rawv"], z["rawbits"], flags, vocab))
    assert (z["tok"].max(0) < np.array(T2.VOCAB)).all() and (z["tok"] >= -1).all()
    return z


def test_schema_tables():
    v1, v2 = schema.get("v1"), schema.get("v2")
    assert v1.vocab == tuple(T.VOCAB) and v1.n_slots == 19 and v2.n_slots == 23
    assert schema.of_width(19) is v1 and schema.of_width(23) is v2
    # v2 keeps every v1 slot, in the same order, with the same classes and group
    assert list(T2.V1_COL) == sorted(T2.V1_COL)
    for s1, c in enumerate(T2.V1_COL):
        assert T2.SLOT_NAMES[c] == T.SLOT_NAMES[s1] and T2.VOCAB[c] == T.VOCAB[s1] and T2.SLOT_GROUP[c] == T.SLOT_GROUP[s1]
    assert [T2.SLOT_NAMES[c] for c in T2.NEW_SLOTS] == ["lcache", "pmove", "pcache", "pcents"]
    assert [T2.variant_name(T2.variant_flags(n)) for n in ("p", "c", "l", "pc", "pcl", "v1slots")] == ["p", "c", "l", "pc", "pcl", "v1slots"]


def test_no_switch_is_v1_in_other_columns(stream, vocab):
    z1 = T.tokenize(stream, vocab)
    z = T2.from_v1(z1, 0, vocab)
    assert np.array_equal(z["tok"][:, T2.V1_COL], z1["tok"])
    assert (z["tok"][:, list(T2.NEW_SLOTS)] == -1).all()
    assert np.array_equal(z["rawv"], z1["rawv"]) and np.array_equal(z["rawbits"], z1["rawbits"])
    assert z["feat"] is z1["feat"] and z["ctx"] is z1["ctx"]          # the features are v1's, not copies


@pytest.mark.parametrize("flags", ALL_FLAGS)
def test_round_trip_real_prefix(stream, vocab, flags):
    _both_ways(stream, flags, vocab)


@pytest.mark.parametrize("seed", [3, 4])
def test_round_trip_random_streams(vocab, seed):
    """Random streams with stub quotes, prices under a cent, long queues and emptied sides."""
    s, _ = random_stream(5000, seed)
    for flags in ALL_FLAGS:
        z = _both_ways(s, flags, vocab)
    assert (z["tok"][:, T2.S_PMOVE] >= 0).sum() > 100 and (z["tok"][:, T2.S_PCACHE] >= 0).sum() > 20


def _hand_made():
    """80 bid levels and a queue of asks, then messages that hit each new slot. Returns the stream
    and the row of each interesting message."""
    rows, mark = [], {}                                        # (type, side, price, size, id, old)
    oid = 10
    for k in range(80):                                        # bids at 50.00, 49.99, ...: ids 10..89
        rows.append((0, 0, 500000 - 100 * k, 100, oid, 0)); oid += 1
    for k in range(20):                                        # 20 asks at 50.05 (so that the bids are
        rows.append((0, 1, 500500, 100, oid, 0)); oid += 1     # no longer among the 16 newest orders)
    mark["far_miss"] = len(rows); rows.append((0, 0, 123400, 100, oid, 0)); far1 = oid; oid += 1    # bid at 12.34
    mark["far_hit"] = len(rows); rows.append((0, 0, 123400, 200, oid, 0)); oid += 1                  # the same price again
    mark["sub_cent"] = len(rows); rows.append((0, 0, 37, 100, oid, 0)); oid += 1                     # 0.0037: tick 0
    mark["deep_hit"] = len(rows); rows.append((2, 0, 0, 0, 10 + 75, 0))                              # level 75: on the list
    mark["deep_miss"] = len(rows); rows.append((2, 0, 0, 0, 10 + 64, 0))                             # level 64: pushed out
    mark["move_small"] = len(rows); rows.append((6, 0, 123700, 100, oid, far1)); u1 = oid; oid += 1  # +3 ticks
    mark["move_far_up"] = len(rows); rows.append((6, 0, 223700, 100, oid, u1)); u2 = oid; oid += 1   # +1000 ticks
    mark["move_far_down"] = len(rows); rows.append((6, 0, 216700, 50, oid, u2)); oid += 1            # -70 ticks
    a = np.array(rows, np.int64)
    n = len(rows)
    s = {"ts": 14_400_000_000_000 + np.arange(n, dtype=np.int64) * 1_000_003,
         "type": a[:, 0].astype(np.uint8), "side": a[:, 1].astype(np.uint8), "price": a[:, 2].copy(),
         "size": a[:, 3].astype(np.int32), "remaining": a[:, 3].astype(np.int32),
         "printable": np.ones(n, np.uint8), "order_id": a[:, 4].copy(), "old_order_id": a[:, 5].copy(),
         "mpid": np.zeros(n, np.uint32)}
    live = {}                                                  # a delete carries the order's price and shares
    for i in range(n):
        t = s["type"][i]
        if t <= 1:
            live[s["order_id"][i]] = (s["price"][i], s["size"][i])
        elif t == 2:
            s["price"][i], s["size"][i] = live.pop(s["order_id"][i])
            s["remaining"][i] = 0
        else:
            live.pop(s["old_order_id"][i])
            live[s["order_id"][i]] = (s["price"][i], s["size"][i])
    return s, mark


def test_new_slots_on_a_hand_made_stream(vocab):
    s, mark = _hand_made()
    z = _both_ways(s, T2.ALL, vocab)
    tok = z["tok"]
    name = {n: T2.SLOT_NAMES.index(n) for n in T2.SLOT_NAMES}
    m = mark["far_miss"]                                       # 12.34 against a best bid of 50.00: 37 dollars + 1 short
    assert tok[m, name["poff"]] == T.POFF_POS and tok[m, name["pcache"]] == T2.LIST_MISS
    assert tok[m, name["pcents"]] == 34 and T._get_oct(tok, z["rawv"], m, name["pesc"], T.R_PESC) == (50 - 12) - 2
    m = mark["far_hit"]
    assert tok[m, name["pcache"]] == 0 and tok[m, name["pesc"]] == -1 and tok[m, name["pcents"]] == -1
    assert z["rawbits"][m, T.G_PRICE] == 0
    m = mark["sub_cent"]                                       # tick 0 with a sub-cent part: a miss, cents 0
    assert tok[m, name["pcache"]] == T2.LIST_MISS and tok[m, name["pcents"]] == 0 and tok[m, name["sub"]] == 1
    m = mark["deep_hit"]                                       # the list holds 0 (sub-cent), 1234 and the 14 last levels
    assert tok[m, name["level"]] == T.LEVEL_ESC and 0 <= tok[m, name["lcache"]] < T2.LIST_MISS and tok[m, name["lesc"]] == -1
    assert z["rawbits"][m, T.G_REF] == 0
    m = mark["deep_miss"]
    assert tok[m, name["lcache"]] == T2.LIST_MISS and tok[m, name["lesc"]] >= 0
    m = mark["move_small"]
    assert tok[m, name["pmove"]] == T2.MOVE_MAX + 3 and tok[m, name["poff"]] == -1 and tok[m, name["pesc"]] == -1
    m = mark["move_far_up"]
    assert tok[m, name["pmove"]] == T2.PMOVE_POS and T._get_oct(tok, z["rawv"], m, name["pesc"], T.R_PESC) == 1000 - 65
    m = mark["move_far_down"]
    assert tok[m, name["pmove"]] == T2.PMOVE_NEG and T._get_oct(tok, z["rawv"], m, name["pesc"], T.R_PESC) == 70 - 65
    # with only pmove on there are no lists and no list slots
    zp = _both_ways(s, T2.PMOVE, vocab)
    assert (zp["tok"][:, [name["lcache"], name["pcache"], name["pcents"]]] == -1).all()
    # refx: the referenced order's distance from the best as a poff class, its shares as a size class
    m = mark["deep_hit"]
    assert z["refx"][m, 0] == 75 - T.POFF_LO and z["refx"][m, 1] == 99 and (z["refx"][:100] == -1).all()


def test_decoder_refuses_a_second_spelling(vocab):
    """A price that is on the list must come by its rank: the same message written as a miss is
    not accepted, so a stream has one token sequence only."""
    s, mark = _hand_made()
    upto = mark["far_hit"] + 1
    s = {k: v[:upto] for k, v in s.items()}
    z = T2.tokenize2(s, mpid_vocab=vocab)
    tok, rawv = z["tok"].copy(), z["rawv"].copy()
    hit, miss = mark["far_hit"], mark["far_miss"]
    for c in (T2.S_PCACHE, T2.S_PESC, T2.S_PCENTS):            # spell the hit like the miss before it
        tok[hit, c] = tok[miss, c]
    rawv[hit, T.R_PESC] = rawv[miss, T.R_PESC]
    n = len(tok)
    state = T2.State2(T2.ALL, vocab)
    assert state.apply(tok, rawv, np.zeros((n, 12), np.int64), np.zeros((n, 10), np.int64)) == hit
    assert state.price_list(0)[0] == 1234                      # the list as it was before the refused row
    state = T2.State2(T2.ALL, vocab)
    assert state.apply(z["tok"], z["rawv"], np.zeros((n, 12), np.int64), np.zeros((n, 10), np.int64)) == -1


def test_tokenizer_v2_is_causal(stream, vocab):
    """Changing the stream after message t changes nothing v2 wrote up to t (lists included)."""
    t = 3000
    z = T2.tokenize2(stream, mpid_vocab=vocab)
    zc = T2.tokenize2({k: v[:t + 1] for k, v in stream.items()}, mpid_vocab=vocab)
    other = {k: v.copy() for k, v in stream.items()}
    later = np.arange(N) > t
    other["ts"] = other["ts"] + np.cumsum(later * 1234567)
    adds = later & (other["type"] <= 1)
    other["size"] = np.where(adds, other["size"] + 100, other["size"])
    other["price"] = np.where(adds, other["price"] + 100 * (1 - 2 * other["side"].astype(np.int64)) * -7, other["price"])
    zo = T2.tokenize2(other, mpid_vocab=vocab)
    for k in ("tok", "rawv", "rawbits", "refx", "feat", "ctx"):
        assert np.array_equal(z[k][:t + 1], zc[k]), k
        assert np.array_equal(z[k][:t + 1], zo[k][:t + 1]), k
    assert not np.array_equal(z["tok"][t + 1:], zo["tok"][t + 1:])


def test_raw_bits_and_order0_on_v2(stream, vocab):
    z = T2.tokenize2(stream, mpid_vocab=vocab)
    tok = z["tok"]
    price_bits = np.maximum(tok[:, T2.S_PESC], 0) + T.SUB_BITS * (tok[:, T2.S_SUB] == 1)
    assert np.array_equal(price_bits, z["rawbits"][:, T.G_PRICE])
    ref_bits = np.maximum(tok[:, T2.S_LESC], 0) + np.maximum(tok[:, T2.S_RESC], 0)
    assert np.array_equal(ref_bits, z["rawbits"][:, T.G_REF])
    o = order0_bits(tok)
    assert o.shape == (N, 23) and (o[tok < 0] == 0).all() and (o[tok >= 0] > 0).all()
    assert group_bits(o, z["rawbits"]).shape == (N, 8)
    assert np.isclose(group_bits(o, z["rawbits"]).sum(), o.sum() + z["rawbits"].sum(), rtol=1e-6)


def _extras(z, rng):
    n = len(z["tok"])
    z = dict(z)
    z["clock"] = rng.integers(0, 200, (n, 5)).astype(np.uint8)
    z["pos"] = np.cumsum(rng.random(n) * 0.01)
    return z


@pytest.mark.parametrize("pos", ["index", "time"])
def test_v2_model_with_every_extra_is_causal(stream, vocab, pos):
    """Codelengths up to message t do not move when every input after t is replaced, for a v2
    model that also takes the exact reference facts, clock features and rotary positions."""
    torch.manual_seed(2)
    torch.set_num_threads(1)
    model = LobModel(Config(n_ctx=16, d_model=32, n_layer=2, n_head=2, d_head=32, d_feat=4, schema="v2",
                            variant="pcl", ref_exact=True, n_clock=5, pos=pos)).eval()
    t = 1000
    rng = np.random.default_rng(0)
    z = _extras(T2.tokenize2({k: v[:2000] for k, v in stream.items()}, mpid_vocab=vocab), rng)
    td = lambda zz: TokData([("x", "")], symbols=["x"], parts=[zz], extra=("refx", "clock", "pos"))
    a = day_nll(model, td(z), 0, amp=False)
    assert a.shape == (2000, 23)
    z2 = {k: v.copy() for k, v in z.items()}
    z2["tok"][t + 1:] = z["tok"][rng.permutation(np.arange(t + 1, 2000))]
    z2["feat"][t + 1:] = rng.integers(0, 200, z2["feat"][t + 1:].shape)
    z2["feat"][t + 1:, T.F_TOD] = 5
    z2["ctx"][t + 1:] = rng.integers(0, 200, z2["ctx"][t + 1:].shape)
    z2["refx"][t + 1:] = rng.integers(-1, 200, z2["refx"][t + 1:].shape)
    z2["clock"][t + 1:] = rng.integers(0, 200, z2["clock"][t + 1:].shape)
    z2["pos"][t + 1:] += 5.0
    b = day_nll(model, td(z2), 0, amp=False)
    assert np.allclose(a[:t + 1], b[:t + 1], atol=1e-5)
    assert not np.allclose(a[t + 1:], b[t + 1:], atol=1e-3)
    # what belongs to message t+1 (its tokens, the state before it, its own position) is no input of t
    z3 = {k: v.copy() for k, v in z.items()}
    z3["clock"][t + 1] = 7
    z3["pos"][t] += 1.0            # the time of message t: an input from t+1 on
    z3["refx"][t + 1] = 3
    c = day_nll(model, td(z3), 0, amp=False)
    assert np.allclose(a[:t + 1], c[:t + 1], atol=1e-5)
    # each extra input is really used
    for key, row in (("clock", t), ("refx", t), ("pos", t - 1)):
        z4 = {k: v.copy() for k, v in z.items()}
        z4[key][row] = z4[key][row] + 3
        d = day_nll(model, td(z4), 0, amp=False)
        if key == "pos" and pos == "index":
            assert np.array_equal(a, d)                       # not an input of this model
        else:
            assert not np.allclose(a[t:t + 16], d[t:t + 16], atol=1e-6), key


def test_api_codelengths_on_v2(stream, vocab):
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = LobModel(Config(n_ctx=16, d_model=32, n_layer=2, n_head=2, d_head=32, d_feat=4, schema="v2",
                            variant="p", ref_exact=True)).eval()
    model.mpid_vocab = vocab
    s = {k: v[:1500] for k, v in stream.items()}
    bits, slots = api.codelengths(model, s, return_slots=True)
    assert bits.shape == (1500, 8) and slots.shape == (1500, 23)
    assert (slots[:, [T2.S_LCACHE, T2.S_PCACHE, T2.S_PCENTS]] == 0).all()          # variant "p": never active
    cut = api.codelengths(model, {k: v[:1001] for k, v in s.items()})
    assert np.allclose(bits[:1001], cut, atol=1e-4)
    with pytest.raises(NotImplementedError):
        api.generate(model, {k: v[:300] for k, v in s.items()}, 5)


# ----------------------------------------------------------------------------- v1 is what it was

S_MODEL = dict(n_ctx=128, d_model=128, n_layer=4, n_head=4, d_head=128, d_feat=4)


def test_default_model_is_the_model_of_experiment_03():
    torch.manual_seed(0)
    m = LobModel(Config(**S_MODEL))
    assert m.cfg.schema == "v1" and m.n_params() == 1_955_309          # the count in experiments/03_neural
    names = list(m.state_dict())
    assert names[:3] == ["h_slot", "msg_emb.weight", "pos.weight"] and "fc.weight" not in names
    assert m.msg_emb.weight.shape[0] == sum(v + 1 for v in T.VOCAB) and m.out.weight.shape[0] == sum(T.VOCAB)
    m2 = LobModel(Config(schema="v2", **S_MODEL))
    assert m2.out.weight.shape[0] == sum(T2.VOCAB) and m2.h_slot.shape[0] == 23


@pytest.fixture(scope="module")
def have_v1_cache(have_data):
    if not (prep.CACHE / "INTC" / data.VAL_DATE / "tok.npy").exists():
        pytest.skip("the v1 token cache of INTC 2019-12-30 is missing")
    return True


def test_v1_tokens_of_intc_validation_day_equal_the_cache(have_v1_cache):
    z = T.tokenize(data.load_stream("INTC", data.VAL_DATE))
    cached = prep.load_tokens("INTC", data.VAL_DATE)
    for k in ("tok", "feat", "ctx", "chg"):
        assert np.array_equal(cached[k], z[k]), k
    assert np.array_equal(cached["rawbits"], z["rawbits"].astype(np.uint8))
    assert cached["tok"].shape == (749_489, 19)


def test_phase2_checkpoint_scores_as_the_stored_array(have_v1_cache):
    """S_all_4x on the first 4,096 messages of INTC 2019-12-30, on CPU, against the stored
    nn_frozen rows (computed on the GPU). Tolerance as documented in lobzip/nn/README.md: at most
    0.025 bit in one message's group, 0.0003 bpm in the mean."""
    ckpt = data.DATA_DIR / "models" / "03_neural" / "S_all_4x.pt"
    stored = data.DATA_DIR / "codelengths" / "nn_frozen" / "INTC" / f"{data.VAL_DATE}.npy"
    if not (ckpt.exists() and stored.exists()):
        pytest.skip("the phase 2 checkpoint or its stored codelengths are missing")
    torch.set_num_threads(4)
    model = load_model(ckpt, "cpu")
    assert model.cfg.schema == "v1" and model.n_params() == 1_955_309
    n = 4096
    z = prep.load_tokens("INTC", data.VAL_DATE)
    part = {k: np.asarray(z[k][:n]) for k in ("tok", "feat", "ctx")}
    nll = day_nll(model, TokData([("x", "")], symbols=["x"], parts=[part]), 0, amp=False)
    bits = group_bits(nll, np.asarray(z["rawbits"][:n]))
    want = np.load(stored, mmap_mode="r")[:n]
    assert np.abs(bits - want).max() < 0.025
    assert abs(float((bits - want).sum()) / n) < 0.0003
