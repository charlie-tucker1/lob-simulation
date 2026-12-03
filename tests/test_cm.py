"""lobzip.cm: the context-mixing codec decodes exactly what it encoded, from the bytes alone,
in every configuration whose codelength the experiment reports; and its generator only emits
messages the book accepts."""
import numpy as np
import pytest

from conftest import random_stream
from lobzip import book, cm, data
from lobzip.cm import gen

SMALL = {"tbits": 16}                    # a 4 MB table keeps these tests fast


def _target(stream, track):
    return stream if track == "A" else book.relabel_ids(stream)


@pytest.mark.parametrize("track", ["A", "B"])
@pytest.mark.parametrize("seed", [30, 31])
def test_roundtrip_on_random_streams(seed, track):
    stream, _ = random_stream(5000, seed)
    blob = cm.compress(stream, track, params=SMALL)
    out = cm.decompress(blob, track, params=SMALL)
    assert book.first_difference(_target(stream, track), out) is None
    assert len(blob) < len(data.packed_bytes(stream)) / 2


def test_default_parameters_roundtrip_and_empty_stream():
    stream, _ = random_stream(1500, 32)
    assert book.first_difference(book.relabel_ids(stream), cm.decompress(cm.compress(stream))) is None
    empty = {k: v[:0] for k, v in stream.items()}
    blob = cm.compress(empty, params=SMALL)
    assert len(blob) <= cm.HEADER + 2
    assert len(cm.decompress(blob, params=SMALL)["ts"]) == 0


@pytest.mark.parametrize("params", [{"ladder": 0}, {"ladder": 1}, {"ladder": 2}, {"ladder": 3}, {"ladder": 4},
                                    {"ladder": 5}, {"napm": 0, "nsel": 1}, {"nsel": 1}, {"napm": 0},
                                    {"nomix": 1}, {"single": {0: 3}}, {"mant": 0}, {"ptr": 0, "hits": 0}])
def test_every_ablation_is_a_real_codec(params):
    """The ladder and ablation tables are ideal codelengths; this shows each of those models is
    causal, because its decoder gets the stream back."""
    stream, _ = random_stream(2500, 33)
    p = dict(SMALL, **params)
    out = cm.decompress(cm.compress(stream, "B", params=p), "B", params=p)
    assert book.first_difference(book.relabel_ids(stream), out) is None


def test_codelengths_add_up_to_the_file():
    stream, _ = random_stream(4000, 34)
    n = len(stream["ts"])
    blob, info = cm.compress(stream, "A", params=SMALL, return_info=True)
    bits, _ = cm.codelengths(stream, "A", params=SMALL)
    assert bits.shape == (n, 8) and bits.dtype == np.float32
    assert np.array_equal(bits, info["bits"])                       # counting = encoding
    assert abs(bits.sum() / 8 - (len(blob) - cm.HEADER)) < 3        # ideal vs real bytes
    assert bits[:, 7].sum() > 0                                      # Track A pays for ids
    bits_b, _ = cm.codelengths(stream, "B", params=SMALL)
    assert bits_b[:, 7].sum() == 0


def test_primed_roundtrip_needs_the_same_state():
    a, _ = random_stream(4000, 35)
    b_, _ = random_stream(3000, 36)
    state = cm.prime([a], "B", params=SMALL)
    before = state.T.copy()
    blob = cm.compress(b_, "B", primed_state=state)
    assert np.array_equal(before, state.T)                           # compress does not change it
    out = cm.decompress(blob, "B", primed_state=state)
    assert book.first_difference(book.relabel_ids(b_), out) is None
    with pytest.raises(ValueError):
        cm.decompress(blob, "B", params=SMALL)                       # cold decoder: wrong model


def test_saved_state_decodes(tmp_path):
    a, _ = random_stream(3000, 37)
    b_, _ = random_stream(2000, 38)
    state = cm.prime([a], "B", params=SMALL)
    blob = cm.compress(b_, "B", primed_state=state)
    cm.save_state(state, tmp_path / "s.npz")
    out = cm.decompress(blob, "B", primed_state=cm.load_state(tmp_path / "s.npz"))
    assert book.first_difference(book.relabel_ids(b_), out) is None


def test_damage_is_detected():
    stream, _ = random_stream(3000, 39)
    blob = cm.compress(stream, "B", params=SMALL)
    for pos in (cm.HEADER + 5, len(blob) // 2, len(blob) - 3):
        bad = bytearray(blob)
        bad[pos] ^= 0x10
        with pytest.raises(ValueError):
            cm.decompress(bytes(bad), "B", params=SMALL)
    with pytest.raises(ValueError):
        cm.decompress(blob[:len(blob) // 2], "B", params=SMALL)      # truncated
    with pytest.raises(ValueError):
        cm.decompress(blob, "A", params=SMALL)                       # other track
    with pytest.raises(ValueError):
        cm.decompress(b"XX" + blob[2:], "B", params=SMALL)


def test_real_day_roundtrip(have_data):
    stream = data.load_stream("SIRI", "2019-12-30")
    blob = cm.compress(stream, "B")
    assert book.first_difference(book.relabel_ids(stream), cm.decompress(blob, "B")) is None
    assert 8 * len(blob) / len(stream["ts"]) < 28.5                  # measured: 28.05 bits per message


def test_generator_emits_messages_the_book_accepts():
    stream, _ = random_stream(4000, 40)
    hist = {k: v[:3000] for k, v in book.relabel_ids(stream).items()}
    state = gen.state_at(stream, 3000, params=SMALL)
    sample, info = gen.generate(state, 3000, seed=1)
    check = gen.validate(hist, sample)
    assert check["replay_error"] is None
    assert check["derivable_disagreements"] == 0
    assert check["time_going_backwards"] == 0 and check["nonpositive_price_or_size"] == 0
    assert 0 <= info["clamped"] <= 3000
    again, _ = gen.generate(state, 3000, seed=1)                     # the state was not changed
    assert book.first_difference(sample, again) is None
    other, _ = gen.generate(state, 3000, seed=2)
    assert book.first_difference(sample, other) is not None
    before = state.T.copy()
    learning, _ = gen.generate(state, 3000, seed=1, adapt=True)      # the literal decoder: it keeps learning
    assert gen.validate(hist, learning)["replay_error"] is None
    assert np.array_equal(before, state.T)                           # ... on its own copy of the tables
    limited, info = gen.generate(state, 1500, seed=1, max_gap_ns=10**9)
    gaps = np.diff(np.concatenate([[hist["ts"][-1]], limited["ts"]]))
    assert gaps.max() <= 10**9 and gen.validate(hist, limited)["replay_error"] is None


def test_generator_from_an_empty_book_and_continuations():
    sample, info = gen.generate(cm.new_state(SMALL), 2000, seed=5)
    check = gen.validate(None, sample)
    assert check["replay_error"] is None and check["derivable_disagreements"] == 0
    stream, _ = random_stream(2500, 41)
    outs, base = gen.continuations(stream, 2000, M=3, n_messages=400, seed=7, params=SMALL)
    assert len(outs) == 3 and all(len(o["ts"]) == 400 for o in outs)
    assert book.first_difference(outs[0], outs[1]) is not None
    hist = {k: v[:2000] for k, v in book.relabel_ids(stream).items()}
    for o in outs:
        assert gen.validate(hist, o)["replay_error"] is None
    snap = gen.snapshot(base)
    gen.generate(base, 100, seed=1, inplace=True)                    # moves `base` forward
    assert not np.array_equal(base.Z, snap.Z)
    gen.restore(base, snap)
    assert np.array_equal(base.Z, snap.Z) and np.array_equal(base.b, snap.b)
