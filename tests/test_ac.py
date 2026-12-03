"""Arithmetic coder: exact round trips and size against the ideal sum of -log2 p."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as hst

from lobzip import ac
from lobzip._jit import alloc

SLACK_BYTES = 3            # the "constant few bytes" allowed on top of 0.1 percent


def roundtrip(bits, probs):
    bits = np.asarray(bits, np.uint8)
    probs = np.asarray(probs, np.int64)
    code = ac.encode_bits(bits, probs)
    assert np.array_equal(ac.decode_bits(code, probs), bits)
    return len(code), ac.ideal_bits(bits, probs) / 8


def check_size(nbytes, ideal_bytes):
    assert nbytes <= ideal_bytes * 1.001 + SLACK_BYTES
    assert nbytes >= ideal_bytes - 0.001      # the code never beats the ideal


@pytest.mark.parametrize("p_true", [0.5, 0.2, 0.01, 0.0005, 0.97])
def test_random_bits_known_probability(p_true):
    rng = np.random.default_rng(0)
    n = 400_000
    bits = rng.random(n) < p_true
    probs = np.full(n, round(p_true * ac.PROB_ONE))
    check_size(*roundtrip(bits, probs))


def test_random_bits_random_probabilities():
    rng = np.random.default_rng(1)
    n = 500_000
    probs = rng.integers(1, ac.PROB_ONE, n)                 # any 16-bit probability
    bits = rng.random(n) < probs / ac.PROB_ONE              # bits really drawn from them
    check_size(*roundtrip(bits, probs))
    bits = rng.random(n) < 0.5                              # bits that ignore the model
    check_size(*roundtrip(bits, probs))


def test_twelve_bit_probabilities():
    rng = np.random.default_rng(2)
    n = 300_000
    p12 = rng.integers(1, 4096, n)
    bits = rng.random(n) < p12 / 4096
    check_size(*roundtrip(bits, p12 << 4))


@pytest.mark.parametrize("pattern", ["zeros", "ones", "alternating"])
@pytest.mark.parametrize("p", [1, 2, 32768, 65534, 65535])
def test_adversarial_patterns_at_the_clamps(pattern, p):
    n = 200_000
    bits = {"zeros": np.zeros(n, np.uint8), "ones": np.ones(n, np.uint8),
            "alternating": (np.arange(n) & 1).astype(np.uint8)}[pattern]
    check_size(*roundtrip(bits, np.full(n, p)))


def test_out_of_range_probabilities_are_clamped():
    bits = np.array([0, 1, 1, 0, 1] * 1000, np.uint8)
    probs = np.array([0, 70_000, -5, 65_536, 1 << 40] * 1000, np.int64)
    roundtrip(bits, probs)
    assert ac.cost_bits(1, 0) == ac.cost_bits(1, 1) == 16.0


def test_empty_and_tiny_inputs():
    assert ac.encode_bits([], []) == b""
    assert len(ac.decode_bits(b"", [])) == 0
    for bits in ([0], [1], [1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 1]):
        for p in (1, 32768, 65535):
            roundtrip(bits, [p] * len(bits))


def test_ten_million_bits():
    rng = np.random.default_rng(3)
    n = 10_000_000
    probs = np.where(rng.random(n) < 0.5, 3000, 60_000)
    bits = rng.random(n) < probs / ac.PROB_ONE
    nbytes, ideal = roundtrip(bits, probs)
    check_size(nbytes, ideal)
    assert nbytes - ideal < 2.5                              # measured: under one byte


def test_too_small_buffer_is_reported():
    st, buf = ac.new_encoder(4)
    bits = np.ones(1000, np.uint8)
    n = ac._encode_bits(bits, np.full(1000, 32768, np.int64), st, buf)
    assert n < 0 and -n >= 125


@settings(max_examples=150, deadline=None)
@given(hst.lists(hst.tuples(hst.integers(0, 1), hst.integers(1, 65535)), max_size=300))
def test_roundtrip_property(pairs):
    bits = [b for b, _ in pairs]
    probs = [p for _, p in pairs]
    nbytes, ideal = roundtrip(bits, probs)
    assert ideal - 0.001 <= nbytes <= ideal + SLACK_BYTES


# ----------------------------------------------------------------------------- adaptive models

@alloc
def _adaptive_roundtrip(bits, ctx, kind, param):
    """Code bits with one adaptive cell per context, decode them, return (bytes, errors)."""
    st, buf = ac.new_encoder(2 * len(bits) + 64)
    probs = ac.new_probs(256)
    cells = ac.new_counted(256)
    for i in range(len(bits)):
        if kind == 0:
            ac.abit_encode(st, buf, probs, ctx[i], bits[i], param)
        else:
            ac.cbit_encode(st, buf, cells, ctx[i], bits[i], param)
    n = ac.finish_encoder(st, buf)
    code = buf[:n].copy()
    ds = ac.new_decoder(code)
    probs = ac.new_probs(256)
    cells = ac.new_counted(256)
    errors = 0
    for i in range(len(bits)):
        if kind == 0:
            bit = ac.abit_decode(ds, code, probs, ctx[i], param)
        else:
            bit = ac.cbit_decode(ds, code, cells, ctx[i], param)
        errors += bit != bits[i]
    return n, errors


def entropy_bits(p):
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


@pytest.mark.parametrize("kind,param,tolerance", [(0, 4, 1.10), (0, 7, 1.02), (1, 30, 1.05), (1, 1023, 1.01)])
def test_adaptive_bits_roundtrip_and_learn(kind, param, tolerance):
    rng = np.random.default_rng(4)
    n = 400_000
    ctx = rng.integers(0, 4, n)
    p_of_ctx = np.array([0.02, 0.3, 0.5, 0.95])
    bits = (rng.random(n) < p_of_ctx[ctx]).astype(np.uint8)
    nbytes, errors = _adaptive_roundtrip(bits, ctx, kind, param)
    assert errors == 0
    ideal = entropy_bits(p_of_ctx).mean() * n / 8
    assert ideal * 0.99 < nbytes < ideal * tolerance


@alloc
def _symbol_roundtrip(vals, kind, nbits, limit):
    st, buf = ac.new_encoder(16 * len(vals) + 64)
    cells = ac.new_counted(max(ac.UINT_CELLS, 1 << nbits))
    for i in range(len(vals)):
        if kind == 0:
            ac.tree_encode(st, buf, cells, 0, nbits, vals[i], limit)
        else:
            ac.uint_encode(st, buf, cells, 0, vals[i], limit)
    n = ac.finish_encoder(st, buf)
    code = buf[:n].copy()
    ds = ac.new_decoder(code)
    cells = ac.new_counted(max(ac.UINT_CELLS, 1 << nbits))
    errors = 0
    for i in range(len(vals)):
        if kind == 0:
            v = ac.tree_decode(ds, code, cells, 0, nbits, limit)
        else:
            v = ac.uint_decode(ds, code, cells, 0, limit)
        errors += v != vals[i]
    return n, errors


def empirical_entropy_bytes(vals):
    _, counts = np.unique(vals, return_counts=True)
    p = counts / len(vals)
    return -(p * np.log2(p)).sum() * len(vals) / 8


def test_tree_coder():
    rng = np.random.default_rng(5)
    vals = rng.choice(7, size=300_000, p=[0.6, 0.2, 0.1, 0.05, 0.03, 0.015, 0.005]).astype(np.int64)
    nbytes, errors = _symbol_roundtrip(vals, 0, 3, 1023)
    assert errors == 0
    assert nbytes < empirical_entropy_bytes(vals) * 1.01
    every = np.arange(256, dtype=np.int64).repeat(3)
    assert _symbol_roundtrip(every, 0, 8, 255)[1] == 0


def test_uint_coder_roundtrip_all_magnitudes():
    rng = np.random.default_rng(6)
    edge = np.array([0, 1, 2, 3, 126, 127, 128, 255, 256, 2**31, 2**40 + 12345, 2**62 - 2], np.int64)
    wide = (rng.integers(0, 2**62 - 1, 5000) >> rng.integers(0, 62, 5000)).astype(np.int64)
    vals = np.concatenate([edge, wide, edge])
    assert _symbol_roundtrip(vals, 1, 6, 255)[1] == 0


def test_uint_coder_learns_exact_small_values_and_bucket_shapes():
    rng = np.random.default_rng(7)
    sizes = rng.choice([100, 100, 100, 200, 300, 1, 50, 500, 1000, 37], size=300_000).astype(np.int64)
    nbytes, errors = _symbol_roundtrip(sizes, 1, 6, 1023)
    assert errors == 0
    assert nbytes < empirical_entropy_bytes(sizes) * 1.01
    geo = rng.geometric(0.01, size=300_000).astype(np.int64)
    nbytes, errors = _symbol_roundtrip(geo, 1, 6, 1023)
    assert errors == 0
    h = entropy_bits(0.01) / 0.01 * len(geo) / 8          # entropy of a geometric(0.01) draw
    assert nbytes < h * 1.01


@settings(max_examples=200, deadline=None)
@given(hst.integers(-2**62, 2**62 - 1))
def test_zigzag(v):
    u = ac.zigzag(np.int64(v))
    assert u >= 0
    assert ac.unzigzag(u) == v
