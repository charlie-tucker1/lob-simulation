# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""EXPLORATORY (2026-12-01): the flow-matching test. lobfid.fm (codec, classes, flow loss, Euler sampler) and
lobfid.fm_rollout.rollout_batch_exact, which must write what lobfid.rollouts.rollout_batch writes when both are
driven by the same scripted messages."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

torch = pytest.importorskip("torch")

from lobfid.fm import Codec, FlowLOB, fit_codec, flow_matching_loss, message_states, sample_messages
from lobfid.fm_rollout import rollout_batch_exact
from lobfid.rollouts import rollout_batch
from lobfid.tokenizer import decode, encode, fit_bins, reference_price

from conftest import TICK, book_levels, books, make_book, train_frames

K = 15
LOTS = (100, 200, 300, 400, 500)


# ---------- codec ----------

@given(st.lists(st.tuples(st.integers(-14, 14), st.integers(1, 24000), st.integers(0, 10**5)), min_size=1, max_size=20),
       st.floats(0.1, 0.9), st.sampled_from([1.0, 0.5]))
def test_dequantized_values_floor_back_to_the_integers_they_came_from(rows, u, width):
    codec = Codec(K, mean=(1.3, 5.4, 12.0), std=(2.3, 1.4, 3.9), size_max=24000, dt_max=10**10, offset_dequant=width)
    v = torch.tensor(rows, dtype=torch.int64)
    back, clips = codec.from_cont(codec.to_cont(v, torch.full(v.shape, u)), torch.zeros_like(v))
    assert torch.equal(back, v)
    assert sum(clips.values()) == 0


@given(st.integers(10**5, 7 * 10**9), st.floats(0.0, 0.999))
def test_a_large_gap_comes_back_within_single_precision(dt, u):
    """The flow target is a float32 in log space, so a gap of seconds is recovered to a relative 1e-4, not to the nanosecond."""
    codec = Codec(K, mean=(1.3, 5.4, 12.0), std=(2.3, 1.4, 3.9), size_max=24000, dt_max=10**10)
    v = torch.tensor([[0, 100, dt]], dtype=torch.int64)
    back, _ = codec.from_cont(codec.to_cont(v, torch.full(v.shape, u)), torch.zeros_like(v))
    assert abs(int(back[0, 2]) - dt) <= 1e-4 * dt + 1


def test_class_ids_and_factors_are_inverse_and_atoms_are_read_from_the_class():
    codec = Codec(K, atoms=((0,), LOTS, (0,)), mean=(1.3, 5.4, 12.0), std=(2.3, 1.4, 3.9), size_max=24000, dt_max=10**10)
    assert codec.n_classes == 4 * 2 * 2 * 6 * 2
    ids = torch.arange(codec.n_classes)
    f = codec.factors(ids)
    assert torch.equal(codec.class_id(f[:, 0], f[:, 1], f[:, 2:]), ids)
    assert f[:, 0].max() == 3 and f[:, 1].max() == 1 and f[:, 3].max() == len(LOTS)
    v = torch.tensor([[0, 100, 0], [3, 250, 17], [-1, 500, 0], [0, 7, 123456]], dtype=torch.int64)
    a = codec.atom_index(v)
    assert a.tolist() == [[1, 1, 1], [0, 0, 0], [0, 5, 1], [1, 0, 0]]
    noise = torch.randn(v.shape, generator=torch.Generator().manual_seed(1)) * 5.0       # whatever the flow coordinate holds
    back, _ = codec.from_cont(torch.where(a > 0, noise, codec.to_cont(v, torch.full(v.shape, 0.5))), a)
    assert torch.equal(back, v)


def test_a_gap_that_is_not_the_zero_atom_is_at_least_one_nanosecond():
    codec = Codec(K, atoms=((), (), (0,)), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), size_max=24000, dt_max=10**10)
    x = torch.tensor([[0.0, 3.0, 0.1], [0.0, -4.0, -2.0]])       # log1p gap 0.1 floors to 0; size exp(-4) floors to 0
    back, clips = codec.from_cont(x, torch.zeros((2, 3), dtype=torch.int64))
    assert back[:, 2].tolist() == [1, 1] and back[1, 1] == 1
    assert clips["snap_dt_low"] == 2 and clips["snap_size_low"] == 1


def test_fit_codec_standardizes_the_rows_that_are_not_on_an_atom():
    g = torch.Generator().manual_seed(0)
    v = torch.stack([torch.randint(-3, 9, (4000,), generator=g), torch.randint(1, 900, (4000,), generator=g), torch.randint(0, 10**7, (4000,), generator=g)], dim=1)
    v[:1500, 1] = 100
    v[:800, 2] = 0
    codec = fit_codec(v, K, atoms=((), (100,), (0,)))
    free = codec.atom_index(v) == 0
    x = codec.to_cont(v, torch.rand(v.shape, generator=g))
    for f in range(3):
        col = x[free[:, f], f]
        assert abs(float(col.mean())) < 0.1 and abs(float(col.std()) - 1.0) < 0.1
    assert codec.size_max == int(v[:, 1].max()) and codec.dt_max == int(v[:, 2].max())
    assert Codec.from_state(codec.state()).state() == codec.state()


# ---------- model, loss, sampler ----------

def _tiny(codec):
    torch.manual_seed(0)
    return FlowLOB(vocab=69, factor_sizes=codec.factor_sizes, d=32, layers=1, heads=2, ffn=64, max_len=60, head_width=32, head_blocks=1)


def test_one_state_per_message_and_a_loss_that_trains():
    codec = Codec(K, atoms=((), (100,), (0,)), mean=(1.0, 5.0, 12.0), std=(2.0, 1.5, 4.0), size_max=24000, dt_max=10**10)
    model = _tiny(codec)
    x = torch.randint(0, 69, (3, 40 + 5 * 3))                      # prefix + three past messages
    hs = message_states(model.backbone(x))
    assert hs.shape == (3, 4, 32)                                  # the last prefix token and the last token of each message
    flat = hs.reshape(-1, 32)
    v = torch.tensor([[0, 100, 0], [2, 37, 5000], [1, 100, 250], [-1, 300, 0]] * 3, dtype=torch.int64)
    c = codec.class_id(torch.zeros(12, dtype=torch.int64), torch.ones(12, dtype=torch.int64), codec.atom_index(v))
    gen = torch.Generator().manual_seed(3)
    loss = flow_matching_loss(model, codec, flat, c, v, gen, repeats=2)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.flow.out.weight.grad is not None and model.blocks[0].qkv.weight.grad is not None


def test_a_coordinate_on_an_atom_is_no_flow_target():
    """All three fields on atoms: every target velocity is 0, so a head that outputs 0 has loss exactly 0."""
    codec = Codec(K, atoms=((0,), (100,), (0,)), mean=(1.0, 5.0, 12.0), std=(2.0, 1.5, 4.0), size_max=24000, dt_max=10**10)
    model = _tiny(codec)
    with torch.no_grad():
        model.flow.out.weight.zero_(); model.flow.out.bias.zero_()
    v = torch.tensor([[0, 100, 0]] * 5, dtype=torch.int64)
    c = codec.class_id(torch.zeros(5, dtype=torch.int64), torch.zeros(5, dtype=torch.int64), codec.atom_index(v))
    assert flow_matching_loss(model, codec, torch.randn(5, 32), c, v, torch.Generator().manual_seed(0), repeats=3).item() == 0.0
    v[0, 1] = 37                                                   # one free coordinate: now there is something to regress
    c = codec.class_id(torch.zeros(5, dtype=torch.int64), torch.zeros(5, dtype=torch.int64), codec.atom_index(v))
    assert flow_matching_loss(model, codec, torch.randn(5, 32), c, v, torch.Generator().manual_seed(0), repeats=3).item() > 0.0


class _StraightFlow:
    """The exact velocity of the linear path towards one fixed point: Euler lands on it whatever the step count."""
    def __init__(self, target):
        self.target = target

    def condition(self, h, factors):
        return h

    def __call__(self, x, t, cond):
        return (self.target - x) / (1.0 - t)


class _StubModel:
    def __init__(self, logits, target):
        self.logits, self.flow = logits, _StraightFlow(target)

    def cls(self, h):
        return self.logits.expand(h.shape[0], -1)


@pytest.mark.parametrize("n_steps", [1, 8, 32])
def test_euler_follows_the_flow_and_the_class_fixes_type_side_and_atoms(n_steps):
    codec = Codec(K, atoms=((), (100,), (0,)), mean=(1.0, 5.0, 12.0), std=(2.0, 1.5, 4.0), size_max=24000, dt_max=10**10)
    want = torch.tensor([[3, 250, 40000]], dtype=torch.int64)
    target = codec.to_cont(want, torch.full((1, 3), 0.5))
    for type_idx, side_idx, atoms, expect in ((0, 0, [0, 0, 0], [3, 250, 40000]), (2, 1, [0, 1, 0], [3, 100, 40000]), (3, 1, [0, 0, 1], [3, 250, 0])):
        cid = codec.class_id(torch.tensor(type_idx), torch.tensor(side_idx), torch.tensor(atoms))
        logits = torch.full((1, codec.n_classes), -1e9)
        logits[0, cid] = 0.0
        et, side, values, clips, evals = sample_messages(_StubModel(logits, target), codec, torch.zeros(6, 4), torch.Generator().manual_seed(0), n_steps=n_steps)
        assert et.tolist() == [type_idx + 1] * 6 and side.tolist() == [1 - 2 * side_idx] * 6
        assert values.tolist() == [expect] * 6
        assert evals == n_steps and sum(clips.values()) == 0


# ---------- the exact rollout loop ----------

class _Scripted:
    """The scripted stand-in of tests/test_rollouts.py, once as tokens (for rollout_batch) and once as the exact
    message those tokens decode to (for rollout_batch_exact). The choice depends only on the book row."""

    def __init__(self, bins):
        self.bins = bins

    def tokens(self, row):
        pb, _ = book_levels(row, 1)
        pa, _ = book_levels(row, -1)
        bid = int(pb[0]) if len(pb) else int(pa[0]) - TICK
        ask = int(pa[0]) if len(pa) else int(pb[0]) + TICK
        pick = int(row[3] // 100 + row[1] // 100) % 4
        if pick == 0:
            return encode((1, 1, bid, 100, 1_000_000), row, self.bins)
        if pick == 1:
            return encode((1, -1, ask + TICK, 200, 2_000), row, self.bins)
        if pick == 2 and len(pb):
            return encode((3, 1, bid, 100, 0), row, self.bins)
        return encode((3, -1, ask + 14 * TICK, 100, 5_000), row, self.bins)

    def batch(self, contexts, rows):
        return np.array([self.tokens(r) for r in rows])

    def states(self, contexts, rows):
        return [np.array(r) for r in rows]

    def draw(self, states, which):
        out = []
        for a in which:
            row = states[a]
            et, side, price, size, dt = decode(self.tokens(row), row, self.bins)
            ref = reference_price(row, side)
            out.append((et, side, (ref - price) // TICK if side == 1 else (price - ref) // TICK, size, dt))
        return tuple(np.array(col) for col in zip(*out))


def _windows(seed_rows, context_messages):
    windows = []
    for row in seed_rows:
        bid = int(book_levels(row, 1)[0][0])
        prefix = [(1, 1, bid, 100, 1000)] * (context_messages - 1)
        windows.append({"prefix_msgs": prefix, "prefix_pre_rows": [row] * len(prefix), "seed_row": row, "clock0": 36000.0})
    return windows


@settings(max_examples=40)
@given(train_frames(), st.lists(books(), min_size=1, max_size=4), st.integers(1, 30), st.sampled_from([6, 20]))
def test_exact_loop_equals_the_token_loop_on_messages_that_are_bin_medians(frame, seed_rows, n_messages, context_messages):
    bins = fit_bins(frame, K)
    s = _Scripted(bins)
    windows = _windows(seed_rows, context_messages)
    want = rollout_batch(windows, bins, s.batch, n_messages, K, context_messages=context_messages)
    got = rollout_batch_exact(windows, bins, s, n_messages, K, context_messages=context_messages)
    for a, b in zip(got, want):
        assert a.msgs == b.msgs
        assert np.array_equal(a.book_rows, b.book_rows)
        assert np.allclose(a.times, b.times)
        assert a.counters.pop("snapped_cancels") == 0
        assert a.counters == b.counters


class _OneMessage:
    def __init__(self, msg):
        self.msg = msg

    def states(self, contexts, rows):
        return list(range(len(rows)))

    def draw(self, states, which):
        return tuple(np.array([v] * len(which)) for v in self.msg)


def test_exact_values_reach_the_engine_and_the_export():
    """A size of 137 and a gap of 12,345 ns are no bin medians: the token loop could not write them."""
    row = make_book(asks=[(50100, 500), (50200, 300)], bids=[(50000, 900), (49900, 100)])
    frame_sizes = {"size": np.array([100] * 50 + [200] * 20 + [1, 7, 50, 1000]), "dt_ns": np.array([0] * 10 + list(range(1000, 65000, 1000)))}
    bins = fit_bins(frame_sizes, K)
    res = rollout_batch_exact(_windows([row], 6), bins, _OneMessage((1, 1, 2, 137, 12_345)), 5, K, context_messages=6)[0]
    assert res.msgs == [(1, 1, 49800, 137, 12_345)] * 5
    assert res.book_rows[-1][10] == 49800 and res.book_rows[-1][11] == 5 * 137
    assert np.allclose(np.diff([36000.0] + res.times), 12_345e-9)
    assert res.counters["invalid"] == 0 and res.counters["samples"] == res.counters["steps"] == 5


def test_a_cancel_at_an_empty_level_is_refused_or_snapped_and_counted():
    row = make_book(asks=[(50100, 500)], bids=[(50000, 900), (49700, 400)])
    bins = fit_bins({"size": np.array([100] * 50 + [200] * 20), "dt_ns": np.array([0] * 10 + list(range(1000, 61000, 1000)))}, K)
    cancel = _OneMessage((3, 1, 2, 100, 1000))                     # two ticks below the bid touch: nothing rests at 49800
    refused = rollout_batch_exact(_windows([row], 6), bins, cancel, 3, K, context_messages=6, max_steps=2)[0]
    c = refused.counters
    assert refused.msgs == [] and c["skipped_steps"] == 2 and c["samples"] == 8 and c["invalid"] == c["invalid_cancel_at_empty"] == 8
    snapped = rollout_batch_exact(_windows([row], 6), bins, cancel, 3, K, context_messages=6, invalid="snap")[0]
    assert snapped.msgs == [(3, 1, 49700, 100, 1000)] * 3          # 49700 is one tick from the address, 50000 two
    assert snapped.counters["snapped_cancels"] == 3 and snapped.counters["invalid"] == 0
    with pytest.raises(ValueError):
        rollout_batch_exact(_windows([row], 6), bins, cancel, 3, K, context_messages=6, invalid="drop")


# ---------- the control sampler, the table and the classifier ----------

def test_the_control_draws_size_and_gap_inside_the_sampled_bins():
    from lobfid.fm_rollout import ARExactSampler
    from lobfid.tokenizer import field_ranges
    sizes = np.array([100] * 50 + [200] * 20 + [1, 7, 50, 137, 1000, 2500])
    gaps = np.array([0] * 10 + list(range(1000, 67000, 1000)))
    bins = fit_bins({"size": sizes, "dt_ns": gaps}, K)
    row = make_book(asks=[(50100, 500)], bids=[(50000, 900)])
    msgs = [(1, 1, 49900, 137, 12_000), (3, -1, 50100, 100, 0), (4, 1, 50000, 2500, 64_000)]

    class Inner:                                                   # stands for ModelBatchSampler: five tokens per context
        ranges = list(field_ranges(bins).values())

        def __call__(self, contexts, rows):
            return np.array([encode(msgs[int(c[0])], row, bins) for c in contexts])

    s = ARExactSampler(Inner(), bins, sizes, gaps, seed=1)
    states = s.states(np.array([[0], [1], [2]]))
    for _ in range(20):
        et, side, off, size, dt = s.draw(states, [0, 1, 2])
        assert et.tolist() == [1, 3, 4] and side.tolist() == [1, -1, 1] and off.tolist() == [1, 0, 0]
        for j, m in enumerate(msgs):
            price = 50000 - off[j] * TICK if side[j] == 1 else 50100 + off[j] * TICK
            assert encode((int(et[j]), int(side[j]), int(price), int(size[j]), int(dt[j])), row, bins) == encode(m, row, bins)
            assert size[j] in sizes and dt[j] in gaps              # drawn from the values the train days hold
    assert s.calls["backbone_window_passes"] == 5 * 3 * 20 and s.empty_bin_draws == 0


def test_a_difference_is_called_only_outside_twice_the_seed_gap():
    from lobfid.fm_report import compare
    g = lambda vals: {"mean": sum(vals) / len(vals), "seed_gap": max(vals) - min(vals), "values": vals}
    a = {"aggregate": {"l1_mean": g([0.190, 0.200])}, "l1": {"spread": g([0.40, 0.42])}, "w1": {}}
    b = {"aggregate": {"l1_mean": g([0.2062, 0.2066])}, "l1": {"spread": g([0.30, 0.31])}, "w1": {}}
    c = compare(a, b)
    assert c["aggregate"]["l1_mean"]["noise_figure"] == pytest.approx(0.010) and c["aggregate"]["l1_mean"]["outside_twice_noise"] is False
    assert c["l1"]["spread"]["difference"] == pytest.approx(0.105) and c["l1"]["spread"]["outside_twice_noise"] is True
    one_seed = {"aggregate": {"l1_mean": {"mean": 0.1, "seed_gap": None, "values": [0.1]}}, "l1": {}, "w1": {}}
    assert compare(one_seed, b)["aggregate"]["l1_mean"]["outside_twice_noise"] is None       # one seed: nothing can be called


def test_classifier_reads_chance_on_the_same_distribution_and_certainty_on_a_shifted_one():
    from lobfid.fm_classifier import FEATURES, auc, classify
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert auc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])) == 0.5
    rng = np.random.default_rng(0)
    ids = np.arange(1, 201)
    same = classify(rng.normal(size=(200, len(FEATURES))), rng.normal(size=(200, len(FEATURES))), ids)
    assert 0.35 < same["auc_mean"] < 0.65
    shifted = rng.normal(size=(200, len(FEATURES)))
    shifted[:, 3] += 6.0
    far = classify(rng.normal(size=(200, len(FEATURES))), shifted, ids)
    assert far["auc_mean"] > 0.99 and far["largest_standardized_coefficients"][0]["feature"] == FEATURES[3]


def test_a_pooled_group_takes_the_range_over_all_its_runs_as_its_gap():
    from lobfid.fm_report import WO_IAT, pool
    run = lambda v: {"sim": "ref", "aggregate": {"l1_mean": v, "w1_mean": v, "l1_median": v, "w1_median": v, WO_IAT: v}, "l1": {"spread": v}, "w1": {"spread": v},
                     "invalid_rate": 0.01, "ms_per_message": 2.0}
    groups = {"a": {"runs": {"a-seed1": run(0.2062), "a-seed2": run(0.2065)}}, "b": {"runs": {"b-seed1": run(0.1946), "b-seed2": run(0.2040)}}}
    g = pool(groups, "ab", ["a", "b"])
    assert g["n_seeds"] == 4 and g["pooled_from"] == ["a", "b"]
    assert g["aggregate"]["l1_mean"]["seed_gap"] == pytest.approx(0.0119) and g["aggregate"]["l1_mean"]["mean"] == pytest.approx(0.202825)
