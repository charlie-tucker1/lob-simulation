# Author: Claude Code, 2026-10-27; reviewed-by: refuter report reports/refute-tokenizer.md (passes 1-4 BROKEN, HELD at pass 5, 17 of 17 variants caught); see ATTRIBUTION.md
"""Properties for lobfid.tokenizer (directive §5.5 T1; SPEC S-1, S-2). No reference implementation: each assertion is
a stated rule of SPEC S-1 (the offset formula, the field layout, "decode maps a bin to its train-day median") or an
identity in one direction or the other. Tightened after the first refuter pass."""
import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, strategies as st

from lobfid.tokenizer import decode, encode, field_ranges, fit_bins, vocab_size

from conftest import SENT_ASK, SENT_BID, TICK, book_levels, books, make_book, train_frames

K = 15
N_SIZE_BINS, N_DT_BINS = 16, 16
FIELDS = ["type", "side", "offset", "size", "dt"]


def _ref_price(row, side):
    """Same-side best, or the opposite best moved one tick away if that side is empty (SPEC S-1)."""
    p, _ = book_levels(row, side)
    if len(p):
        return int(p[0])
    po, _ = book_levels(row, -side)
    return int(po[0]) - side * TICK


def _offset(row, side, price):
    ref = _ref_price(row, side)
    return (ref - price) // TICK if side == 1 else (price - ref) // TICK


def _price_at(row, side, off):
    ref = _ref_price(row, side)
    return ref - off * TICK if side == 1 else ref + off * TICK


def _is_legal(msg, row, k):
    """The three structural rules of SPEC S-2 as a predicate (not an engine)."""
    et, side, price, size, dt = msg
    if abs(_offset(row, side, price)) > k:
        return False
    if et in (2, 3, 4):
        p, s = book_levels(row, side)
        return bool(np.any((p == price) & (s > 0)))
    if et == 1:
        po, _ = book_levels(row, -side)
        if len(po) == 0:
            return True
        return price < po[0] if side == 1 else price > po[0]
    return False


def _size_bin(bins, size):
    return min(int(np.searchsorted(np.asarray(bins[0]), size, side="right")), len(bins.size_values) - 1)


def _dt_bin(bins, dt):
    return 0 if dt == 0 else min(int(np.searchsorted(np.asarray(bins[1]), dt, side="right")), len(bins.dt_values) - 1)


@st.composite
def msg_against(draw, row, k=K):
    """A message addressable against row: types 2/3/4 hit a non-empty level; type 1 sits at a non-crossing offset within k."""
    side = draw(st.sampled_from([1, -1]))
    et = draw(st.sampled_from([1, 2, 3, 4]))
    p, s = book_levels(row, side)
    po, _ = book_levels(row, -side)
    ref = _ref_price(row, side)
    if et in (2, 3, 4):
        assume(len(p) > 0)
        lvl = draw(st.integers(0, len(p) - 1))
        price = int(p[lvl])
        assume(abs(_offset(row, side, price)) <= k)
        size = draw(st.integers(1, int(s[lvl]))) if et != 3 else int(s[lvl])
    else:
        spread_ticks = ((po[0] - ref) if side == 1 else (ref - po[0])) // TICK if len(po) else k
        lo = -(spread_ticks - 1) if spread_ticks > 1 else 0
        off = draw(st.one_of(st.integers(min(lo, k - 1), k - 1), st.sampled_from([lo, 0, k - 2, k - 1])))
        price = _price_at(row, side, off)
        size = draw(st.sampled_from([100, 200, 300, 1, 57, 1000, 2500]))
    dt = draw(st.one_of(st.just(0), st.integers(1, 10**9)))
    return (et, side, price, size, dt)


@st.composite
def book_and_msg(draw):
    row = draw(books())
    return row, draw(msg_against(row))


@st.composite
def one_sided_books(draw):
    """A book with one side empty (all sentinels): exercises the empty-side reference rule."""
    side_empty = draw(st.sampled_from([1, -1]))
    px = draw(st.integers(2000, 8000)) * TICK
    lv = [(px + i * TICK * (1 if side_empty == 1 else -1) * (-1 if side_empty == 1 else 1) * -1, draw(st.integers(1, 500))) for i in range(draw(st.integers(1, 5)))]
    if side_empty == 1:   # bids empty, asks present ascending from px
        return make_book(asks=[(px + i * TICK, z) for i, (_, z) in enumerate(lv)], bids=[]), side_empty
    return make_book(asks=[], bids=[(px - i * TICK, z) for i, (_, z) in enumerate(lv)]), side_empty


# ---------- fit_bins ----------

@given(train_frames())
def test_fit_bins_shape_counts_and_round_lots(frame):
    bins = fit_bins(frame, K)
    size_edges, dt_edges, k = np.asarray(bins[0]), np.asarray(bins[1]), bins[2]
    assert k == K
    assert len(bins.size_values) == N_SIZE_BINS and len(bins.dt_values) == N_DT_BINS
    assert len(size_edges) == N_SIZE_BINS - 1 and len(dt_edges) == N_DT_BINS - 1, "edges separate the bins: one fewer than the bin count"
    assert np.all(np.diff(size_edges) > 0) and np.all(np.diff(dt_edges) > 0)
    assert size_edges[0] > 0 and dt_edges[0] > 0, "log-spaced edges are positive"
    assert len({_size_bin(bins, s) for s in (100, 200, 300)}) == 3
    assert bins.dt_values[0] == 0 and np.all(np.asarray(bins.dt_values[1:]) > 0)
    assert np.all(np.asarray(bins.size_values) >= 1)
    assert np.all(np.diff(bins.size_values) >= 0) and np.all(np.diff(bins.dt_values) >= 0), "decode values are ordered like their bins"


@given(train_frames())
def test_decode_values_are_train_day_medians_inside_their_bins(frame):
    bins = fit_bins(frame, K)
    sizes = frame["size"].to_numpy()
    dts = frame["dt_ns"].to_numpy()
    size_bins = np.array([_size_bin(bins, int(s)) for s in sizes], dtype=int)
    for b in range(N_SIZE_BINS):
        assert _size_bin(bins, int(bins.size_values[b])) == b, ("a size decode value must encode back to its own bin", b)
        inb = sizes[size_bins == b]
        if len(inb):
            assert abs(int(bins.size_values[b]) - float(np.median(inb))) <= 1.0, ("train-day median", b)
    pos = dts[dts > 0]
    dt_bins = np.array([_dt_bin(bins, int(d)) for d in pos], dtype=int) if len(pos) else np.zeros(0, dtype=int)
    for b in range(1, N_DT_BINS):
        assert _dt_bin(bins, int(bins.dt_values[b])) == b, ("a dt decode value must encode back to its own bin", b)
        inb = pos[dt_bins == b] if len(pos) else pos
        if len(inb):
            assert abs(int(bins.dt_values[b]) - float(np.median(inb))) <= 1.0, ("train-day median", b)


MIN_EDGE_RATIO = 1.2
MAX_RATIO_SPREAD = 3.0  # largest consecutive ratio at most three times the smallest


def _log_spaced(edges, start=0):
    """Log spacing as a testable floor: every consecutive edge ratio from index `start` is at least MIN_EDGE_RATIO
    (a geometric grid anchored at the round lot has ratio about 1.45; an arithmetic stretch drops toward 1.0),
    and the edges span more than a decade. The dt field starts the check at its second edge because the first
    separator only fences off bin 0 = {0} and sits at or below 1 ns."""
    e = np.asarray(edges, dtype=float)
    assert np.all(e > 0)
    r = e[start + 1:] / e[start:-1]
    assert np.all(r >= MIN_EDGE_RATIO - 1e-6), ("consecutive edge ratios never fall below the floor", r.min())
    assert r.max() <= MAX_RATIO_SPREAD * r.min() + 1e-6, ("the ratios stay within one band: no tight stretch followed by huge jumps", r.min(), r.max())
    assert e[-1] / e[start] >= 20.0, "the edges span more than a decade"


def test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data():
    """Edges track each frame's own range (a constant table, even with a tiny data-derived shift, does not),
    and only the size and dt_ns columns are read."""
    small = pd.DataFrame({"size": np.tile([1, 2, 3, 5, 8, 13, 21, 34, 50], 20), "dt_ns": np.tile([0, 10, 100, 1000, 10**4, 10**5, 10**6, 10**7, 10**8], 20)})
    large = pd.DataFrame({"size": np.tile([100, 200, 300, 1000, 5000, 20000, 50000, 75000, 90000], 20), "dt_ns": np.tile([0, 10**6, 10**7, 10**8, 10**9, 10**10, 2 * 10**10, 3 * 10**10, 5 * 10**10], 20)})
    for frame in (small, large):
        bins = fit_bins(frame, K)
        se, de = np.asarray(bins[0], dtype=float), np.asarray(bins[1], dtype=float)
        _log_spaced(se)
        _log_spaced(de, start=1)
        sizes = frame["size"].to_numpy(); pos = frame["dt_ns"].to_numpy()[frame["dt_ns"].to_numpy() > 0]
        assert se[-1] <= 2.0 * sizes.max() and se[0] >= sizes.min() / 2.0, "size edges are fitted to this frame's range"
        assert de[0] <= 1.0, "the first dt separator fences off the same-timestamp bin"
        assert de[-1] <= 2.0 * pos.max() and de[1] >= pos.min() / 2.0, "dt edges beyond the first are fitted to this frame's positive range"
        used = len({_size_bin(bins, int(x)) for x in sizes})
        assert used >= 6, "the data's distinct sizes spread over the bins instead of piling into one or two"
    assert len({_size_bin(fit_bins(large, K), s) for s in (100, 200, 300)}) == 3


@given(train_frames())
def test_fit_bins_edges_are_log_spaced_on_random_frames(frame):
    bins = fit_bins(frame, K)
    _log_spaced(bins[0])
    _log_spaced(bins[1], start=1)
    assert float(np.asarray(bins[1])[0]) <= 1.0


# ---------- layout ----------

@given(train_frames(), st.sampled_from([K, 10, 7]))
def test_vocab_layout_pinned(frame, k):
    bins = fit_bins(frame, k)
    assert bins[2] == k
    fr = field_ranges(bins)
    assert list(fr) == FIELDS
    widths = [hi - lo for lo, hi in fr.values()]
    assert widths == [4, 2, 2 * k + 1, N_SIZE_BINS, N_DT_BINS]
    assert vocab_size(bins) == sum(widths) == 39 + 2 * k  # 4 + 2 + (2K + 1) + 16 + 16; 69 at K = 15
    los = [lo for lo, _ in fr.values()]
    his = [hi for _, hi in fr.values()]
    assert los[0] == 0 and all(his[i] == los[i + 1] for i in range(4)) and his[-1] == vocab_size(bins)


# ---------- encode: each token is the stated function of its field ----------

@given(train_frames(), book_and_msg())
def test_encode_tokens_follow_the_field_rules_on_both_sides(frame, bm):
    bins = fit_bins(frame, K)
    row, msg = bm
    et, side, price, size, dt = msg
    toks = encode(msg, row, bins)
    assert len(toks) == 5
    fr = field_ranges(bins)
    for t, (lo, hi) in zip(toks, fr.values()):
        assert lo <= t < hi
    assert toks[0] == fr["type"][0] + (et - 1)
    assert toks[1] == fr["side"][0] + (0 if side == 1 else 1)
    off = max(-K, min(K, _offset(row, side, price)))
    assert toks[2] == fr["offset"][0] + off + K, "offset token = ticks from the same-side best, positive deeper, +K shift"
    assert toks[3] == fr["size"][0] + _size_bin(bins, size)
    assert toks[4] == fr["dt"][0] + _dt_bin(bins, dt)


# ---------- decode: the inverse, in both directions ----------

@given(train_frames(), book_and_msg())
def test_round_trip_and_exact_fields(frame, bm):
    bins = fit_bins(frame, K)
    row, msg = bm
    toks = encode(msg, row, bins)
    dec = decode(toks, row, bins)
    assert tuple(encode(dec, row, bins)) == tuple(toks)
    assert dec[0] == msg[0] and dec[1] == msg[1] and dec[2] == msg[2], "type, side and offset decode exactly"
    assert dec[3] == int(bins.size_values[_size_bin(bins, msg[3])])
    assert dec[4] == int(bins.dt_values[_dt_bin(bins, msg[4])])


@given(train_frames(), books(), st.data())
def test_token_side_inverse_on_arbitrary_legal_tokens(frame, row, data):
    """For any tuple of in-range tokens, decode then encode returns the same tokens; decode's price obeys the offset formula."""
    bins = fit_bins(frame, K)
    fr = field_ranges(bins)
    toks = [data.draw(st.integers(lo, hi - 1)) for lo, hi in fr.values()]
    dec = decode(toks, row, bins)
    side = 1 if toks[1] == fr["side"][0] else -1
    off = toks[2] - fr["offset"][0] - K
    assert dec[0] == toks[0] - fr["type"][0] + 1 and dec[1] == side
    assert dec[2] == _price_at(row, side, off)
    assert dec[3] == int(bins.size_values[toks[3] - fr["size"][0]])
    assert dec[4] == int(bins.dt_values[toks[4] - fr["dt"][0]])
    assert list(encode(dec, row, bins)) == toks


@given(train_frames(), book_and_msg())
def test_decoded_message_is_legal(frame, bm):
    bins = fit_bins(frame, K)
    row, msg = bm
    dec = decode(encode(msg, row, bins), row, bins)
    assert _is_legal(dec, row, K), (msg, dec)


# ---------- the same-timestamp bin and bin edges ----------

@given(train_frames(), books())
def test_same_timestamp_bin(frame, row):
    bins = fit_bins(frame, K)
    p, _ = book_levels(row, 1)
    lo, _ = field_ranges(bins)["dt"]
    toks = encode((1, 1, int(p[0]), 100, 0), row, bins)
    assert toks[4] == lo and decode(toks, row, bins)[4] == 0
    toks2 = encode((1, 1, int(p[0]), 100, 1), row, bins)
    assert toks2[4] != lo and decode(toks2, row, bins)[4] > 0


@given(train_frames(), books(), st.integers(0, N_SIZE_BINS - 2), st.sampled_from([0, 1, -1]))
def test_size_on_or_beside_a_bin_edge_is_stable(frame, row, j, delta):
    bins = fit_bins(frame, K)
    edges = np.asarray(bins[0])
    size = int(np.ceil(edges[j])) + delta
    assume(size >= 1)
    p, _ = book_levels(row, 1)
    toks = encode((1, 1, int(p[0]), size, 5), row, bins)
    assert tuple(encode(decode(toks, row, bins), row, bins)) == tuple(toks)


# ---------- clipping at ±K on both sides ----------

@given(train_frames(), books(), st.sampled_from([1, -1]), st.sampled_from([K, K + 1, K + 7, 40]))
def test_deep_offsets_clip_to_plus_k_on_both_sides(frame, row, side, depth):
    bins = fit_bins(frame, K)
    msg = (1, side, _price_at(row, side, depth), 100, 3)
    toks = encode(msg, row, bins)
    lo, hi = field_ranges(bins)["offset"]
    assert toks[2] == hi - 1
    assert tuple(encode(decode(toks, row, bins), row, bins)) == tuple(toks)
    assert decode(toks, row, bins)[2] == _price_at(row, side, K)


@given(train_frames(), books(), st.sampled_from([1, -1]), st.sampled_from([K, K + 1, K + 9]))
def test_offsets_through_the_opposite_side_clip_to_minus_k(frame, row, side, depth):
    bins = fit_bins(frame, K)
    msg = (1, side, _price_at(row, side, -depth), 100, 3)
    toks = encode(msg, row, bins)
    lo, hi = field_ranges(bins)["offset"]
    assert toks[2] == lo
    assert tuple(encode(decode(toks, row, bins), row, bins)) == tuple(toks)
    assert decode(toks, row, bins)[2] == _price_at(row, side, -K)


# ---------- an empty side ----------

@given(train_frames(), one_sided_books(), st.integers(0, K - 1))
def test_empty_side_reference_is_the_opposite_best_moved_one_tick(frame, bs, off):
    bins = fit_bins(frame, K)
    row, side_empty = bs
    po, _ = book_levels(row, -side_empty)
    ref = int(po[0]) - side_empty * TICK
    price = ref - off * TICK if side_empty == 1 else ref + off * TICK
    msg = (1, side_empty, price, 100, 0)
    toks = encode(msg, row, bins)
    assert toks[2] == field_ranges(bins)["offset"][0] + off + K
    dec = decode(toks, row, bins)
    assert dec[2] == price and _is_legal(dec, row, K)


@pytest.mark.data
@given(st.data())
def test_round_trip_on_real_rows(day1_trimmed, data):
    msgs, books_ = day1_trimmed
    bins = fit_bins(msgs, K)
    i = data.draw(st.integers(1, len(msgs) - 1))
    r = msgs.iloc[i]
    msg = (int(r.event_type), int(r.direction), int(r.price), int(r.size), int(r.dt_ns))
    row = books_[i - 1]  # the pre-state of message i (SPEC S-1 Day)
    toks = encode(msg, row, bins)
    assert tuple(encode(decode(toks, row, bins), row, bins)) == tuple(toks)
    if abs(_offset(row, msg[1], msg[2])) < K and _is_legal(msg, row, K):
        assert _is_legal(decode(toks, row, bins), row, K)


@given(train_frames(), books(), st.sampled_from([1, -1]), st.sampled_from([10, 7]))
def test_clip_and_inverse_at_another_k(frame, row, side, k):
    """Nothing may hard-code K = 15: at K = 10 or 7 the offset field, the clip edge and the inverse follow the argument."""
    bins = fit_bins(frame, k)
    fr = field_ranges(bins)
    lo, hi = fr["offset"]
    assert hi - lo == 2 * k + 1
    deep = (1, side, _price_at(row, side, k + 3), 100, 1)
    toks = encode(deep, row, bins)
    assert toks[2] == hi - 1 and decode(toks, row, bins)[2] == _price_at(row, side, k)
    near = (1, side, _price_at(row, side, k - 1), 100, 1)
    toks = encode(near, row, bins)
    assert toks[2] == lo + (k - 1) + k
    dec = decode(toks, row, bins)
    assert dec[2] == near[2] and list(encode(dec, row, bins)) == list(toks)
    through = (1, side, _price_at(row, side, -(k + 2)), 100, 1)
    toks = encode(through, row, bins)
    assert toks[2] == lo and decode(toks, row, bins)[2] == _price_at(row, side, -k)
