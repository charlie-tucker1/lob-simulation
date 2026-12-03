"""The L3 book engine and the canonical representation, on hand-made and random streams."""
import numpy as np
import pytest

from conftest import RefBook, random_stream
from lobzip import book, data
from lobzip._jit import alloc
from lobzip.book import (ERR_BAD, ERR_DUP, ERR_FULL, ERR_OVER, ERR_UNKNOWN, NO_REF)

BID, ASK = 0, 1


def top(b, K=5):
    out = np.zeros((2, K, 3), np.int64)
    book.snapshot(b, K, out)
    return out


def dump(b, side):
    out = np.zeros((int(book.n_orders(b)) + 1, 4), np.int64)
    return out[:book.dump_side(b, side, out)]


# ----------------------------------------------------------------------------- by hand

def test_fifo_queue_rank_and_inverse_lookup():
    b = book.new_book(64)
    for k, oid in enumerate((11, 12, 13, 14)):
        book.book_add(b, oid, BID, 1_000_000, 100 * (k + 1), k, 1000 + k)
    book.book_add(b, 21, BID, 999_900, 5, 4, 1004)
    book.book_add(b, 31, ASK, 1_000_200, 7, 5, 1005)
    assert book.best_bid(b) == 1_000_000 and book.best_ask(b) == 1_000_200
    assert book.n_levels(b, BID) == 2 and book.n_levels(b, ASK) == 1 and book.n_orders(b) == 6
    assert (book.level_price(b, BID, 0), book.level_size(b, BID, 0), book.level_count(b, BID, 0)) == (1_000_000, 1000, 4)
    assert book.level_price(b, BID, 1) == 999_900
    for rank, oid in enumerate((11, 12, 13, 14)):
        slot = book.book_find(b, oid)
        assert book.order_rank(b, slot) == (rank, 4)
        assert book.order_at(b, BID, 1_000_000, rank) == slot          # the decoder's lookup
        assert book.order_at_level(b, BID, 0, rank) == slot
        assert (book.order_id(b, slot), book.order_side(b, slot), book.order_price(b, slot)) == (oid, BID, 1_000_000)
        assert (book.order_add_i(b, slot), book.order_add_ts(b, slot)) == (rank, 1000 + rank)
    assert book.order_at(b, BID, 1_000_000, 4) == -1 and book.order_at(b, BID, 123, 0) == -1
    assert book.order_at_level(b, BID, 2, 0) == -1
    assert book.order_level(b, book.book_find(b, 21)) == 1

    book.book_remove(b, book.book_find(b, 12))                          # delete from the middle
    assert [book.order_rank(b, book.book_find(b, o))[0] for o in (11, 13, 14)] == [0, 1, 2]
    assert book.book_reduce(b, book.book_find(b, 13), 100) == 200       # partial cancel keeps place
    assert book.order_rank(b, book.book_find(b, 13)) == (1, 3)
    assert book.level_size(b, BID, 0) == 100 + 200 + 400
    assert book.book_reduce(b, book.book_find(b, 11), 100) == 0         # fully executed: gone
    assert book.book_find(b, 11) == -1
    assert book.order_rank(b, book.book_find(b, 13)) == (0, 2)


def test_replace_goes_to_the_back_and_keeps_its_side():
    b = book.new_book(64)
    book.book_add(b, 1, ASK, 500_100, 10, 0, 0)
    book.book_add(b, 2, ASK, 500_100, 20, 1, 1)
    book.book_add(b, 3, ASK, 500_200, 30, 2, 2)
    new = book.book_replace(b, book.book_find(b, 1), 4, 500_100, 99, 3, 3)   # same price
    assert book.order_side(b, new) == ASK
    assert book.order_rank(b, new) == (1, 2) and book.order_rank(b, book.book_find(b, 2)) == (0, 2)
    new = book.book_replace(b, book.book_find(b, 2), 5, 500_200, 1, 4, 4)    # other price
    assert book.order_rank(b, new) == (1, 2)
    assert book.book_find(b, 1) == -1 and book.book_find(b, 2) == -1
    assert top(b, 2)[ASK].tolist() == [[500_100, 99, 1], [500_200, 31, 2]]


def test_levels_stay_sorted_and_empty_levels_vanish():
    b = book.new_book(64)
    prices = [500_000, 499_700, 499_900, 500_300, 499_800, 100, 37]
    for k, p in enumerate(prices):
        book.book_add(b, 100 + k, BID, p, 10, k, k)
    assert [book.level_price(b, BID, k) for k in range(len(prices))] == sorted(prices, reverse=True)
    assert book.level_index(b, BID, 499_900) == 2 and book.level_index(b, BID, 499_950) == -1
    asks = [600_000, 600_300, 600_100, 1_999_999_900]
    for k, p in enumerate(asks):
        book.book_add(b, 200 + k, ASK, p, 10, k, k)
    assert [book.level_price(b, ASK, k) for k in range(len(asks))] == sorted(asks)
    book.book_remove(b, book.book_find(b, 103))                         # the best bid level empties
    assert book.best_bid(b) == 500_000 and book.n_levels(b, BID) == len(prices) - 1
    snap = top(b, 8)
    assert snap[BID, 6].tolist() == [0, 0, 0] and snap[ASK, 4].tolist() == [0, 0, 0]


def test_many_levels_exercise_the_binary_search():
    b = book.new_book(4096)
    rng = np.random.default_rng(0)
    prices = rng.permutation(np.arange(1, 2001) * 100)
    for k, p in enumerate(prices):
        assert book.book_add(b, k + 1, ASK, int(p), 1, k, k) >= 0
    assert [book.level_price(b, ASK, k) for k in (0, 1, 999, 1999)] == [100, 200, 100_000, 200_000]
    for p in rng.choice(prices, 300, replace=False):
        assert book.level_index(b, ASK, int(p)) == p // 100 - 1
        assert book.level_index(b, ASK, int(p) + 50) == -1
    for k in rng.permutation(2000)[:1500]:
        book.book_remove(b, book.book_find(b, int(k) + 1))
    left = [book.level_price(b, ASK, k) for k in range(book.n_levels(b, ASK))]
    assert len(left) == 500 and left == sorted(left)


def test_price_offsets_and_their_inverse():
    b = book.new_book(64)
    assert book.price_offsets(b, BID, 500_000) == (NO_REF, NO_REF)
    assert book.price_from_offsets(b, BID, NO_REF, NO_REF, 0) == 0      # no reference at all
    book.book_add(b, 1, BID, 500_000, 1, 0, 0)
    assert book.price_offsets(b, ASK, 500_300) == (NO_REF, 3)           # only the other side exists
    assert book.price_from_offsets(b, ASK, NO_REF, 3, 0) == 500_300
    book.book_add(b, 2, ASK, 500_300, 1, 1, 1)
    cases = [(BID, 500_000, 0, 3), (BID, 499_800, 2, 5), (BID, 500_100, -1, 2), (BID, 500_300, -3, 0),
             (ASK, 500_300, 0, 3), (ASK, 500_900, 6, 9), (ASK, 500_200, -1, 2),
             (BID, 37, 5000, 5003), (BID, 500_050, 0, 3)]             # sub-cent: compared by tick number
    for side, price, same, opp in cases:
        assert book.price_offsets(b, side, price) == (same, opp)
        assert book.price_from_offsets(b, side, same, opp, price % data.TICK) == price


def test_error_codes_leave_the_book_alone():
    b = book.new_book(8)
    assert book.book_add(b, 1, BID, 100, 5, 0, 0) == 0
    before = b.copy()
    assert book.book_add(b, 1, BID, 200, 5, 0, 0) == ERR_DUP
    assert book.book_add(b, 2, BID, 100, 0, 0, 0) == ERR_BAD
    assert book.book_add(b, 2, BID, 0, 5, 0, 0) == ERR_BAD
    assert book.book_reduce(b, book.book_find(b, 1), 6) == ERR_OVER
    assert book.book_reduce(b, book.book_find(b, 1), 0) == ERR_BAD
    assert book.apply_message(b, data.T_D, 0, 0, 0, 99, 0, 0, 0) == ERR_UNKNOWN
    assert book.apply_message(b, data.T_U, 0, 100, 5, 7, 99, 0, 0) == ERR_UNKNOWN
    assert book.apply_message(b, data.T_E, 0, 0, 9, 1, 0, 0, 0) == ERR_OVER
    assert np.array_equal(b, before)
    for oid in range(2, 9):
        assert book.book_add(b, oid, BID, 100, 5, 0, 0) >= 0
    before = b.copy()
    assert book.book_add(b, 9, BID, 100, 5, 0, 0) == ERR_FULL            # 8 slots are taken
    assert np.array_equal(b, before)
    g = book.grow_book(b)
    assert book.book_add(g, 9, BID, 100, 5, 0, 0) == 8


def test_grow_book_keeps_everything():
    stream, _ = random_stream(3000, seed=5)
    b = book.replay(stream)
    g = book.grow_book(book.grow_book(b))
    for side in (BID, ASK):
        assert np.array_equal(dump(b, side), dump(g, side))
    for oid in dump(b, BID)[:, 2]:
        assert book.book_find(g, int(oid)) == book.book_find(b, int(oid))


def test_id_map_with_awkward_ids():
    """Ids that collide in a small table, sequential ids, huge ids; with heavy deletion."""
    b = book.new_book(64)
    size = 128                                                        # hash table size for 64 orders
    rng = np.random.default_rng(1)
    pool = [int(k) * size * 4 + 2 for k in range(40)] + list(range(1, 41)) + [2**62 - 1 - k for k in range(20)]
    live = set()
    for step in range(20_000):
        oid = int(rng.choice(pool))
        if oid in live:
            book.book_remove(b, book.book_find(b, oid))
            live.discard(oid)
        elif len(live) < 60:
            assert book.book_add(b, oid, BID, 100 * (1 + step % 7), 1, 0, 0) >= 0
            live.add(oid)
        if step % 500 == 0:
            for o in pool:
                assert (book.book_find(b, o) >= 0) == (o in live)
    assert book.n_orders(b) == len(live)


# ----------------------------------------------------------------------------- against the naive book

@alloc
def _apply_checked(b, stream_cols, i):
    ts, typ, side, price, size, oid, old = stream_cols
    return book.apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old[i], i, ts[i])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_engine_matches_naive_reference_after_every_message(seed):
    n = 6000
    stream, _ = random_stream(n, seed)
    cols = tuple(stream[k] for k in ("ts", "type", "side", "price", "size", "order_id", "old_order_id"))
    ref = RefBook()
    b = book.new_book(8)                              # tiny, so grow_book is exercised
    rng = np.random.default_rng(seed)
    for i in range(n):
        t, oid, old = int(stream["type"][i]), int(stream["order_id"][i]), int(stream["old_order_id"][i])
        if t <= data.T_F:
            ref.add(oid, int(stream["side"][i]), int(stream["price"][i]), int(stream["size"][i]))
        elif t == data.T_D:
            ref.remove(oid)
        elif t == data.T_U:
            ref.replace(old, oid, int(stream["price"][i]), int(stream["size"][i]))
        else:
            ref.reduce(oid, int(stream["size"][i]))
        st = _apply_checked(b, cols, i)
        if st == ERR_FULL:
            b = book.grow_book(b)
            st = _apply_checked(b, cols, i)
        assert st == stream["remaining"][i]
        assert book.best_bid(b) == ref.best(BID) and book.best_ask(b) == ref.best(ASK)
        if i % 7 == 0:
            assert np.array_equal(top(b, 10), ref.top(10))
        if i % 150 == 0 or i == n - 1:
            for side in (BID, ASK):
                assert np.array_equal(dump(b, side), ref.dump(side))
            for oid in rng.permutation(list(ref.orders))[:40]:
                slot = book.book_find(b, int(oid))
                rank, qlen = ref.rank(int(oid))
                s, p = ref.orders[int(oid)]
                assert book.order_rank(b, slot) == (rank, qlen)
                assert book.order_at(b, s, p, rank) == slot
                assert book.order_level(b, slot) == ref.prices(s).index(p)
                assert book.order_at_level(b, s, ref.prices(s).index(p), rank) == slot
    assert book.n_orders(b) == len(ref.orders)


# ----------------------------------------------------------------------------- canonical events

@pytest.mark.parametrize("seed", [10, 11, 12, 13])
def test_canonical_roundtrip_both_tracks_both_modes(seed):
    stream, _ = random_stream(8000, seed)
    canon, info = book.encode_canonical(stream, return_info=True)
    assert set(canon) == set(book.CANON_FIELDS)
    assert all(canon[k].dtype == d and len(canon[k]) == 8000 for k, d in book.CANON_DTYPES.items())
    relabelled = book.relabel_ids(stream)
    for mode, fields in (("price", book.DECODE_FIELDS_PRICE), ("relative", book.DECODE_FIELDS_RELATIVE)):
        minimal = {k: canon[k] for k in fields}                 # nothing but the declared fields
        track_a = book.decode_canonical(minimal, canon["new_id"], mode=mode)
        assert book.first_difference(stream, track_a) is None
        track_b = book.decode_canonical(minimal, mode=mode)
        assert book.first_difference(relabelled, track_b) is None
        # same L3 book trajectory: the relabelled stream rebuilds the same queues
        b1, b2 = book.replay(stream), book.replay(track_b)
        for side in (BID, ASK):
            d1, d2 = dump(b1, side), dump(b2, side)
            assert np.array_equal(d1[:, [0, 1, 3]], d2[:, [0, 1, 3]])
    assert info["max_live_orders"] >= book.n_orders(book.replay(stream))


def test_canonical_fields_mean_what_the_docs_say():
    s = {k: [] for k in data.CODED_COLUMNS}

    def msg(ts, t, side, price, size, rem, oid, old=0, mpid=0, printable=1):
        for k, v in zip(data.CODED_COLUMNS, (ts, t, side, price, size, rem, printable, oid, old, mpid)):
            s[k].append(v)

    msg(100, data.T_A, BID, 500_000, 10, 10, 4)          # 0: first order, book empty
    msg(100, data.T_F, ASK, 500_300, 20, 20, 8, mpid=3)  # 1: only the bid side exists
    msg(250, data.T_A, BID, 500_000, 30, 30, 12)         # 2: joins the best bid
    msg(250, data.T_A, BID, 499_800, 40, 40, 16)         # 3: two ticks behind
    msg(300, data.T_X, BID, 500_000, 5, 25, 12)          # 4: partial cancel of the 2nd in queue
    msg(400, data.T_C, BID, 500_050, 10, 0, 4, printable=0)   # 5: front order executed off-price
    msg(500, data.T_U, BID, 500_100, 7, 7, 20, old=16)   # 6: replace improves the best bid
    msg(900, data.T_E, ASK, 500_300, 20, 0, 8)           # 7: the ask is taken out
    msg(950, data.T_D, BID, 500_000, 25, 0, 12)          # 8
    dtypes = {"ts": np.int64, "type": np.uint8, "side": np.uint8, "price": np.int64, "size": np.int32,
              "remaining": np.int32, "printable": np.uint8, "order_id": np.int64,
              "old_order_id": np.int64, "mpid": np.uint32}
    stream = {k: np.array(v, dtype=dtypes[k]) for k, v in s.items()}
    c = book.encode_canonical(stream)
    assert c["dt"].tolist() == [100, 0, 150, 0, 50, 100, 100, 400, 50]
    assert c["side"].tolist() == [0, 1, 0, 0, 0, 0, 0, 1, 0]
    assert c["price"].tolist() == [500_000, 500_300, 500_000, 499_800, 0, 500_050, 500_100, 0, 0]
    assert c["size"].tolist() == [10, 20, 30, 40, 5, 10, 7, 20, 0]
    assert c["mpid"].tolist() == [0, 3, 0, 0, 0, 0, 0, 0, 0]
    assert c["printable"].tolist() == [1, 1, 1, 1, 1, 0, 1, 1, 1]
    assert c["new_id"].tolist() == [4, 8, 12, 16, 0, 0, 20, 0, 0]
    assert c["off_same"].tolist() == [NO_REF, NO_REF, 0, 2, NO_REF, 0, -1, NO_REF, NO_REF]
    assert c["off_opp"].tolist() == [NO_REF, 3, 3, 5, NO_REF, 3, 2, NO_REF, NO_REF]
    assert c["sub"].tolist() == [0, 0, 0, 0, 0, 50, 0, 0, 0]
    assert c["ref_price"].tolist() == [0, 0, 0, 0, 500_000, 500_000, 499_800, 500_300, 500_000]
    assert c["ref_rank"].tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0]
    assert c["ref_level"].tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 1]
    assert c["ref_off"].tolist() == [0, 0, 0, 0, 0, 0, 2, 0, 1]
    assert c["ref_qlen"].tolist() == [0, 0, 0, 0, 2, 2, 1, 1, 1]
    assert c["ref_rem"].tolist() == [0, 0, 0, 0, 30, 10, 40, 20, 25]
    assert c["ref_age_msgs"].tolist() == [0, 0, 0, 0, 2, 5, 3, 6, 6]
    assert c["ref_age_ns"].tolist() == [0, 0, 0, 0, 50, 300, 250, 800, 700]
    assert book.first_difference(stream, book.decode_canonical(c, c["new_id"])) is None
    assert book.check_derivable(stream)["remaining_DXEC"] == 0


def test_broken_streams_are_rejected():
    stream, _ = random_stream(500, seed=3)
    bad = {k: v.copy() for k, v in stream.items()}
    ref = np.flatnonzero(bad["type"] == data.T_D)[0]
    bad["order_id"][ref] = 987_654_321                                  # nobody has this id
    with pytest.raises(ValueError):
        book.encode_canonical(bad)
    canon = book.encode_canonical(stream)
    canon["ref_rank"][ref] += 50                                        # no such queue position
    with pytest.raises(ValueError):
        book.decode_canonical(canon)


def test_check_derivable_catches_inconsistent_columns():
    stream, _ = random_stream(2000, seed=4)
    assert all(v == 0 for k, v in book.check_derivable(stream).items()
               if k not in ("c_at_resting_price", "live_at_end"))
    bad = {k: v.copy() for k, v in stream.items()}
    i = np.flatnonzero(bad["type"] == data.T_E)[0]
    bad["remaining"][i] += 1
    j = np.flatnonzero(bad["type"] == data.T_D)[0]
    bad["side"][j] ^= 1
    report = book.check_derivable(bad)
    assert report["remaining_DXEC"] == 1 and report["ref_side"] == 1


# ----------------------------------------------------------------------------- features

def test_book_features_show_the_book_before_each_message():
    stream, _ = random_stream(3000, seed=6)
    K = 6
    f = book.book_features(stream, K)
    assert f["best"].shape == (3000, 2) and f["off"].shape == (3000, 2, K)
    assert (f["best"][0] == 0).all() and (f["off"][0] == -1).all()
    for i in np.random.default_rng(0).integers(1, 3000, 60):
        snap = top(book.replay(stream, int(i)), K)                      # book after messages 0..i-1
        for side in (BID, ASK):
            assert f["best"][i, side] == snap[side, 0, 0]
            for k in range(K):
                price, size, count = snap[side, k]
                if price == 0:
                    assert (f["off"][i, side, k], f["size"][i, side, k], f["count"][i, side, k]) == (-1, 0, 0)
                else:
                    assert f["off"][i, side, k] == abs(price // data.TICK - snap[side, 0, 0] // data.TICK)
                    assert (f["size"][i, side, k], f["count"][i, side, k]) == (size, count)
