"""lobzip.budget: count cells, column representations, the entropy ladder, analysis kernels."""
import numpy as np
import pytest

from conftest import random_stream
from lobzip import ac, book, data
from lobzip.budget import GROUPS, analysis, columns, kt, ladder, touch_changed


# ----------------------------------------------------------------------------- kt

def test_kt_cell_is_add_one_half():
    cells = kt.new_cells(4)
    assert kt.cell_p16(cells, 2) == 32768                     # a fresh cell says 1/2
    cells[4], cells[5] = 3, 1                                 # n0 = 3, n1 = 1: (1 + 1/2) / 5 = 0.3
    assert kt.cell_p16(cells, 2) == int(0.3 * 65536)


def test_kt_codelength_by_hand():
    # bits 0, 0, 1 in one context: P = 1/2 * 3/4 * 1/6 = 1/16, so exactly 4 bits
    cost = kt.tree_cost(np.array([0, 0, 1]), nbits=1)
    assert cost == pytest.approx([1.0, np.log2(4 / 3), np.log2(6)], abs=2e-4)
    assert cost.sum() == pytest.approx(4.0, abs=3e-4)


def test_kt_limit_halves_the_counts():
    st, buf = np.zeros(8, np.int64), np.zeros(1, np.uint8)
    cells, acc = kt.new_cells(1), np.zeros(1)
    for _ in range(9):
        kt.code_bit(kt.COST, st, buf, cells, 0, 1, 8, acc, 0)
    assert cells.tolist() == [0, 4]                           # 9 ones exceed the limit 8: (0, 9) -> (0, 4)
    with pytest.raises(IndexError):
        kt.code_bit(kt.COST, st, buf, cells, 1, 1, 8, acc, 0)


def _roundtrip(values, coder):
    """Encode `values` with coder(mode, st, buf, cells, v, acc), decode, return (decoded, bytes, bits)."""
    st, buf = ac.new_encoder(64 * len(values) + 64)
    cells, acc = kt.new_cells(2 * kt.UINT_CELLS), np.zeros(1)
    for v in values:
        coder(kt.ENCODE, st, buf, cells, int(v), acc)
    size = ac.finish_encoder(st, buf)
    code = buf[:size].copy()
    st2, cells2, acc2 = ac.new_decoder(code), kt.new_cells(2 * kt.UINT_CELLS), np.zeros(1)
    out = [coder(kt.DECODE, st2, code, cells2, -12345, acc2) for _ in values]      # the value argument is ignored
    assert acc2[0] == pytest.approx(acc[0])
    return out, size, acc[0]


@pytest.mark.parametrize("limit", [0, 16])
def test_kt_codes_decode_and_cost_matches_the_file(limit):
    rng = np.random.default_rng(5)
    vals = np.concatenate([rng.geometric(0.3, 3000) - 1, rng.integers(0, 2**40, 50), [0, 14, 15, 16, 2**61]])
    for coder in (lambda m, st, buf, c, v, acc: kt.code_uint(m, st, buf, c, 0, v, limit, acc, 0),
                  lambda m, st, buf, c, v, acc: kt.code_small(m, st, buf, c, 0, kt.UINT_CELLS, v, limit, acc, 0),
                  lambda m, st, buf, c, v, acc: kt.code_raw(m, st, buf, 62, v, acc, 0)):
        out, size, bits = _roundtrip(vals, coder)
        assert out == vals.tolist()
        assert abs(size - bits / 8) < 2.5                     # the file is the summed cost, within the coder's last bytes
    small = rng.integers(0, 32, 2000)
    out, size, bits = _roundtrip(small, lambda m, st, buf, c, v, acc: kt.code_tree(m, st, buf, c, 64, 5, v, limit, acc, 0))
    assert out == small.tolist() and abs(size - bits / 8) < 2.5


def test_kt_array_costs_and_plugin_entropy():
    rng = np.random.default_rng(6)
    ctx = rng.integers(0, 3, 20000)
    sym = (rng.random(20000) < np.array([0.1, 0.5, 0.9])[ctx]).astype(np.int64)
    with_ctx = kt.tree_cost(sym, ctx, nbits=1).mean()
    without = kt.tree_cost(sym, nbits=1).mean()
    assert with_ctx < without - 0.3
    # the prequential code pays a little for learning; the plug-in entropy does not
    assert kt.plugin_entropy(sym, ctx) < with_ctx < kt.plugin_entropy(sym, ctx) + 0.01
    v = rng.geometric(0.05, 5000) - 1
    assert kt.small_cost(v).sum() == pytest.approx(kt.small_cost(v, np.zeros(5000, np.int64), np.zeros(5000, np.int64)).sum())
    assert 0 < kt.uint_cost(v).mean() < 8
    with pytest.raises(ValueError):
        kt.small_cost(np.array([3, -1]))


# ----------------------------------------------------------------------------- columns

@pytest.mark.parametrize("seed", [30, 31])
def test_column_representations_are_invertible(seed):
    s, _ = random_stream(5000, seed)
    assert book.streams_equal(s, columns.undelta_columns(columns.delta_columns(s)))
    assert b"".join(columns.raw_columns(s).values()).__len__() == len(data.packed_bytes(s))
    c = book.encode_canonical(s)
    cols = columns.canon_columns(c, "A")
    assert set(columns.CANON_GROUP) == set(cols)
    c2, ids = columns.canon_from_columns(cols)
    assert book.first_difference(s, book.decode_canonical(c2, ids, mode="relative")) is None
    cols_b = columns.canon_columns(c, "B")
    c3, none = columns.canon_from_columns(cols_b)
    assert none is None
    assert book.first_difference(book.relabel_ids(s), book.decode_canonical(c3, mode="relative")) is None
    assert all(v.dtype.kind == "u" for v in cols.values())


def test_zigzag_and_narrow():
    v = np.array([0, -1, 1, -2, 2, -2**40, 2**40])
    assert columns.zigzag(v)[:5].tolist() == [0, 1, 2, 3, 4]
    assert columns.unzigzag(columns.zigzag(v)).tolist() == v.tolist()
    assert columns.narrow(np.array([0, 255])).dtype == np.uint8
    assert columns.narrow(np.array([0, 256])).dtype == np.dtype("<u2")
    assert columns.narrow(np.array([2**32])).dtype == np.dtype("<u8")


# ----------------------------------------------------------------------------- ladder

@pytest.mark.parametrize("rung", ladder.RUNGS)
def test_ladder_decodes_exactly_on_random_streams(rung):
    s, _ = random_stream(4000, 40 + rung)
    for track, limit in (("B", 0), ("A", 64)):
        blob, bits, chg = ladder.compress(s, rung, track, limit, return_bits=True)
        back = ladder.decompress(blob, track, limit)
        want = s if track == "A" else book.relabel_ids(s)
        assert book.first_difference(want, back) is None
        assert bits.shape == (len(s["ts"]), 8) and bits.dtype == np.float32 and (bits >= 0).all()
        assert abs((len(blob) - 9) - bits.sum(dtype=np.float64) / 8) < 2.5
        cost_bits, chg2 = ladder.cost(s, rung, track, limit)
        assert np.array_equal(bits, cost_bits) and np.array_equal(chg, chg2)
        if track == "B":
            assert not bits[:, GROUPS.index("id")].any()
            assert np.array_equal(chg.astype(bool), touch_changed(s))


def test_ladder_is_causal_across_messages():
    # the bits of the first m messages do not depend on what comes after them
    s, _ = random_stream(5000, 50)
    full, _ = ladder.cost(s, 4, "A", 64, 256)
    m = 3000
    head = {k: v[:m] for k, v in s.items()}
    part, _ = ladder.cost(head, 4, "A", 64, 256)
    assert np.array_equal(full[:m], part)


def test_ladder_track_a_adds_only_id_bits():
    s, _ = random_stream(4000, 51)
    a, _ = ladder.cost(s, 4, "A")
    b, _ = ladder.cost(s, 4, "B")
    assert np.array_equal(a[:, :7], b[:, :7])
    new = (s["type"] <= data.T_F) | (s["type"] == data.T_U)
    assert (a[new, 7] > 0).all() and not a[~new, 7].any()


def test_ladder_rejects_garbage_and_wrong_settings():
    s, _ = random_stream(3000, 52)
    blob = ladder.compress(s, 4, "B", 64)
    for bad in (blob[:9] + bytes(len(blob) - 9), blob[:200] + bytes(b ^ 0x5A for b in blob[200:])):
        try:
            out = ladder.decompress(bad, "B", 64)
        except ValueError:
            continue
        assert book.first_difference(book.relabel_ids(s), out) is not None
    with pytest.raises(ValueError):
        ladder.cost(s, 5)
    with pytest.raises(ValueError):
        ladder.cost(s, 4, track="C")


def test_ladder_details_and_truncated_time():
    s, _ = random_stream(4000, 53)
    det = {}
    bits, _ = ladder.cost(s, 4, details=det)
    assert sum(det["time_parts_bits"].values()) == pytest.approx(bits[:, 0].sum(dtype=np.float64), rel=1e-5)
    # in-sample entropy of the same decisions is below the prequential cost, group by group
    assert all(p <= c + 1e-6 for p, c in zip(det["plugin_bits"], bits.sum(0, dtype=np.float64)))
    s2 = dict(s)
    s2["ts"] = s["ts"] // 1000
    lossy, _ = ladder.cost(s2, 4, unit=1000)
    assert lossy[:, 0].sum() < bits[:, 0].sum()


def test_ladder_on_a_real_day(have_data):
    s = data.load_stream("SIRI", "2019-12-30")
    blob = ladder.compress(s, 4, "B", 64, 256)
    assert book.first_difference(book.relabel_ids(s), ladder.decompress(blob, "B", 64, 256)) is None
    assert 8 * len(blob) / len(s["ts"]) < 31                   # measured: 28.7 bits per message


@pytest.mark.parametrize("rung", [0, 1, 2, 3])
def test_lower_rungs_are_real_codes_on_a_real_day(have_data, rung):
    # rungs 0 to 3 are reported as ideal codelengths; they must be decodable files too
    s = data.load_stream("SIRI", "2019-12-30")
    blob, bits, _ = ladder.compress(s, rung, "B", 64, 256, return_bits=True)
    assert book.first_difference(book.relabel_ids(s), ladder.decompress(blob, "B", 64, 256)) is None
    assert abs((len(blob) - 9) - bits.sum(dtype=np.float64) / 8) < 2.5


# ----------------------------------------------------------------------------- analysis

def test_recency_ranks_against_brute_force():
    s, _ = random_stream(1500, 60)
    r = analysis.recency_ranks(s)
    live = {}                                                  # order id -> (side, index of the adding message)
    for i in range(len(s["ts"])):
        t, oid = int(s["type"][i]), int(s["order_id"][i])
        if t <= data.T_F:
            live[oid] = (int(s["side"][i]), i)
            continue
        old = int(s["old_order_id"][i]) if t == data.T_U else oid
        side, added = live[old]
        newer = [sd for sd, a in live.values() if a > added]
        assert r["rank_side"][i] == sum(1 for sd in newer if sd == side)
        assert r["rank_all"][i] == len(newer)
        assert r["live_all"][i] == len(live)
        if t == data.T_U:
            del live[old]
            live[oid] = (side, i)
        elif t == data.T_D or s["remaining"][i] == 0:
            del live[old]


def test_dt_bit_tables_and_deficit():
    dt = np.array([0, 1, 5, 5, 6, 1024 + 512])
    bits, top6 = analysis.dt_bit_tables(dt, np.zeros(6, np.int64))
    assert bits.sum() == 0 + 0 + 2 + 2 + 2 + 10                # one count per mantissa bit of each positive gap
    assert bits[0, 2, 0].tolist() == [1, 2]                    # octave 2 (4..7): lowest bit is 1 for 5, 5 and 0 for 6
    assert top6[0, 10, 32] == 1                                # 1536 = 2^10 + 512: top mantissa bit set
    n, d = analysis.entropy_deficit(np.array([[5, 5], [10, 0], [0, 0]]))
    assert n.tolist() == [10, 10, 0] and d == pytest.approx([0, 10, 0])


def test_lifetime_expert_mixture_is_never_much_worse():
    rng = np.random.default_rng(7)
    life = np.where(rng.random(4000) < 0.5, 30_000_000 + rng.integers(0, 3, 4000), rng.integers(1, 2**34, 4000))
    cost1 = np.full(4000, 24.0)
    cost2, total, mixed = analysis.lifetime_expert(life, np.full(4000, 2), np.zeros(4000, np.int64), cost1)
    assert mixed.sum() < cost1.sum() - 4000                    # the 30 ms timer is found
    assert (mixed <= np.minimum(cost1, cost2) + 12).all()      # a mixture loses at most -log2 of its weight
    assert (total >= np.minimum(cost1, cost2)).all()
