# Author: Claude Code, 2026-11-30; reviewed-by: unreviewed; see ATTRIBUTION.md
"""lobfid.costtest, the cost-test driver around price_child: which book row is priced at tau, the choice of moments,
the per-moment record, the summary and the pilot's spreads. Session-written modules are tested like core code."""
import math

import numpy as np
from hypothesis import given, strategies as st

from lobfid.costtest import TAU_GRID, gen_row_at, pilot_spread, price_moment, real_row_at, select_moments, summarise

from conftest import books, make_book


def _moment(row, t0=36000.0, side=1, size=50, bucket=0):
    return {"t0": t0, "side_child": side, "size": size, "bucket": bucket, "mid_ref": (int(row[0]) + int(row[2])) / 2.0, "i_plus": 0}


@given(st.lists(st.floats(0.0, 100.0), min_size=1, max_size=30), st.floats(-5.0, 105.0))
def test_real_row_is_the_last_row_at_or_before_t(ts, t):
    times = np.sort(np.asarray(ts))
    rows = np.arange(len(times))
    got = real_row_at(rows, times, t)
    at_or_before = np.flatnonzero(times <= t)
    assert got == (at_or_before[-1] if len(at_or_before) else 0)


def test_generated_row_falls_back_to_the_seed_before_the_first_generated_message():
    rows = np.array([[1], [2], [3]])
    assert gen_row_at(rows, [10.0, 11.0, 12.0], 9.5, fallback="seed") == "seed"
    assert gen_row_at(rows, [10.0, 11.0, 12.0], 10.0, fallback="seed")[0] == 1
    assert gen_row_at(rows, [10.0, 11.0, 12.0], 11.9, fallback="seed")[0] == 2
    assert gen_row_at(rows, [10.0, 11.0, 12.0], 99.0, fallback="seed")[0] == 3


@given(st.lists(st.integers(0, 5000), min_size=0, max_size=60), st.one_of(st.none(), st.integers(1, 40)))
def test_moment_selection_is_deterministic_ordered_and_keeps_only_moments_with_history(i_lasts, max_moments):
    moments = [{"i_last": i, "k": k} for k, i in enumerate(sorted(i_lasts))]
    kept, dropped = select_moments(moments, max_moments)
    again, _ = select_moments(moments, max_moments)
    assert kept == again
    assert dropped == sum(1 for m in moments if m["i_last"] + 1 < 100)
    assert all(m["i_last"] + 1 >= 100 for m in kept)
    assert [m["k"] for m in kept] == sorted(m["k"] for m in kept) and len({m["k"] for m in kept}) == len(kept)
    eligible = len(moments) - dropped
    assert len(kept) == eligible if not max_moments else len(kept) <= max(max_moments, 0) and (eligible == 0 or len(kept) >= 1)
    if max_moments and eligible > max_moments > 1:
        assert kept[0]["k"] == moments[dropped]["k"] and kept[-1]["k"] == moments[-1]["k"]   # the first and the last eligible moment are kept


@given(books(), st.sampled_from([1, -1]), st.integers(1, 300))
def test_a_rollout_that_is_the_real_book_has_zero_error(row, side, size):
    """The same row on both sides of the comparison: cost_gen equals cost_real at every tau (or both are NaN)."""
    real_books = np.stack([row, row, row])
    times = np.array([36000.0, 36005.0, 36050.0])
    m = _moment(row, side=side, size=size)
    rec = price_moment(m, real_books, times, [(list(times), real_books)])
    for tau in TAU_GRID:
        cr, cg = rec["cost_real"][str(tau)], rec["cost_gen"][str(tau)][0]
        assert (math.isnan(cr) and math.isnan(cg)) or cr == cg
        assert rec["filled"][str(tau)][0] in (1.0,) or math.isnan(cg)


def test_the_generated_book_is_read_at_each_tau_and_the_error_sign_is_sim_minus_real():
    tight = make_book(asks=[(50100, 500)], bids=[(50000, 500)])       # spread one tick: a buy of 100 pays 50100
    wide = make_book(asks=[(50300, 500)], bids=[(50000, 500)])        # the ask has moved two ticks up
    real_books = np.stack([tight, tight])
    times = np.array([36000.0, 36100.0])
    m = _moment(tight, side=1, size=100)
    gen_times, gen_rows = [36000.5, 36030.0], np.stack([tight, wide])   # the generated book widens between tau = 10 and tau = 60
    rec = price_moment(m, real_books, times, [(gen_times, gen_rows)])
    half = 10_000.0 * 50.0 / 50050.0
    assert math.isclose(rec["cost_real"]["60.0"], half) and math.isclose(rec["cost_gen"]["10.0"][0], half)
    assert math.isclose(rec["cost_gen"]["60.0"][0], 10_000.0 * 250.0 / 50050.0)
    s = summarise([rec])
    assert s["bucket0_tau10"]["bias_bps"] == 0.0 and s["bucket0_tau60"]["bias_bps"] > 0     # positive: the simulator over-states cost
    assert s["bucket0_tau60"]["n_moments"] == 1 and s["bucket1_tau60"]["n_moments"] == 0 and s["bucket1_tau60"]["mean_abs_bps"] is None


def test_unfilled_children_are_counted_and_left_out_of_the_error():
    thin = make_book(asks=[(50100, 10)], bids=[(50000, 500)])
    deep = make_book(asks=[(50100, 500)], bids=[(50000, 500)])
    m = _moment(deep, side=1, size=100)
    rec = price_moment(m, np.stack([deep]), np.array([36000.0]), [([36000.5], np.stack([thin])), ([36000.5], np.stack([deep]))])
    s = summarise([rec])["bucket0_tau1"]
    assert math.isnan(rec["cost_gen"]["1.0"][0]) and rec["filled"]["1.0"][0] < 1.0
    assert s["n_priced"] == 1 and s["partial_fill_fraction"] == 0.5 and s["bias_bps"] == 0.0


def test_pilot_spread_separates_between_from_within():
    def rec(real, gens):
        return {"cost_real": {str(t): real for t in TAU_GRID}, "cost_gen": {str(t): list(gens) for t in TAU_GRID}}
    sp = pilot_spread([rec(1.0, [2.0, 4.0]), rec(1.0, [6.0, 8.0])])["1"]       # per-moment mean errors 2 and 6; each pair differs by 2
    assert math.isclose(sp["between_moment_sd_bps"], math.sqrt(8.0)) and math.isclose(sp["within_moment_sd_bps"], math.sqrt(2.0))
    assert sp["n_moments_priced"] == 2
    one = pilot_spread([rec(1.0, [2.0])])["60"]
    assert one["between_moment_sd_bps"] is None and one["within_moment_sd_bps"] is None


def test_a_finished_file_is_skipped_only_when_it_was_made_with_the_same_settings(tmp_path):
    import json
    import pytest
    from lobfid.costtest import ZI_SEED_RULE, done_already
    p = tmp_path / "v.json"
    assert not done_already(p, "tf-s800-T1.0-C50", 72, 2, 7, "2020-01-30")                  # no file: not done
    p.write_text('{"n_moments": 72')                                                       # cut short: not done, priced again
    assert not done_already(p, "tf-s800-T1.0-C50", 72, 2, 7, "2020-01-30")
    p.write_text(json.dumps({"n_moments": 72, "test_date": "2020-01-30", "R": 2, "seed": 7}))
    assert done_already(p, "tf-s800-T1.0-C50", 72, 2, 7, "2020-01-30")
    with pytest.raises(ValueError):
        done_already(p, "tf-s800-T1.0-C50", 96, 2, 7, "2020-01-30")                         # another M is never mixed in
    with pytest.raises(ValueError):
        done_already(p, "zi", 72, 2, 7, "2020-01-30")                                       # a zero-intelligence file without the seed rule
    p.write_text(json.dumps({"n_moments": 72, "test_date": "2020-01-30", "R": 2, "seed": 7, "seed_rule": ZI_SEED_RULE}))
    assert done_already(p, "zi", 72, 2, 7, "2020-01-30")
    p.write_text(json.dumps({"n_moments": 72, "test_date": "2020-01-30", "R": 1}))
    assert done_already(p, "never-refills", 72, 2, 7, "2020-01-30")                         # a bracket has no rollouts, R and seed do not apply


def test_a_result_file_is_written_whole_and_listed_in_the_manifest(tmp_path):
    import hashlib
    import json
    from lobfid.costtest import write_result
    row = make_book(asks=[(50100, 500)], bids=[(50000, 500)])
    rec = price_moment(_moment(row), np.stack([row]), np.array([36000.0]), [([36000.5], np.stack([row]))])
    write_result("v", [rec], {"n_moments": 1}, out_dir=tmp_path)
    assert sorted(x.name for x in tmp_path.iterdir()) == [".manifest.lock", "manifest.json", "v.json"]   # no temporary file left behind
    man = json.loads((tmp_path / "manifest.json").read_text())["files"]
    assert man["v.json"] == hashlib.sha256((tmp_path / "v.json").read_bytes()).hexdigest()
