# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""lobfid.bench (directive §9.4, §9.12, §10.2): layout, the empty-stream rule, equal n, the scores.json schema."""
import json

import pytest

from lobfid.bench import SCORE_NAMES, assemble_layout, apply_floor_units, check_equal_n, empty_stream_entry, run_scores, validate_scores


def _touch(d, names):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_text("1,1,1,1,1,1\n")
    return [d / n for n in names]


def test_assembled_layout(tmp_path):
    real = _touch(tmp_path / "seg" / "real", ["INTC_2019-12-30_message_real_id_00001.csv", "INTC_2019-12-30_orderbook_real_id_00001.csv"])
    cond = _touch(tmp_path / "seg" / "cond", ["INTC_2019-12-30_message_real_id_00001.csv", "INTC_2019-12-30_orderbook_real_id_00001.csv"])
    gen = _touch(tmp_path / "gen", ["INTC_2019-12-30_message_real_id_00001_gen_id_0.csv", "INTC_2019-12-30_orderbook_real_id_00001_gen_id_0.csv"])
    lay = assemble_layout(tmp_path / "bench", "tf-s1-T1.0-C100", "INTC", "2019-12-30", real, gen, cond)
    base = tmp_path / "bench" / "tf-s1-T1.0-C100" / "INTC" / "2019-12-30"
    assert lay["real_dir"] == base / "data_real" and lay["gen_dir"] == base / "data_gen" and lay["cond_dir"] == base / "data_cond"
    assert sorted(p.name for p in lay["real_dir"].iterdir()) == sorted(p.name for p in real)
    assert sorted(p.name for p in lay["gen_dir"].iterdir()) == sorted(p.name for p in gen)
    assert all(p.is_symlink() or p.is_file() for p in lay["real_dir"].iterdir())


def test_empty_stream_rule_never_invokes_the_loader(tmp_path):
    real = _touch(tmp_path / "r", ["INTC_2019-12-30_message_real_id_00001.csv", "INTC_2019-12-30_orderbook_real_id_00001.csv"])
    cond = _touch(tmp_path / "c", ["INTC_2019-12-30_message_real_id_00001.csv", "INTC_2019-12-30_orderbook_real_id_00001.csv"])
    lay = assemble_layout(tmp_path / "bench", "never-refills", "INTC", "2019-12-30", real, [], cond)
    calls = []

    def fake_runner(**kw):
        calls.append(kw)
        return {}

    out = tmp_path / "scores.json"
    s = run_scores(lay, variant="never-refills", period="2019-12-30", out_path=out, runner=fake_runner)
    assert calls == []
    assert s["degenerate"] == "empty-stream"
    assert all(v["l1"] == 1.0 and v["w1"] is None for v in s["scores"].values())
    assert json.loads(out.read_text())["degenerate"] == "empty-stream"


def test_equal_n_enforced(tmp_path):
    real = _touch(tmp_path / "r", [f"INTC_2019-12-30_message_real_id_{i:05d}.csv" for i in (1, 2)] + [f"INTC_2019-12-30_orderbook_real_id_{i:05d}.csv" for i in (1, 2)])
    gen = _touch(tmp_path / "g", ["INTC_2019-12-30_message_real_id_00001_gen_id_0.csv", "INTC_2019-12-30_orderbook_real_id_00001_gen_id_0.csv"])
    lay = assemble_layout(tmp_path / "bench", "zi", "INTC", "2019-12-30", real, gen, [])
    with pytest.raises(ValueError):
        check_equal_n(lay["real_dir"], lay["gen_dir"])


def test_scores_schema_parses_and_floor_units_null_before_a_floor_exists():
    e = empty_stream_entry("fully-refills", "2019-12-30", n_real=5)
    validate_scores(e)
    assert len(SCORE_NAMES) == 23 and set(e["scores"]) == set(SCORE_NAMES)
    assert all(v["l1_floor_units"] is None and v["w1_floor_units"] is None for v in e["scores"].values())
    assert e["aggregate"]["l1_mean_floor_units"] is None
    floor = {"scores": {n: {"l1_median": 0.5, "w1_median": 0.25} for n in SCORE_NAMES}}
    e2 = apply_floor_units(e, floor)
    assert all(v["l1_floor_units"] == 2.0 for v in e2["scores"].values())
    validate_scores(e2)
    bad = dict(e)
    bad.pop("lobbench_hash")
    with pytest.raises(ValueError):
        validate_scores(bad)
