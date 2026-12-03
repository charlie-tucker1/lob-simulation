# Author: Claude Code, 2026-11-21; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Variant names (SPEC §12.4): the G3 grid's names are unchanged by the run tag added 2026-11-21, and every name
round-trips through parse_name."""
import pytest

from lobfid.variants import BASELINES, grid, parse_name, tf_name


def test_grid_names_are_the_g3_names():
    names = grid([800, 1600, 2400, 3200, 4000])
    assert len(names) == 23 and names[-3:] == list(BASELINES)
    assert names[0] == "tf-s800-T0.8-C50" and "tf-s4000-T1.0-C100" in names


@pytest.mark.parametrize("run,prefix,expected", [
    (None, "tf", "tf-s800-T1.0-C100"), ("run1", "tf", "tf-s800-T1.0-C100"), ("seed2", "tf", "tf-seed2-s800-T1.0-C100"),
    ("small", "tf", "tf-small-s800-T1.0-C100"), ("noprefix", "noprefix", "noprefix-s800-T1.0-C100"), ("np2", "noprefix", "noprefix-np2-s800-T1.0-C100")])
def test_run_tag_and_round_trip(run, prefix, expected):
    name = tf_name(800, 1.0, 100, prefix=prefix, run=run)
    assert name == expected
    info = parse_name(name)
    assert not info["is_baseline"] and info["step"] == 800 and info["temperature"] == 1.0 and info["context"] == 100 and info["family"] == prefix
    assert info["run"] == (run if run not in (None, "run1") else "run1")
    assert tf_name(info["step"], info["temperature"], info["context"], prefix=info["family"], run=info["run"]) == name


@pytest.mark.parametrize("bad", ["s800", "Seed2", "2nd", "a-b", "a.b"])
def test_run_names_that_would_be_ambiguous_are_refused(bad):
    with pytest.raises(ValueError):
        tf_name(800, 1.0, 100, run=bad)


def test_baselines_are_not_token_models():
    for b in BASELINES:
        assert parse_name(b)["is_baseline"]
    assert not parse_name("zi-opp")["is_baseline"] and "step" not in parse_name("zi-opp")
