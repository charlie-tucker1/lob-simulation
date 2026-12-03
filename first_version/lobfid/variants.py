# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Variant grid and naming (directive §12.4, §13.4): tf-s<step>-T<temperature>-C<context messages>, zi, never-refills,
fully-refills, realsplit, floor-<i>-<j>, noprefix-s<step>-T<temp>-C<ctx>. The grid is fixed at G3 blind to both metrics."""
from __future__ import annotations

import re

TEMPERATURES = (0.8, 1.0)
CONTEXTS = (50, 100)
BASELINES = ("zi", "never-refills", "fully-refills")   # the directive's three; zi-opp is an extra labelled variant (SPEC S-10, 2026-11-09)
# An optional run tag after the prefix names a training run other than the first of its kind (added 2026-11-21):
# tf-seed2-s800-T1.0-C100. The tag is lower-case letters and digits and never looks like a step ("s800").
RUN_RE = re.compile(r"^(?!s\d+$)[a-z][a-z0-9]*$")
TF_RE = re.compile(r"^(?P<prefix>tf|noprefix)(?:-(?P<run>(?!s\d+-)[a-z][a-z0-9]*))?-s(?P<step>\d+)-T(?P<temp>\d+(?:\.\d+)?)-C(?P<ctx>\d+)$")


def run_tag(run, prefix="tf"):
    """Empty for the runs the G3 grid names (run1, and the one no-prefix run when it is called noprefix); otherwise a hyphen and the run name."""
    if run in (None, "", "run1", prefix):
        return ""
    if not RUN_RE.match(run):
        raise ValueError(f"run name {run!r} cannot be a variant tag: lower-case letters and digits, starting with a letter, not s<digits>")
    return f"-{run}"


def tf_name(step, temperature, context, prefix="tf", run=None):
    return f"{prefix}{run_tag(run, prefix)}-s{int(step)}-T{float(temperature):.1f}-C{int(context)}"


def parse_name(name):
    m = TF_RE.match(name)
    if not m:
        return {"name": name, "is_baseline": name in BASELINES, "family": name}
    run = m["run"] or ("run1" if m["prefix"] == "tf" else m["prefix"])
    return {"name": name, "is_baseline": False, "family": m["prefix"], "run": run, "step": int(m["step"]), "temperature": float(m["temp"]), "context": int(m["ctx"])}


def grid(checkpoint_steps, temperatures=TEMPERATURES, contexts=CONTEXTS, prefix="tf"):
    """5 checkpoints x 2 temperatures x 2 contexts = 20 transformer variants, plus the three baselines = 23 points."""
    names = [tf_name(s, t, c, prefix) for s in checkpoint_steps for t in temperatures for c in contexts]
    return names + list(BASELINES)
