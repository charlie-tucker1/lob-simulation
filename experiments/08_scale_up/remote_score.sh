#!/bin/bash
# Author: Claude Code, 2026-12-01
# Convert and score the simulation scorecard's rollouts on a remote CPU machine (no GPU, no laptop).
#
#   hf jobs run -d --flavor cpu-xl --timeout 3h -e "LABELS=ladder_XL_5d_2p_seed0 ladder_XL_5d_2p_seed1" -e WORKERS=17 \
#     -v <bucket>:/mnt/b python:3.11-bookworm \
#     bash /mnt/b/code/experiments/08_scale_up/remote_score.sh
#
# Reads   $B/sim/score_bundle/{code.tar.gz,lob_bench.tar.gz,data.tar.gz,requirements.txt,MANIFEST.json}
#         (made by experiments/12_sim_scorecard/make_score_bundle.py) and $B/sim/out/<label>/<SYMBOL>/{rollouts.npz,sample.json}
# Writes  $B/sim/scores/<label>.tar   one file per label: every symbol's scores.json, sample.json and wrapper log, and summary.json
#         $B/sim/scores/<label>.json  the summary over symbols, LAST; a label that has it is skipped
# WORKERS (default: all CPUs) symbols are scored at the same time, one core each. A symbol that fails is
# reported in the summary and does not stop the others; the job's exit code is then 1.
# All work is on local disk ($W); the bucket only sees whole files copied in and out.
# The benchmark's interpreter is Python 3.11 (the bundle's MANIFEST says so; the laptop's is 3.11.15): the
# image python:3.11-bookworm has one; on another image uv fetches it. A label is scored only when the
# sampling job has left its DONE file. Bring the tars home with experiments/12_sim_scorecard/pull_scores.py.
# In one job with the sampling (same machine): give this script its own WORK_DIR (it uses in/, out/, gen/, bench/,
# venv/ and score_bundle/ under it), IN_DIR=<the sampler's --out folder> and REQUIRE_DONE=0; SCORES_DIR may be
# the bucket or a local folder. It touches nothing outside WORK_DIR, SCORES_DIR and (read only) IN_DIR.
set -uo pipefail
B="${BUCKET_DIR:-/mnt/b}"
W="${WORK_DIR:-/work}"
: "${LABELS:?}"
WORKERS="${WORKERS:-$(nproc)}"
echo "=== machine: $(nproc) CPUs"; free -g 2>/dev/null | head -2
t0=$(date +%s)
mkdir -p "$W"; rm -rf "$W/score_bundle"; mkdir -p "$W/score_bundle"
for f in code.tar.gz lob_bench.tar.gz data.tar.gz requirements.txt MANIFEST.json; do
  cp "$B/sim/score_bundle/$f" "$W/score_bundle/$f" || { echo "=== no $f in $B/sim/score_bundle"; exit 1; }
done
cd "$W/score_bundle" || exit 1
for t in code lob_bench data; do tar -xzf "$t.tar.gz" || { echo "=== $t.tar.gz does not unpack"; exit 1; }; done
PYV=$(grep -o '"python": "[0-9]*\.[0-9]*' MANIFEST.json | cut -d'"' -f4)      # 3.11: the image's own if it has one, else uv fetches it
if ! command -v uv >/dev/null; then
  python -m pip install --quiet --disable-pip-version-check uv==0.11.14 || python3 -m pip install --quiet --disable-pip-version-check uv==0.11.14 || exit 1
fi
uv venv --quiet --python "$PYV" "$W/venv" || { echo "=== no Python $PYV"; exit 1; }
uv pip install --quiet --python "$W/venv/bin/python" -r requirements.txt || { echo "=== the packages did not install"; exit 1; }
"$W/venv/bin/python" remote_score.py verify || exit 1
echo "=== bundle unpacked and packages installed in $(( $(date +%s) - t0 )) s; scoring with $WORKERS workers"
# shellcheck disable=SC2086
"$W/venv/bin/python" remote_score.py labels --in "${IN_DIR:-$B/sim/out}" --work "$W" --scores "${SCORES_DIR:-$B/sim/scores}" --workers "$WORKERS" \
    $([ "${REQUIRE_DONE:-1}" = 0 ] && echo --no-done) $LABELS
rc=$?
echo "=== scoring done in $(( $(date +%s) - t0 )) s; labels with a failure: $rc"
exit $rc
