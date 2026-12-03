#!/bin/bash
# Author: Claude Code, 2026-12-01
# Experiment 17: convert and score rollouts of one day on a rented CPU machine. Experiment 17's copy of
# experiments/08_scale_up/remote_score.sh: the same steps, with the day's score bundle and all outputs under test17/<DAYDIR>/.
#
#   hf jobs run -d --flavor cpu-xl --timeout 60m -e DAYDIR=test -e "LABELS=ladder_L_5d_2p_seed0" -e WORKERS=17 \
#     -v hf://buckets/<user>/<bucket>:/mnt/b python:3.11-bookworm bash /mnt/b/code_test17/experiments/17_test_day/t17_score.sh
#
# Reads   $B/test17/<DAYDIR>/score_bundle/ and $B/test17/<DAYDIR>/<IN>/<label>/<SYMBOL>/{rollouts.npz,sample.json}
#         IN = out (models; the default) or real (the real-data labels real_as_generated and real_next400)
# Writes  $B/test17/<DAYDIR>/scores/<label>.tar and, LAST, <label>.json; a label that has the .json is skipped
set -uo pipefail
B="${BUCKET_DIR:-/mnt/b}"
W="${WORK_DIR:-/work}"
: "${LABELS:?}" "${DAYDIR:?}"
case "$DAYDIR" in val|test) ;; *) echo "=== DAYDIR must be val or test"; exit 2;; esac
T="$B/test17/$DAYDIR"
WORKERS="${WORKERS:-$(nproc)}"
echo "=== machine: $(nproc) CPUs"; free -g 2>/dev/null | head -2
t0=$(date +%s)
mkdir -p "$W"; rm -rf "$W/score_bundle"; mkdir -p "$W/score_bundle"
for f in code.tar.gz lob_bench.tar.gz data.tar.gz requirements.txt MANIFEST.json; do
  cp "$T/score_bundle/$f" "$W/score_bundle/$f" || { echo "=== no $f in $T/score_bundle"; exit 1; }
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
"$W/venv/bin/python" remote_score.py labels --in "$T/${IN:-out}" --work "$W" --scores "$T/scores" --workers "$WORKERS" $LABELS
rc=$?
echo "=== scoring done in $(( $(date +%s) - t0 )) s; labels with a failure: $rc"
exit $rc
