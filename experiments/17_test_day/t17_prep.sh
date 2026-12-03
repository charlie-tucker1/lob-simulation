#!/bin/bash
# Author: Claude Code, 2026-12-01
# Experiment 17: one day of the 400-message scorecard made in the cloud from the raw Nasdaq file (CPU job).
#
#   hf jobs run -d --flavor cpu-xl --timeout 90m -e DATE=2019-12-30 -e DAYDIR=val \
#     -v hf://buckets/<user>/<bucket>:/mnt/b python:3.12-bookworm bash /mnt/b/code_test17/experiments/17_test_day/t17_prep.sh
#
# DAYDIR=val  DATE=2019-12-30   the proof: the raw file is the bucket's raw/12302019... (read only), or with FETCH=1 it is
#                               fetched from Nasdaq into test17/raw_val/ like the test day's; afterwards t17_compare.py
#                               compares everything with the existing bundles (read only). FORCE=1 makes the day again.
# DAYDIR=test DATE=2020-01-30   the test day: the raw file is fetched from Nasdaq into test17/raw/ (this experiment's
#                               own folder) and checked against raw_checksums.json
# Reads   $B/code_test17/, $B/sim/score_bundle/ (benchmark files, taken over unchanged), and for val $B/raw, $B/sim/bundle*
# Writes  only under $B/test17/
set -uo pipefail
B="${BUCKET_DIR:-/mnt/b}"
W="${WORK_DIR:-/work}"
: "${DATE:?}" "${DAYDIR:?}"
case "$DAYDIR:$DATE" in val:2019-12-30|test:2020-01-30) ;; *) echo "=== DAYDIR and DATE do not belong together"; exit 2;; esac
T="$B/test17/$DAYDIR"
echo "=== machine"; nproc; free -g | head -2; df -h / | tail -1
mkdir -p "$W/raw"; rm -rf "$W/code"; cp -r "$B/code_test17" "$W/code" || exit 1
python -m pip install --quiet --disable-pip-version-check uv==0.11.14 || exit 1
uv pip install --system --quiet -r "$W/code/experiments/17_test_day/requirements-prep.txt" || exit 1
cd "$W/code/experiments/17_test_day" || exit 1
export PYTHONPATH="$W/code" LOBZIP_DATA_DIR="$W/data" LOBZIP_RAW_DIR="$W/raw"
SUMS="$W/code/experiments/08_scale_up/raw_checksums.json"
t0=$(date +%s)
if [ ! -f "$T/prep.json" ] || { [ "$DAYDIR" = val ] && [ "${FORCE:-0}" = 1 ]; }; then      # FORCE=1: the validation-day proof once more
  if [ "$DAYDIR" = val ] && [ "${FETCH:-0}" = 1 ]; then      # the proof of the fetch itself: the validation day from Nasdaq, as the test day will be
    NAME=12302019.NASDAQ_ITCH50.gz
    python t17_fetch.py --date "$DATE" --dest "$W/raw" --bucket-raw "$B/test17/raw_val" --checksums "$SUMS" || { echo "=== fetch FAILED"; exit 1; }
    echo "=== $NAME fetched from Nasdaq and checked ($(( $(date +%s) - t0 )) s)"
  elif [ "$DAYDIR" = val ]; then
    NAME=12302019.NASDAQ_ITCH50.gz
    cp "$B/raw/$NAME" "$W/raw/$NAME" || exit 1
    want=$(python -c "import json; print(json.load(open('$SUMS'))['files']['$NAME']['sha256'])")
    have=$(sha256sum "$W/raw/$NAME" | cut -d' ' -f1)
    [ "$want" = "$have" ] || { echo "=== $NAME: sha256 $have is not the recorded $want"; exit 1; }
    echo "=== $NAME copied from the bucket, sha256 as recorded ($(( $(date +%s) - t0 )) s)"
  else
    NAME=01302020.NASDAQ_ITCH50.gz
    python t17_fetch.py --date "$DATE" --dest "$W/raw" --bucket-raw "$B/test17/raw" --checksums "$SUMS" || { echo "=== fetch FAILED"; exit 1; }
    echo "=== $NAME fetched and checked ($(( $(date +%s) - t0 )) s)"
  fi
  python t17_prep.py --date "$DATE" --raw "$W/raw/$NAME" --old-score-bundle "$B/sim/score_bundle" --out "$T" --work "$W/prep" \
    || { echo "=== prep FAILED"; exit 1; }
else
  echo "=== $T/prep.json exists: the day is prepared"
fi
rc=0
if [ "$DAYDIR" = val ]; then
  python t17_compare.py --mine "$T" --bundle "$B/sim/bundle" --bundle-dbn "$B/sim/bundle_dbn" --score-bundle "$B/sim/score_bundle" \
    --out "$W/compare.json" --work "$W/cmp"; rc=$?
  cp "$W/compare.json" "$T/compare.json"
fi
echo "=== prep job done in $(( $(date +%s) - t0 )) s; exit $rc"
exit $rc
