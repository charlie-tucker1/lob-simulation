#!/bin/bash
# Author: Claude Code, 2026-12-01
# Experiment 17: sample one finished run on one day of the scorecard (GPU job). Experiment 17's copy of
# experiments/08_scale_up/remote_eval.sh: the same sampler calls, but the day's bundle comes from test17/<DAYDIR>/, the
# clock-repair value is GIVEN (never fitted here), and everything is written under test17/<DAYDIR>/.
#
#   hf jobs run -d --flavor h200 --timeout 90m -e RUN=ladder_L_5d_2p -e DATE=2020-01-30 -e DAYDIR=test \
#     -e CKPT=runs/ladder_L_5d_2p/ladder_L_5d_2p.pt -e BUNDLE=bundle -e TILT=0.044 \
#     -v hf://buckets/<user>/<bucket>:/mnt/b python:3.12-bookworm bash /mnt/b/code_test17/experiments/17_test_day/t17_gpu.sh
#
# RUN, CKPT   the run and its checkpoint's path in the bucket (read only)
# BUNDLE      bundle (Nasdaq's file as it is) or bundle_dbn (vendor view: the dbn_ runs)
# TILT        the run's existing train-day clock fit: a number, or "bucket" = the tilt of $B/sim/fits/RUN.json (read only).
#             A number that differs from an existing $B/sim/fits/RUN.json stops the job.
# VARIANTS    default "seed0 seed1 tiltfit_seed0 tiltfit_seed1": labels RUN_seed<k> (as trained) and RUN_tiltfit_seed<k>
# EVAL_ARGS   extra sampler arguments for every label (e.g. "--context 4000"); CACHE_GB (default 16)
# BITS=1      afterwards: bits per message on INTC's whole day (t17_bits.py), to test17/<DAYDIR>/bits/RUN.json
# SYMBOLS     (added 2026-12-01 21:55, deviation D1 of the preregistration; unset = every stock, the script as it was)
#             sample only these stocks of each label still to be sampled: for a label in which the sampler itself
#             could not continue one stock. A stock's rollouts do not depend on which other stocks are sampled.
# Reads   $B/code_test17/, $B/test17/<DAYDIR>/<BUNDLE>/, $B/<CKPT>, $B/sim/fits/RUN.json
# Writes  $B/test17/<DAYDIR>/out/<label>/<SYMBOL>/{rollouts.npz,sample.json} + DONE (a finished label is skipped)
set -uo pipefail
B="${BUCKET_DIR:-/mnt/b}"
W="${WORK_DIR:-/work}"
: "${RUN:?}" "${DATE:?}" "${DAYDIR:?}" "${CKPT:?}" "${BUNDLE:?}" "${TILT:?}"
case "$DAYDIR:$DATE" in val:2019-12-30|test:2020-01-30) ;; *) echo "=== DAYDIR and DATE do not belong together"; exit 2;; esac
case "$BUNDLE" in bundle|bundle_dbn) ;; *) echo "=== BUNDLE must be bundle or bundle_dbn"; exit 2;; esac
T="$B/test17/$DAYDIR"
VARIANTS="${VARIANTS:-seed0 seed1 tiltfit_seed0 tiltfit_seed1}"
echo "=== machine"; nproc; free -g | head -2
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ -f "$T/prep.json" ] || { echo "=== $T is not prepared"; exit 1; }
[ -f "$B/$CKPT" ] || { echo "=== $RUN: no checkpoint at $B/$CKPT"; exit 1; }
mkdir -p "$W" "$W/bits"; rm -rf "$W/code" "$W/sim"; cp -r "$B/code_test17" "$W/code" || exit 1; cp -r "$T/$BUNDLE" "$W/sim" || exit 1
python -m pip install --quiet --disable-pip-version-check uv==0.11.14
uv pip install --system --quiet --index-strategy unsafe-best-match -r "$W/code/experiments/08_scale_up/requirements.txt" || exit 1
cd "$W/code" || exit 1
export PYTHONPATH="$W/code" LOBZIP_DATA_DIR="$W/data"
if [ "$TILT" = bucket ]; then
  [ -f "$B/sim/fits/$RUN.json" ] || { echo "=== $RUN: no clock fit at $B/sim/fits/$RUN.json"; exit 1; }
  TILT=$(python -c "import json; print(json.load(open('$B/sim/fits/$RUN.json'))['tilt'])") || exit 1
elif [ -f "$B/sim/fits/$RUN.json" ]; then
  python -c "
import json, sys
t = json.load(open('$B/sim/fits/$RUN.json'))['tilt']
sys.exit(0 if float(t) == float('$TILT') else '=== $RUN: the registered tilt $TILT is not the tilt of sim/fits (' + str(t) + ')')" || exit 1
fi
echo "=== $RUN on $DATE ($BUNDLE): tilt $TILT (the existing train-day fit; nothing is fitted here); variants: $VARIANTS"
cp "$B/$CKPT" "$W/$RUN.pt" || exit 1
sha256sum "$W/$RUN.pt"
fail=0
for v in $VARIANTS; do
  case "$v" in
    tiltfit_seed[0-9]) k="${v#tiltfit_seed}"; label="${RUN}_tiltfit_seed$k"; extra="--time-tilt $TILT";;
    seed[0-9])         k="${v#seed}";         label="${RUN}_seed$k";         extra="";;
    *) echo "=== unknown variant $v"; fail=1; continue;;
  esac
  if [ -f "$T/out/$label/DONE" ]; then echo "=== $label: already in the bucket"; continue; fi
  t0=$(date +%s)
  rm -rf "$W/out/$label"
  # shellcheck disable=SC2086
  python "$W/code/experiments/17_test_day/t17_sample.py" --date "$DATE" --ckpt "$W/$RUN.pt" --pack-dir "$W/sim" --starts "$W/sim/starts_all.json" \
    --out "$W/out" --label "$label" --seed "$k" --cache-gb "${CACHE_GB:-16}" --threads 8 ${EVAL_ARGS:-} $extra ${SYMBOLS:+--symbols $SYMBOLS} \
    || { echo "=== $label: sampling FAILED"; fail=1; continue; }
  mkdir -p "$T/out/$label"
  cp -r "$W/out/$label/." "$T/out/$label/" && date > "$W/DONE" && cp "$W/DONE" "$T/out/$label/DONE"
  echo "=== $label: sampled and copied in $(( $(date +%s) - t0 )) s"
done
if [ "$DAYDIR" = val ]; then      # the proof: this path's rollouts against the existing ones of the same labels (read only)
  labels=""
  for v in $VARIANTS; do case "$v" in tiltfit_seed[0-9]) labels="$labels ${RUN}_$v";; seed[0-9]) labels="$labels ${RUN}_$v";; esac; done
  # shellcheck disable=SC2086
  python "$W/code/experiments/17_test_day/t17_rollcmp.py" --mine "$T/out" --theirs "$B/sim/out" --out "$W/rollcmp_$RUN.json" $labels \
    && mkdir -p "$T/rollcmp" && cp "$W/rollcmp_$RUN.json" "$T/rollcmp/$RUN.json"
fi
if [ "${BITS:-0}" = 1 ] && [ ! -f "$T/bits/$RUN.json" ]; then
  t0=$(date +%s)
  if python "$W/code/experiments/17_test_day/t17_bits.py" --date "$DATE" --ckpt "$W/$RUN.pt" --pack-dir "$W/sim" --out "$W/bits/$RUN.json" --pool-tag "$BUNDLE"; then
    mkdir -p "$T/bits" && cp "$W/bits/$RUN.json" "$T/bits/$RUN.json"; echo "=== $RUN: bits done in $(( $(date +%s) - t0 )) s"
  else
    echo "=== $RUN: bits FAILED (secondary; the rollouts are not affected)"
  fi
fi
rm -f "$W/$RUN.pt"
echo "=== gpu job done; failures: $fail"
exit $fail
