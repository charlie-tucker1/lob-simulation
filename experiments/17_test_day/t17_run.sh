#!/bin/bash
# Author: Claude Code, 2026-12-01
# Experiment 17 (the one test-day evaluation): the laptop's driver. The laptop only starts cloud jobs, waits and
# copies small files; nothing of a day is sampled, scored or packed here.
#
#   t17_run.sh ship                       the code (lobzip, this folder, experiment 08's requirements) -> bucket code_test17/
#   t17_run.sh prep  val|test             the day's bundles, made in the cloud from the raw file (test: fetched from Nasdaq)
#   t17_run.sh real  val|test             score the real-data labels (real_next400, real_as_generated)
#   t17_run.sh eval  val|test RUN ...     sample each run (as trained and with its existing clock fit, seeds 0 and 1), score
#       VARIANTS="seed0 tiltfit_seed1"    (optional) only these variants of each run
#       SYMBOLS="INTC MSFT ..."           (optional, deviation D1) only these stocks, for a label the sampler could not finish
#   t17_run.sh conditional                the three overnight runs on the TEST day, each only if its checkpoint and its
#                                         clock fit were in the bucket by 07:00 EST on 2026-12-02; then the tables
#   t17_run.sh pull  val|test             scores, bits and facts -> data/test17/<day>/
#   t17_run.sh table                      RESULTS.md and results.json from what has been pulled
#
# Every step is skipped when its output is in the bucket, so a command can be started again; a job that failed for a
# technical reason is started again by the same command with the same arguments.
# Jobs are logged in jobs.tsv; every command that reads TEST-day data is logged in ACCESS_LOG.md.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT" || exit 1
BK="${HF_BUCKET:?set HF_BUCKET to the storage bucket, <user>/<bucket>}"
PY="$ROOT/.venv/bin/python"
DATA="$ROOT/data/test17"
LOG="$DATA/logs/driver.log"
mkdir -p "$DATA/logs"
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
date_of() { case "$1" in val) echo 2019-12-30;; test) echo 2020-01-30;; *) echo "day must be val or test" >&2; exit 2;; esac; }
in_bucket() {   # is file $2 in the bucket folder $1? A listing call that hangs or fails is tried again (it hung once, 2026-12-01 21:59)
  local out k
  for k in 1 2 3; do
    if out=$(timeout 120 hf buckets list "$BK/$1" 2>/dev/null); then echo "$out" | grep -q " $1/$2\$"; return; fi
    sleep 5
  done
  return 1
}
access() {   # every command that reads test-day data, with its time
  ( flock 9; echo "| $(date '+%Y-%m-%d %H:%M:%S') | $* |" >> "$HERE/ACCESS_LOG.md" ) 9> "$DATA/logs/.access.lock"
}
reg() { "$PY" -c "
import json, sys
r = json.load(open('$HERE/registered.json'))['runs'].get(sys.argv[1])
if r is None: sys.exit('not a registered run: ' + sys.argv[1])
print(r[sys.argv[2]])" "$1" "$2"; }

job() {      # job DAY FLAVOR TIMEOUT IMAGE SCRIPT WHAT ENV...: start a job, wait for it, echo its end state
  local day="$1" flavor="$2" to="$3" image="$4" script="$5" what="$6"; shift 6
  local envs=(); for e in "$@"; do envs+=(-e "$e"); done
  local id out
  out=$(timeout 300 hf jobs run -d --flavor "$flavor" --timeout "$to" "${envs[@]}" -v "hf://buckets/$BK:/mnt/b" "$image" \
        bash "/mnt/b/code_test17/experiments/17_test_day/$script" 2>&1)
  id=$(echo "$out" | grep -oE "ID: [0-9a-f]+" | cut -d' ' -f2)
  [ -z "$id" ] && { echo "$(date '+%m-%d %H:%M:%S') NOT STARTED ($script $*): $out" >> "$LOG"; echo "NOT STARTED"; return 1; }
  ( flock 9; printf '%s\tstart\t%s\t%s\t%s\t%s\t%s\n' "$id" "$(date +%s)" "$flavor" "$day" "$what" "$script $*" >> "$HERE/jobs.tsv" ) 9> "$DATA/logs/.jobs.lock"
  echo "$(date '+%m-%d %H:%M:%S') job $id ($flavor; $script $*)" >> "$LOG"
  [ "$day" = test ] && access "cloud job $id ($flavor): $script $*"
  local stage=""
  while :; do
    stage=$(timeout 120 hf jobs inspect "$id" 2>/dev/null | grep -oE '"stage": "[A-Z]+"' | grep -oE '[A-Z]{4,}')
    case "$stage" in COMPLETED|ERROR|CANCELED|CANCELLED|DELETED) break;; esac
    sleep 30
  done
  ( flock 9; printf '%s\tend\t%s\t%s\n' "$id" "$(date +%s)" "$stage" >> "$HERE/jobs.tsv" ) 9> "$DATA/logs/.jobs.lock"
  timeout 180 hf jobs logs "$id" > "$DATA/logs/job_$id.log" 2>&1
  echo "$stage"
}

ship() {
  local S="$DATA/ship"
  rm -rf "$S"; mkdir -p "$S/experiments/08_scale_up" "$S/experiments/17_test_day"
  cp -r "$ROOT/lobzip" "$S/lobzip"; find "$S" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$ROOT/experiments/08_scale_up/requirements.txt" "$ROOT/experiments/08_scale_up/raw_checksums.json" "$S/experiments/08_scale_up/"
  cp -r "$ROOT/experiments/08_scale_up/assets" "$S/experiments/08_scale_up/assets"
  cp "$HERE"/*.py "$HERE"/*.sh "$HERE/registered.json" "$HERE/requirements-prep.txt" "$S/experiments/17_test_day/"
  ( cd "$S" && find . -type f | sort | xargs sha256sum ) > "$HERE/SHIPPED.sha256"
  hf buckets sync "$S" "hf://buckets/$BK/code_test17" -q 2>&1 | tail -2
  say "shipped $(wc -l < "$HERE/SHIPPED.sha256") files to code_test17/ (hashes in SHIPPED.sha256)"
}

prep() {
  local day="$1" d; d=$(date_of "$day")
  if [ "${FORCE:-0}" != 1 ] && in_bucket "test17/$day" "prep.json" && { [ "$day" = test ] || in_bucket "test17/$day" "compare.json"; }; then say "prep $day: already in the bucket"; return 0; fi
  local envs=("DATE=$d" "DAYDIR=$day")
  [ "$day" = val ] && [ "${FORCE:-0}" = 1 ] && envs+=("FORCE=1")       # the proof once more (validation day only)
  [ "$day" = val ] && [ "${FETCH:-0}" = 1 ] && envs+=("FETCH=1")       # ... with the raw file fetched from Nasdaq, as the test day's will be
  say "prep $day: job ended: $(job "$day" cpu-xl 120m python:3.12-bookworm t17_prep.sh "prep $day" "${envs[@]}")"
}

score_labels() {   # score_labels DAY IN LABEL...: one CPU job per label, side by side
  local day="$1" indir="$2"; shift 2
  local l
  for l in "$@"; do
    in_bucket "test17/$day/scores" "$l.json" && continue
    ( s=$(job "$day" cpu-xl 75m python:3.11-bookworm t17_score.sh "score $l" "DAYDIR=$day" "LABELS=$l" "WORKERS=17" "IN=$indir"); say "$day $l: scoring job ended: $s" ) &
  done
  wait
}

real() {
  local day="$1"
  in_bucket "test17/$day" "prep.json" || { say "real $day: the day is not prepared"; return 1; }
  score_labels "$day" real real_next400 real_as_generated
  say "real $day: done"
}

eval_run() {   # eval_run DAY RUN
  local day="$1" run="$2" d; d=$(date_of "$day")
  local ckpt bundle tilt args cache
  ckpt=$(reg "$run" ckpt) || return 1; bundle=$(reg "$run" bundle); tilt=$(reg "$run" tilt); args=$(reg "$run" eval_args); cache=$(reg "$run" cache_gb)
  local variants="${VARIANTS:-seed0 seed1 tiltfit_seed0 tiltfit_seed1}" v labels=() need=0
  for v in $variants; do
    case "$v" in tiltfit_seed*) labels+=("${run}_tiltfit_seed${v#tiltfit_seed}");; *) labels+=("${run}_seed${v#seed}");; esac
  done
  for v in "${labels[@]}"; do in_bucket "test17/$day/out/$v" "DONE" || need=1; done
  [ "${BITS:-1}" = 1 ] && ! in_bucket "test17/$day/bits" "$run.json" && need=1
  if [ "$need" = 1 ]; then
    local envs=("RUN=$run" "DATE=$d" "DAYDIR=$day" "CKPT=$ckpt" "BUNDLE=$bundle" "TILT=$tilt" "CACHE_GB=$cache" "VARIANTS=$variants" "BITS=${BITS:-1}")
    [ -n "$args" ] && envs+=("EVAL_ARGS=$args")
    [ -n "${SYMBOLS:-}" ] && envs+=("SYMBOLS=$SYMBOLS")       # deviation D1: only these stocks, for a label the sampler could not finish
    say "$day $run: GPU job ended: $(job "$day" "${GPU_FLAVOR:-h200}" "${GPU_TIMEOUT:-120m}" python:3.12-bookworm t17_gpu.sh "sample $run" "${envs[@]}")"
  fi
  local todo=()
  for v in "${labels[@]}"; do
    if in_bucket "test17/$day/out/$v" "DONE"; then todo+=("$v"); else say "$day $v: NO ROLLOUTS (see the GPU job's log)"; fi
  done
  [ "${#todo[@]}" -gt 0 ] && score_labels "$day" out "${todo[@]}"
  local ok=1
  for v in "${labels[@]}"; do in_bucket "test17/$day/scores" "$v.json" || ok=0; done
  if [ "$ok" = 1 ]; then say "$day $run: EVALUATED (${labels[*]})"; else say "$day $run: NOT fully evaluated"; fi
}

pull() {
  local day="$1"
  mkdir -p "$DATA/$day/scores" "$DATA/$day/bits"
  [ "$day" = test ] && access "laptop: hf buckets sync test17/test/{scores,bits} and cp prep.json -> data/test17/test/ (score files, facts of the day; no rollouts, no market data)"
  hf buckets sync "hf://buckets/$BK/test17/$day/scores" "$DATA/$day/scores" -q >/dev/null 2>&1
  hf buckets sync "hf://buckets/$BK/test17/$day/bits" "$DATA/$day/bits" -q >/dev/null 2>&1
  [ "$day" = val ] && { mkdir -p "$DATA/$day/rollcmp"; hf buckets sync "hf://buckets/$BK/test17/$day/rollcmp" "$DATA/$day/rollcmp" -q >/dev/null 2>&1; }
  local f
  for f in prep.json compare.json floor_hashes.json; do hf buckets cp "hf://buckets/$BK/test17/$day/$f" "$DATA/$day/$f" >/dev/null 2>&1; done
  say "pull $day: $(ls "$DATA/$day/scores" 2>/dev/null | grep -c '\.json$') score summaries, $(ls "$DATA/$day/bits" 2>/dev/null | grep -c '\.json$') bits files"
}

conditional() {
  # the registered rule: a conditional run is evaluated only if its checkpoint AND its clock fit were in the bucket
  # by 07:00 EST on 2026-12-02 (12:00 UTC), judged by the bucket's own times of the two files
  local ok=() run
  for run in std_L_c2048_dec8 std_XXL_c2048_13d std_XXL_c8192_13d; do
    if "$PY" - "$run" "$BK" <<'EOF'
import json, subprocess, sys
run, bk = sys.argv[1], sys.argv[2]
LIMIT = "2026-12-02T12:00:00"          # 07:00 EST
def mtime(folder, name):
    r = subprocess.run(["hf", "buckets", "list", f"{bk}/{folder}", "--format", "json"], capture_output=True, text=True)
    try:
        rows = json.loads(r.stdout)
    except ValueError:
        return None
    for x in rows:
        if x.get("path") == f"{folder}/{name}":
            return x["mtime"]
    return None
ck, fit = mtime(f"runs/{run}", f"{run}.pt"), mtime("sim/fits", f"{run}.json")
ok = ck is not None and fit is not None and ck[:19] <= LIMIT and fit[:19] <= LIMIT
print(f"{run}: checkpoint {ck}, clock fit {fit} (UTC); limit {LIMIT} UTC: {'QUALIFIES' if ok else 'does NOT qualify'}")
sys.exit(0 if ok else 1)
EOF
    then ok+=("$run"); fi
  done 2>&1 | tee -a "$LOG" "$HERE/CONDITIONAL.txt"
  mapfile -t ok < <(grep -oE '^std_[A-Za-z0-9_]+: .*QUALIFIES' "$HERE/CONDITIONAL.txt" | grep -v "does NOT" | cut -d: -f1 | sort -u)
  if [ "${#ok[@]}" -eq 0 ]; then say "conditional: no overnight run qualifies"; else
    say "conditional: evaluating ${ok[*]} on the test day"
    # a long window is slow to sample: these jobs get six hours
    for run in "${ok[@]}"; do ( GPU_TIMEOUT="${GPU_TIMEOUT:-6h}"; eval_run test "$run" ) & done
    wait
  fi
  # the validation-day scores of these runs for the table, where the laptop does not have them yet: the bucket's own
  # tars (sim/scores, read only), copied into this experiment's folder
  mkdir -p "$DATA/val_existing"
  local k suf
  for run in "${ok[@]}"; do for suf in "" _tiltfit; do for k in 0 1; do
    [ -f "$DATA/val_existing/${run}${suf}_seed$k.tar" ] || timeout 300 hf buckets cp "hf://buckets/$BK/sim/scores/${run}${suf}_seed$k.tar" "$DATA/val_existing/${run}${suf}_seed$k.tar" >/dev/null 2>&1
  done; done; done
  pull test
  "$PY" "$HERE/t17_table.py"
}

main() {
  local cmd="${1:-}" day run; shift || true
  case "$cmd" in
    ship) ship;;
    prep) prep "$1";;
    real) real "$1";;
    eval) day="$1"; shift; for run in "$@"; do eval_run "$day" "$run" & done; wait; say "eval $day: done: $*";;
    conditional) conditional;;
    pull) pull "$1";;
    table) "$PY" "$HERE/t17_table.py";;
    *) sed -n 2,20p "$0"; return 2;;
  esac
}
# one line, read whole before anything runs: an edit of this file cannot change a driver that is already running
main "$@"; exit $?
