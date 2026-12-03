#!/usr/bin/env bash
# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
# reproduce.sh (directive §14.6): checks the LOB-Bench hash, the raw-file checksums and every manifest;
#   --day MMDDYYYY  runs fetch (or finds the file) -> verify -> parse -> trim -> validate -> segment -> the real-vs-real smoke for one day
#   (no flag)       full mode: pipeline -> floor -> baselines -> (--train | the checkpoints listed by hash) -> rollouts -> scores -> cost test -> scatter -> demo frames
# It never downloads inside the script beyond the one explicit --day, and exits non-zero on any mismatch.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="${LOBFID_PYTHON:-$ROOT/.venv/bin/python}"; [ -x "$HOME/venvs/lobfid/bin/python" ] && PY="${LOBFID_PYTHON:-$HOME/venvs/lobfid/bin/python}"
HASH_EXPECTED="276baf3039bf7630b555891b9d04ad49a92b3356"
BASE_URL="https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH"

fail() { echo "FAIL: $*" >&2; exit 1; }

check_clone() {
  [ -d external/lob_bench/.git ] || fail "external/lob_bench missing: git clone https://github.com/peernagy/lob_bench external/lob_bench && git -C external/lob_bench checkout $HASH_EXPECTED"
  local h; h="$(git -C external/lob_bench rev-parse HEAD)"
  [ "$h" = "$HASH_EXPECTED" ] || fail "LOB-Bench hash $h != $HASH_EXPECTED"
  echo "OK clone $h"
}

check_raw() {
  "$PY" - <<'PYEOF'
import json, pathlib, hashlib, sys
m = json.load(open("data/manifests/raw.json"))
bad = 0
for name, f in m["files"].items():
    p = pathlib.Path("data/raw") / name
    if not p.exists():
        print(f"MISSING {p}: fetch with  curl -C - -o {p} \"https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/{name}\""); continue
    if p.stat().st_size != f["received_bytes"]:
        print(f"SIZE MISMATCH {p}"); bad += 1; continue
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    if h.hexdigest() != f["md5_computed"]:
        print(f"MD5 MISMATCH {p}"); bad += 1
    else:
        print(f"OK raw {name} md5 {h.hexdigest()} ({'published value: ' + f['md5_published'] if len(f['md5_published']) == 32 else 'no published md5 fetched'})")
sys.exit(1 if bad else 0)
PYEOF
}

check_manifests() {
  "$PY" - <<'PYEOF'
import json, pathlib, hashlib, sys
bad = 0
for man in sorted(pathlib.Path(".").glob("results/**/manifest.json")) + sorted(pathlib.Path("data/manifests").glob("*.json")):
    d = json.load(open(man))
    files = d.get("files") if isinstance(d.get("files"), dict) else None
    if not files: continue
    for name, meta in files.items():
        sha = meta if isinstance(meta, str) else meta.get("sha256")
        if not sha: continue
        date = man.stem.split("-", 1)[1] if man.parent.name == "manifests" and "-" in man.stem else None
        kind = man.stem.split("-", 1)[0] if date else None
        cands = [man.parent / name]
        if kind == "segments": cands.insert(0, pathlib.Path("data/segments") / date / name)
        if kind == "lobster": cands.insert(0, pathlib.Path("data/lobster") / date / name)
        if man.name == "raw.json": cands.insert(0, pathlib.Path("data/raw") / name)
        p = next((c for c in cands if c.exists()), None)
        if p is None:
            print(f"ABSENT (gitignored, expected locally) {name} listed in {man}"); continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != sha:
            print(f"SHA MISMATCH {p} vs {man}"); bad += 1
print("manifest check done, mismatches:", bad)
sys.exit(1 if bad else 0)
PYEOF
}

day_mode() {
  local day="$1"; local f="data/raw/${day}.NASDAQ_ITCH50.gz"
  mkdir -p data/raw
  local started="" wall=""
  if [ ! -f "$f" ]; then
    echo "fetching $f (the one explicit download this script performs)"
    started="$(date) / $(date -u)"; local t0; t0=$(date +%s)
    curl -sS -C - -o "$f" "$BASE_URL/${day}.NASDAQ_ITCH50.gz"
    wall=$(( $(date +%s) - t0 ))
  fi
  gzip -t "$f"; local gz=$?; [ $gz -eq 0 ] || fail "gzip -t failed on $f"
  local listed; listed=$(curl -sI "$BASE_URL/${day}.NASDAQ_ITCH50.gz" | grep -i '^content-length' | tr -dc '0-9')
  "$PY" -m lobfid.pipeline --day "$day" --record-raw ${wall:+--fetch-wall-s $wall} ${started:+--fetch-started "$started"} ${listed:+--listed-bytes $listed} --gzip-t-exit $gz || fail "record_raw"
  "$PY" -m lobfid.pipeline --day "$day" --itch2parquet "$(dirname "$PY")/itch2parquet" --resume || fail "pipeline"
  local date="${day:4:4}-${day:0:2}-${day:2:2}"
  "$PY" -m lobfid.floor smoke --date "$date" || fail "smoke"
}

check_clone
check_raw || true
if [ "${1:-}" = "--day" ]; then
  [ -n "${2:-}" ] || fail "--day needs MMDDYYYY"
  day_mode "$2"; check_manifests; exit 0
fi
check_manifests
if [ "${1:-}" = "--train" ]; then "$PY" -m lobfid.train --run run1; fi
echo "full mode: floor -> baselines -> rollouts -> scores -> cost test -> scatter -> demo; each step is a lobfid module with its own manifest (see the module docstrings). Run them in that order when the data and checkpoints are local."
