# Author: Claude Code, 2026-12-01
"""Everything a remote CPU machine needs to convert and score the scorecard's rollouts, in one folder.

    ../../.venv/bin/python make_score_bundle.py            -> data/sim12/score_bundle/   (5 files)

    code.tar.gz        remote_score.py, lobster.py, the four lobzip modules the conversion needs,
                       the windows (starts_all.json), first_version's two wrapper files (verbatim),
                       and a two-line stand-in for `git` that answers the wrapper's one question
                       (the commit of the benchmark clone) from a text file
    lob_bench.tar.gz   the benchmark clone at its pinned commit: the files, not the repository
    data.tar.gz        per symbol: the real stream (renumbered ids, the seven columns the
                       conversion reads) and the real rows of every window (context and scored)
    requirements.txt   the packages of the laptop's benchmark interpreter (Python 3.11.15), pinned,
                       plus numba for the conversion
    MANIFEST.json      hashes of all of it, the commit, the symbols, the window files' hashes

Nothing in the bundle names a path of this laptop. Sources are read only (first_version: the
INTC segment files, external/lob_bench, lobbench_runner/). remote_score.sh unpacks it on the
job's local disk; compare_remote_score.py compares its scores with locally scored labels.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np

from common import DATE, HERE, LOBFID, OUT, ROOT, load_starts_of, log, real_stream_of, ref_file, starts_path, update_results

NEEDED = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")
CLONE = LOBFID / "external" / "lob_bench"
RUNNER = LOBFID / "lobbench_runner"
BENCH_PY = Path(os.environ.get("LOBBENCH_PYTHON", Path.home() / "venvs" / "lobbench" / "bin" / "python"))  # the benchmark's interpreter
CONVERT_PINS = ("numba==0.68.1", "llvmlite==0.50.0")          # the project's own versions; numpy is the benchmark's


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def add_bytes(tf, name, data, mode=0o644):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime = len(data), mode, int(time.time())
    tf.addfile(ti, io.BytesIO(data))


def main():
    lists = json.loads((HERE / "symbols.json").read_text())
    symbols = [s for g in ("A", "B") for s in lists[g]["symbols"]]
    out = OUT / "score_bundle"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")           # read the clone's state without touching its index
    commit = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"], capture_output=True, text=True, env=env).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(CLONE), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, env=env).stdout.strip()
    if dirty:
        raise SystemExit(f"the benchmark clone differs from its commit:\n{dirty}")

    # 1. code
    starts_all = {"date": DATE, "symbols": {s: load_starts_of(s) for s in symbols}}
    with tarfile.open(out / "code.tar.gz", "w:gz") as tf:
        tf.add(HERE / "remote_score.py", arcname="remote_score.py")
        tf.add(HERE / "lobster.py", arcname="lobster.py")
        for name in ("__init__.py", "_jit.py", "book.py", "data.py"):
            tf.add(ROOT / "lobzip" / name, arcname=f"pylib/lobzip/{name}")
        tf.add(RUNNER / "run_scores.py", arcname="runner/run_scores.py")
        tf.add(RUNNER / "custom_scores.py", arcname="runner/custom_scores.py")
        add_bytes(tf, "starts_all.json", json.dumps(starts_all).encode())
        add_bytes(tf, "lob_bench_commit.txt", (commit + "\n").encode())
        add_bytes(tf, "bin/git", b'#!/bin/sh\n# the benchmark wrapper asks `git -C <clone> rev-parse HEAD`; the bundle has the commit, not the repository\ncat "$(dirname "$0")/../lob_bench_commit.txt"\n', 0o755)
    # 2. the benchmark clone's files
    n_clone = 0
    with tarfile.open(out / "lob_bench.tar.gz", "w:gz") as tf:
        for p in sorted(CLONE.rglob("*")):
            rel = p.relative_to(CLONE)
            if p.is_file() and ".git" not in rel.parts and "__pycache__" not in rel.parts and p.suffix != ".ipynb":
                tf.add(p, arcname=f"lob_bench/{rel}")
                n_clone += 1
    # 3. data: streams and real rows
    t0 = time.time()
    rows = {}
    with tarfile.open(out / "data.tar.gz", "w:gz", compresslevel=4) as tf:
        for s in symbols:
            stream = real_stream_of(s)
            buf = io.BytesIO()
            np.savez_compressed(buf, **{k: stream[k] for k in NEEDED})
            add_bytes(tf, f"data/streams/{s}.npz", buf.getvalue())
            wins = load_starts_of(s)["windows"]
            for w in wins:
                for part in ("cond", "real"):
                    for kind in ("message", "orderbook"):
                        f = ref_file(s, part, kind, w["real_id"])
                        tf.add(f, arcname=f"data/ref/{s}/{part}/{s}_{DATE}_{kind}_real_id_{int(w['real_id']):05d}.csv")
            rows[s] = len(wins)
            log(f"{s}: stream and {len(wins)} windows packed ({time.time() - t0:.0f} s)")
    # 4. requirements: the benchmark interpreter's packages, as they are
    frozen = subprocess.run(["uv", "pip", "freeze", "--python", str(BENCH_PY)], capture_output=True, text=True).stdout.split()
    version = subprocess.run([str(BENCH_PY), "--version"], capture_output=True, text=True).stdout.split()[1]
    pins = sorted(p for p in frozen if not p.lower().startswith("pip=="))
    (out / "requirements.txt").write_text(
        f"# The packages of the benchmark interpreter the scorecard's scores were made with (Python {version}),\n"
        "# pinned; then numba for the conversion of rollouts into rows (the project's own versions).\n"
        "# Install into a Python of that version:  uv pip install -r requirements.txt\n"
        + "\n".join(pins) + "\n" + "\n".join(CONVERT_PINS) + "\n")
    man = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "date": DATE, "symbols": symbols, "windows": rows,
           "python": version, "lob_bench_commit": commit, "lob_bench_files": n_clone,
           "runner_sha256": sha(RUNNER / "run_scores.py"), "custom_scores_sha256": sha(RUNNER / "custom_scores.py"),
           "starts_sha256": {s: sha(starts_path(s)) for s in symbols},
           "files": {f: sha(out / f) for f in ("code.tar.gz", "lob_bench.tar.gz", "data.tar.gz", "requirements.txt")},
           "bytes": {f: (out / f).stat().st_size for f in ("code.tar.gz", "lob_bench.tar.gz", "data.tar.gz", "requirements.txt")},
           "script": "make_score_bundle.py"}
    write = out / "MANIFEST.json"
    write.write_text(json.dumps(man, indent=1))
    total = sum(p.stat().st_size for p in out.iterdir())
    update_results("score_bundle", {**man, "folder": "data/sim12/score_bundle", "total_bytes": total})
    log(f"score bundle: {len(list(out.iterdir()))} files, {total / 1e6:.0f} MB in {out}; benchmark commit {commit}, Python {version}")


if __name__ == "__main__":
    main()
