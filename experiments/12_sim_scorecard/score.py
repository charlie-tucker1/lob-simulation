# Author: Claude Code, 2026-12-01
"""Score a folder of rollouts with LOB-Bench against the real windows of INTC 2019-12-30.

    ./.venv/bin/python experiments/12_sim_scorecard/score.py --gen <folder> --name <label>

<folder> holds, for each of the 200 windows of starts.json, the two files of CONTRACT.md
(INTC_2019-12-30_{message,orderbook}_real_id_<RRRRR>_gen_id_0.csv, 400 rows each). The script
checks the files, lays out data/sim12/bench/<label>/INTC/2019-12-30/{data_real,data_cond,data_gen}
as symbolic links, runs the benchmark wrapper of the first_version repository (read only: it is
called with output paths under data/sim12 and with byte-code writing off) and writes

    data/sim12/scores/<label>/scores.json     per statistic: l1, l1_ci, w1, w1_ci; aggregate: the means
    experiments/12_sim_scorecard/results.json  key scores.<label>: the same numbers, short

Statistics: the benchmark's 21 defaults plus message_type_mix and returns (23). L1 is the
total-variation-style distance between binned histograms (0 to 1), W1 the Wasserstein-1
distance of the standardised values; both as the benchmark computes them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import lobster as L
from common import (DATE, HERE, LOBFID, N_ROWS, OUT, SYMBOL, load_starts_of, log, ref_file, starts_path, sym_root,
                    update_results, update_results_at, write_json)

RUNNER = LOBFID / "lobbench_runner" / "run_scores.py"
CUSTOM = LOBFID / "lobbench_runner" / "custom_scores.py"
CLONE = LOBFID / "external" / "lob_bench"
BENCH_PY = Path(os.environ.get("LOBBENCH_PYTHON", Path.home() / "venvs" / "lobbench" / "bin" / "python"))  # the benchmark's interpreter


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_folder(gen, windows, symbol=SYMBOL):
    """Structure errors stop the run; oddities of content are counted and reported."""
    c = {"files": 0, "rows": 0, "crossed_or_locked_book_rows": 0, "one_sided_book_rows": 0,
         "time_goes_back": 0, "starts_before_context_end": 0, "bad_event_type": 0, "bad_direction": 0,
         "non_positive_size": 0, "order_id_over_int32": 0, "event_type_counts": {}}
    types = np.zeros(8, np.int64)
    for w in windows:
        rid = w["real_id"]
        for kind in ("message", "orderbook"):
            if not (gen / L.gen_name(kind, rid, symbol=symbol)).exists():
                raise SystemExit(f"missing {L.gen_name(kind, rid, symbol=symbol)} in {gen}")
        t, m, b = L.read_pair(gen, rid, symbol=symbol)
        if len(t) != N_ROWS or b.shape != (N_ROWS, 4 * L.LEVELS):
            raise SystemExit(f"window {rid}: need {N_ROWS} message rows and a {N_ROWS} x 40 book, got {len(t)} and {b.shape}")
        ns = np.array([int(x.split(".")[0]) * 10**9 + int(x.split(".")[1].ljust(9, "0")) for x in t])
        c["time_goes_back"] += int((np.diff(ns) < 0).sum())
        c["starts_before_context_end"] += int(ns[0] < w["t0_ns"])
        c["bad_event_type"] += int((~np.isin(m[:, 0], (1, 2, 3, 4))).sum())
        c["bad_direction"] += int((~np.isin(m[:, 4], (1, -1))).sum())
        c["non_positive_size"] += int((m[:, 2] <= 0).sum())
        c["order_id_over_int32"] += int((np.abs(m[:, 1]) >= 2**31).sum())
        ask, bid = b[:, 0], b[:, 2]
        both = (ask != L.SENT_ASK) & (bid != L.SENT_BID)
        c["one_sided_book_rows"] += int((~both).sum())
        c["crossed_or_locked_book_rows"] += int((both & (ask <= bid)).sum())
        types += np.bincount(np.clip(m[:, 0], 0, 7), minlength=8)
        c["files"] += 2
        c["rows"] += len(t)
    c["event_type_counts"] = {str(k): int(v) for k, v in enumerate(types) if v}
    fatal = [k for k in ("bad_event_type", "bad_direction", "order_id_over_int32") if c[k]]
    if fatal:
        raise SystemExit(f"{gen}: {fatal} (the benchmark's loader would misread these files): {c}")
    return c


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(Path(src).resolve(), dst)


def layout(name, gen, windows, symbol=SYMBOL):
    base = sym_root(symbol) / "bench" / name / symbol / DATE
    dirs = {k: base / k for k in ("data_real", "data_cond", "data_gen")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            p.unlink()                                   # links only: a re-run starts clean
    for w in windows:
        rid = w["real_id"]
        for kind in ("message", "orderbook"):
            link(ref_file(symbol, "real", kind, rid), dirs["data_real"] / ref_file(symbol, "real", kind, rid).name)
            link(ref_file(symbol, "cond", kind, rid), dirs["data_cond"] / ref_file(symbol, "cond", kind, rid).name)
            link(gen / L.gen_name(kind, rid, symbol=symbol), dirs["data_gen"] / L.gen_name(kind, rid, symbol=symbol))
    return dirs


def worst(scores, key="l1", k=3):
    rows = sorted(((v[key], n) for n, v in scores.items() if v[key] is not None), reverse=True)
    return [{"statistic": n, key: round(x, 4)} for x, n in rows[:k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", required=True, help="folder with the rollout csv files")
    ap.add_argument("--name", required=True, help="label: names the output folders")
    ap.add_argument("--windows", type=int, default=None,
                    help="a smoke test on the first N windows only; the file is marked as such")
    ap.add_argument("--subset", type=int, default=None,
                    help="score N windows spread evenly over the symbol's windows (to see what fewer windows do to a "
                         "score); marked like a smoke test, not a score")
    ap.add_argument("--symbol", default=SYMBOL,
                    help="the symbol the rollouts are of (default INTC). Another symbol is scored against its own real "
                         "rows (data/sim12/sym/<SYMBOL>/ref), written to data/sim12/sym/<SYMBOL>/scores/<label>/ and "
                         "to results.json under by_symbol.<SYMBOL>.scores.<label>")
    a = ap.parse_args()
    sym = a.symbol
    gen = Path(a.gen).resolve()
    if LOBFID in gen.parents:
        raise SystemExit("rollouts must not live inside the first_version repository")
    windows = load_starts_of(sym)["windows"][: a.windows]
    if a.subset:
        windows = [windows[int(i)] for i in np.linspace(0, len(windows) - 1, a.subset)]
    t0 = time.time()
    checks = check_folder(gen, windows, sym)
    log(f"{a.name}{'' if sym == SYMBOL else ' ' + sym}: files ok ({checks['rows']} rows); checks {checks}")
    dirs = layout(a.name, gen, windows, sym)
    out = sym_root(sym) / "scores" / a.name / "scores.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(BENCH_PY), "-B", str(RUNNER), "--clone", str(CLONE), "--real", str(dirs["data_real"]),
           "--gen", str(dirs["data_gen"]), "--cond", str(dirs["data_cond"]), "--out", str(out),
           "--variant", a.name, "--period", DATE]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(out.parent), env=env)
    (out.parent / "runner.log").write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
    if r.returncode != 0:
        raise SystemExit(f"the benchmark wrapper failed ({r.returncode}); see {out.parent / 'runner.log'}\n{r.stderr[-3000:]}")
    entry = json.loads(out.read_text())
    entry.update({"name": a.name, "gen_source": str(gen), "n_windows": len(windows), "smoke": a.windows is not None or a.subset is not None,
                  "checks": checks, "worst3_l1": worst(entry["scores"], "l1"), "worst3_w1": worst(entry["scores"], "w1"),
                  "runner_sha256": sha(RUNNER), "custom_scores_sha256": sha(CUSTOM), "starts_sha256": sha(starts_path(sym)), "symbol": sym,
                  "scored_by": "experiments/12_sim_scorecard/score.py", "total_wall_s": round(time.time() - t0, 1)})
    write_json(out, entry)
    agg = entry["aggregate"]
    short = {"l1_mean": agg["l1_mean"], "w1_mean": agg["w1_mean"], "l1_median": agg["l1_median"], "w1_median": agg["w1_median"],
             "worst3_l1": entry["worst3_l1"], "worst3_w1": entry["worst3_w1"], "n_windows": len(windows), "smoke": entry["smoke"],
             "l1": {n: v["l1"] for n, v in entry["scores"].items()}, "w1": {n: v["w1"] for n, v in entry["scores"].items()},
             "checks": checks, "scores_file": str(out.relative_to(OUT.parents[1])), "script": "score.py",
             "total_wall_s": entry["total_wall_s"],
             "custom_scores_sha256": entry["custom_scores_sha256"], "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    if sym == SYMBOL:
        update_results("scores", short, a.name)
    else:
        update_results_at(["by_symbol", sym, "scores", a.name], short)
    tag = a.name if sym == SYMBOL else f"{a.name} {sym}"
    log(f"{tag}: mean L1 {agg['l1_mean']:.4f}  mean W1 {agg['w1_mean']:.4f}  worst L1 {entry['worst3_l1']}")
    log(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
