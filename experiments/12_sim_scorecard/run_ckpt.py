# Author: Claude Code, 2026-12-01
"""One checkpoint -> rollouts -> scores: the command for any schema v2 checkpoint.

    (from the repository root)
    ./.venv/bin/python experiments/12_sim_scorecard/run_ckpt.py --ckpt <file> --name <label> [--seed 0]
                                                                [--symbols INTC AAPL ...]

The label of the result is <label>_seed<seed>. Steps:
  1. battery: while the laptop is discharging below 40 %, wait and look again every 3 minutes;
  2. sampling on the GPU (sample.py), run as `flock data/gpu.lock <command>`: it waits for
     whoever holds the GPU and holds it only while sampling (all symbols in one hold, the
     model loaded once);
  3. scoring on the CPU (score.py), outside the lock, --score-workers symbols at a time;
  4. the summary over symbols (summarize.py).
Results. INTC, as always: data/sim12/gen/<label>_seed<k>/, data/sim12/scores/<label>_seed<k>/scores.json,
results.json samples.<..> and scores.<..>. Any other symbol SYM: data/sim12/sym/SYM/{gen,scores}/<label>_seed<k>/,
results.json by_symbol.SYM.{samples,scores}.<..>. Over symbols: results.json summary.<label>_seed<k>.
A finished step is not repeated unless --redo. Without --symbols this is the INTC run it always was.
`--symbols A` or `B` or `AB` stands for the lists of symbols.json (phase A: panel, phase B: outside it).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from common import HERE, ROOT, SYMBOL, log, starts_path, sym_root

BAT = Path("/sys/class/power_supply/BAT1")
PY = sys.executable                                # the interpreter this script was started with


def wait_for_battery(floor=40, every=180):
    while True:
        try:
            status, cap = (BAT / "status").read_text().strip(), int((BAT / "capacity").read_text())
        except OSError:
            return "no battery found"
        if not (status == "Discharging" and cap < floor):
            return f"{status} {cap} %"
        log(f"battery {status} at {cap} % (< {floor} %): waiting {every} s")
        time.sleep(every)


def symbol_list(names):
    """Expand A, B, AB into the lists of symbols.json; anything else is a symbol."""
    path = HERE / "symbols.json"
    lists = json.loads(path.read_text()) if path.exists() else {}
    out = []
    for n in names:
        group = {"A": ["A"], "B": ["B"], "AB": ["A", "B"]}.get(n)
        for s in ([x for g in group for x in lists[g]["symbols"]] if group else [n.upper()]):
            if s not in out:
                out.append(s)
    return out


def score_all(label, symbols, workers, redo):
    """score.py for every symbol that has no score yet, `workers` at a time. Returns the failures."""
    todo = [s for s in symbols if redo or not (sym_root(s) / "scores" / label / "scores.json").exists()]
    for s in symbols:
        if s not in todo:
            log(f"{label} {s}: scores already in {sym_root(s) / 'scores' / label}")
    running, failed = [], []
    while todo or running:
        while todo and len(running) < workers:
            s = todo.pop(0)
            cmd = [PY, str(HERE / "score.py"), "--gen", str(sym_root(s) / "gen" / label), "--name", label]
            if s != SYMBOL:
                cmd += ["--symbol", s]
            running.append((s, subprocess.Popen(cmd, cwd=str(HERE))))
        time.sleep(2)
        for s, p in list(running):
            if p.poll() is not None:
                running.remove((s, p))
                if p.returncode != 0:
                    failed.append(s)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symbols", nargs="+", default=[SYMBOL], help="symbols, or A, B, AB for the lists of symbols.json (default INTC)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--cache-gb", type=float, default=None, help="see sample.py; default 1 GB of attention cache per batch")
    ap.add_argument("--sym-id", type=int, default=None)
    ap.add_argument("--context", type=int, default=None,
                    help="real messages in the attention window at the start (see sample.py; default: half the "
                         "checkpoint's window, n_ctx / 2, which is 64 for every checkpoint before 2026-12-01)")
    ap.add_argument("--score-workers", type=int, default=4, help="symbols scored at the same time (each takes about 2 CPU cores)")
    ap.add_argument("--time-tilt", type=float, default=0.0,
                    help="clock repair of the sampler, default 0 = off (see sample.py); put it in the name of the label")
    ap.add_argument("--time-long-bias", type=float, default=0.0, help="the other form of the clock repair, default 0 = off (see sample.py)")
    ap.add_argument("--clock-governor", action="store_true", help="the clock repair with no fitted number, default off (see sample.py)")
    ap.add_argument("--lock-per-symbol", action="store_true",
                    help="take the GPU lock once per symbol instead of once for the list: other GPU jobs get a turn "
                         "in between, at the price of loading the model again and of waiting for the lock each time")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args()
    label = f"{a.name}_seed{a.seed}"
    a.ckpt = str(Path(a.ckpt).resolve())                  # the steps below run from this folder
    if not Path(a.ckpt).exists():
        raise SystemExit(f"no such checkpoint: {a.ckpt}")
    symbols = symbol_list(a.symbols)
    for s in symbols:                                     # a symbol nobody has planned yet: its windows and real rows
        if not starts_path(s).exists():
            log(f"{s}: no windows yet, making them")
            if subprocess.run([PY, str(HERE / "make_starts.py"), "--symbols", s], cwd=str(HERE)).returncode != 0:
                raise SystemExit(f"{s}: make_starts.py failed (a symbol outside the panel must be in the pack: make_pack.py)")
    todo = [s for s in symbols if a.redo or not (sym_root(s) / "gen" / label / "sample.json").exists()]
    for s in symbols:
        if s not in todo:
            log(f"{label} {s}: rollouts already in {sym_root(s) / 'gen' / label}")
    for part in ([[s] for s in todo] if a.lock_per_symbol else [todo] if todo else []):
        log(f"{label}: battery {wait_for_battery()}")
        cmd = [PY, str(HERE / "sample.py"), "--ckpt", a.ckpt, "--label", label, "--seed", str(a.seed), "--device", a.device]
        if part != [SYMBOL]:
            cmd += ["--symbols"] + part
        if a.batch:
            cmd += ["--batch", str(a.batch)]
        if a.cache_gb:
            cmd += ["--cache-gb", str(a.cache_gb)]
        if a.sym_id is not None:
            cmd += ["--sym-id", str(a.sym_id)]
        if a.context is not None:
            cmd += ["--context", str(a.context)]
        if a.time_tilt:
            cmd += ["--time-tilt", str(a.time_tilt)]
        if a.time_long_bias:
            cmd += ["--time-long-bias", str(a.time_long_bias)]
        if a.clock_governor:
            cmd += ["--clock-governor"]
        if a.device.startswith("cuda"):
            cmd = ["flock", str(ROOT / "data" / "gpu.lock")] + cmd
        log(f"{label}: sampling {' '.join(part)}" + (" (waits for the GPU lock)" if a.device.startswith("cuda") else ""))
        if subprocess.run(cmd, cwd=str(HERE)).returncode != 0:
            raise SystemExit(f"{label}: sampling failed")
    if a.no_score:
        return
    failed = score_all(label, symbols, max(1, a.score_workers), a.redo)
    import summarize
    s = summarize.main().get(label)
    if s:
        log(f"{label}: {s['n_symbols']} symbol(s) scored; mean over them: L1 {s['l1_mean_over_symbols']:.4f}, W1 {s['w1_mean_over_symbols']:.4f}; "
            + ", ".join(f"{k} {v['l1_mean']:.4f}" for k, v in s["symbols"].items()))
    if failed:
        raise SystemExit(f"{label}: scoring failed for {failed}")


if __name__ == "__main__":
    sys.exit(main())
