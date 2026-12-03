# Author: Claude Code, 2026-12-01
"""Score long rollouts at several depths with LOB-Bench, on a machine that has only the score bundle.

Started by a job wrapper on the remote machine. It runs INSIDE the unpacked score bundle of the 400-message
scorecard (experiments/12_sim_scorecard/make_score_bundle.py: lobster.py, pylib/lobzip, runner/,
lob_bench/, bin/git, data/streams/<SYM>.npz, data/ref/, starts_all.json), next to which
the wrapper puts this file and starts_long.json. LONG_BUNDLE names that folder if this
file lives elsewhere. It reads no other path of the machine it was written on.

    python long_score.py labels --in IN --work WORK --scores SCORES [--workers N] LABEL [LABEL ...]
        IN/<label>/<SYM>/rollouts_{main,deep}.npz, IN/<label>/sample.json    what cloud_sample_long.py wrote
        SCORES/<label>.tar    <label>/summary.json and <label>/<set>/d<depth>/<SYM>/scores.json
        SCORES/<label>.json   the summary, written LAST; a label that has it is skipped
    labels made from the real day itself, no sampling needed:
        real_floor          the second real sample: for every start and depth the 400 real rows BEHIND the
                            scored real block, scored as if generated. Its mean L1 is the floor.
        real_as_generated   the real continuation of every start, passed through the rollout path
                            (stream messages -> rows -> blocks): must score 0 at every depth
        real_shift400       the real messages from 400 after every start on, as a rollout: an independent
                            real sample cut by the rollout path; must be near the floor at every depth
    --legacy   the 400-message scorecard's own windows (starts_all.json), depth 0 only, rollouts read
               from IN/<label>/<SYM>/rollouts.npz: the anchor. The label is written as anchor400_<label>.

The definition. A start is a message index g0 of the validation day. Depth d is counted in
MESSAGES: the scored block of a rollout at depth d is the first 400 LOBSTER rows from its
message d on (the rows of the generated messages d, d+1, ...; a replace is two rows). It is
compared with the first 400 real rows from real message g0 + d on. The floor block is the next
400 real rows (rows 400 to 799 from real message g0 + d). At depth 0 this is the 400-message
scorecard's rule. Per stock and depth the blocks of all starts of a set are pooled and scored
by the same wrapper, called the same way, as experiments/12_sim_scorecard/remote_score.py.
The wrapper's unconditional scores do not read the context folder; it is given empty here
(--legacy links the scorecard's own context files).

Simulated against real time, per start and depth (times.json, aggregated in the summary):
block = the market time the 400 MESSAGES d .. d+399 span, simulated and real;
cumulative = from the start to the end of that block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BUNDLE = Path(os.environ.get("LONG_BUNDLE") or Path(__file__).resolve().parent)
DATE = "2019-12-30"                                     # the validation day; no other day is in the bundle
BLOCK = 400
NEEDED = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")
REAL_LABELS = ("real_floor", "real_as_generated", "real_shift400")
CLOSE_NS = 57_600 * 10**9


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_starts(legacy):
    if not legacy:
        return json.loads((BUNDLE / "starts_long.json").read_text())
    old = json.loads((BUNDLE / "starts_all.json").read_text())
    syms = {s: {"windows": [dict(w, deep=False) for w in v["windows"]]} for s, v in old["symbols"].items()}
    return {"date": old["date"], "legacy": True, "block_rows": BLOCK, "symbols": syms,
            "sets": {"main": {"depths": [0], "messages_per_rollout": BLOCK, "symbols": {s: len(v["windows"]) for s, v in syms.items()}}}}


def set_windows(starts, sym, set_name):
    if sym not in starts["sets"].get(set_name, {}).get("symbols", {}):
        return []
    ws = starts["symbols"][sym]["windows"]
    return ws if set_name == "main" else [w for w in ws if w["deep"]]


def depths_of(starts, w):
    d = set(starts["sets"]["main"]["depths"])
    if w.get("deep"):
        d |= set(starts["sets"]["deep"]["depths"])
    return sorted(d)


def real_name(sym, kind, rid):
    return f"{sym}_{DATE}_{kind}_real_id_{int(rid):05d}.csv"


def gen_name(sym, kind, rid):
    return f"{sym}_{DATE}_{kind}_real_id_{int(rid):05d}_gen_id_0.csv"


def tag(a):
    return "legacy" if a.legacy else "long"


def real_dir(a, sym, d, part):
    return Path(a.work) / "real" / tag(a) / sym / f"d{d:05d}" / part


def gen_dir(a, label, sym, d):
    if label == "real_floor":
        return real_dir(a, sym, d, "floor")
    return Path(a.work) / "gen" / tag(a) / label / sym / f"d{d:05d}"


def load_stream(sym):
    import numpy as np
    with np.load(BUNDLE / "data" / "streams" / f"{sym}.npz") as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------- workers

def prep_real(a):
    """The real block and the floor block of every start and depth of one stock, as csv files."""
    sys.path[:0] = [str(BUNDLE), str(BUNDLE / "pylib")]
    import lobster as L
    sym = a.symbol
    starts = load_starts(a.legacy)
    wins = starts["symbols"][sym]["windows"]
    stream = load_stream(sym)
    pre = lambda w, d: 1 if (d == 0 and w.get("split_replace")) else 0     # the 400-message scorecard's 11 INTC windows whose
    jobs = sorted((w["g0"] + d - pre(w, d), i, d) for i, w in enumerate(wins) for d in depths_of(starts, w))   # first real row is the add half of a replace
    day = L.DayBook(stream)
    n = 0
    for m0, i, d in jobs:
        w = wins[i]
        p = pre(w, d)
        msg, books, _, _ = L.rows_from_stream(stream, day.at(m0), m0, m0 + 2 * BLOCK + p)
        msg, books = msg[p:], books[p:]
        if len(msg) < 2 * BLOCK:
            raise SystemExit(f"{sym} start {w['real_id']} depth {d}: the day ends inside the block")
        rid = w["real_id"]
        rd, fd = real_dir(a, sym, d, "real"), real_dir(a, sym, d, "floor")
        L.write_files(rd / real_name(sym, "message", rid), rd / real_name(sym, "orderbook", rid), msg[:BLOCK], books[:BLOCK])
        L.write_files(fd / gen_name(sym, "message", rid), fd / gen_name(sym, "orderbook", rid), msg[BLOCK:2 * BLOCK], books[BLOCK:2 * BLOCK])
        n += 1
    (Path(a.work) / "real" / tag(a) / sym / "DONE").write_text(f"{n} blocks\n")
    log(f"{sym}: {n} real blocks and floor blocks written")


def prep_gen(a):
    """The blocks of one label's rollouts of one stock, as csv files, and times.json."""
    sys.path[:0] = [str(BUNDLE), str(BUNDLE / "pylib")]
    import numpy as np

    import lobster as L
    label, sym = a.label, a.symbol
    starts = load_starts(a.legacy)
    wins = {w["real_id"]: w for w in starts["symbols"][sym]["windows"]}
    stream = load_stream(sym)
    ts = stream["ts"]
    roll = {}                                              # real_id -> (start message of the rollout, its columns)
    if label in REAL_LABELS:
        shift = BLOCK if label == "real_shift400" else 0
        for rid, w in wins.items():
            n = max(depths_of(starts, w)) + BLOCK
            g = w["g0"] + shift
            roll[rid] = (g, {k: stream[k][g:g + n] for k in NEEDED})
    else:
        src = Path(a.src) / label / sym
        for name in (("rollouts.npz",) if a.legacy else ("rollouts_main.npz", "rollouts_deep.npz")):
            if (src / name).exists():
                with np.load(src / name) as z:
                    for j, rid in enumerate(z["real_id"]):
                        w = wins[int(rid)]
                        if "g0" in z.files and int(z["g0"][j]) != w["g0"]:
                            raise SystemExit(f"{sym} start {rid}: the rollout starts at another message than the starts file says")
                        nv = int(z["n_valid"][j]) if "n_valid" in z.files else len(z["ts"][j])    # a stopped rollout is shorter
                        roll[int(rid)] = (w["g0"], {k: z[k][j][:nv] for k in NEEDED})
    day = L.DayBook(stream)
    times = {}
    for rid in sorted(roll, key=lambda r: roll[r][0]):
        g, cont = roll[rid]
        w = wins[rid]
        n = len(cont["ts"])
        t_start = int(ts[g - 1])
        if n < BLOCK:
            continue                                       # stopped before its first block was full
        if (np.diff(cont["ts"]) < 0).any() or cont["ts"][0] < t_start:
            raise SystemExit(f"{sym} start {rid}: the clock runs backwards")
        msg, books, src_i, _ = L.rows_from_stream(cont, day.at(g))
        for d in depths_of(starts, w):
            if d + BLOCK > n:
                continue                                   # a rollout that was not continued this deep
            r = int(np.searchsorted(src_i, d))             # the first row of message d
            if r + BLOCK > len(msg):
                raise SystemExit(f"{sym} start {rid} depth {d}: {len(msg) - r} rows from message {d} on, {BLOCK} needed")
            # (d + BLOCK <= n messages always give BLOCK rows; a stopped rollout simply has no block from its end on)
            bm, bb = msg[r:r + BLOCK], books[r:r + BLOCK]
            out = gen_dir(a, label, sym, d)
            L.write_files(out / gen_name(sym, "message", rid), out / gen_name(sym, "orderbook", rid), bm, bb)
            g0 = w["g0"]
            ask, bid = bb[:, 0], bb[:, 2]
            both = (ask != L.SENT_ASK) & (bid != L.SENT_BID)
            sim_end, real_end = int(cont["ts"][d + BLOCK - 1]), int(ts[g0 + d + BLOCK - 1])
            sim_a = int(cont["ts"][d - 1]) if d else t_start
            real_a = int(ts[g0 + d - 1])
            times.setdefault(str(d), {})[str(rid)] = {
                "sim_block_s": (sim_end - sim_a) / 1e9, "real_block_s": (real_end - real_a) / 1e9,
                "sim_cum_s": (sim_end - t_start) / 1e9, "real_cum_s": (real_end - int(ts[g0 - 1])) / 1e9,
                "crossed_or_locked_book_rows": int((both & (ask <= bid)).sum()), "one_sided_book_rows": int((~both).sum()),
                "clock_past_16h": bool(sim_end > CLOSE_NS), "messages_in_block": int(src_i[r + BLOCK - 1]) - d + 1}
    out = Path(a.work) / "gen" / tag(a) / label / sym
    out.mkdir(parents=True, exist_ok=True)
    (out / "times.json").write_text(json.dumps(times))
    log(f"{label} {sym}: {len(roll)} rollouts cut into {sum(len(v) for v in times.values())} blocks")


# ----------------------------------------------------------------------------- the pool

def run_pool(items, workers, work):
    """items: (key, command, log file, cwd, env). Returns {key: tail of the log} of the failures."""
    todo, running, failed = list(items), [], {}
    while todo or running:
        while todo and len(running) < workers:
            key, cmd, lg, cwd, env = todo.pop(0)
            Path(lg).parent.mkdir(parents=True, exist_ok=True)
            f = open(lg, "w")
            running.append((key, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env), f, lg))
        time.sleep(0.5)
        for it in list(running):
            key, p, f, lg = it
            if p.poll() is not None:
                running.remove(it)
                f.close()
                if p.returncode != 0:
                    failed[key] = Path(lg).read_text()[-1500:]
                    log(f"{key}: FAILED (exit {p.returncode}): {failed[key][-400:]}")
    return failed


def me(a, cmd, label=None, sym=None):
    c = [sys.executable, str(Path(__file__).resolve()), cmd, "--in", str(a.src), "--work", str(a.work), "--symbol", sym]
    if label:
        c += ["--label", label]
    return c + (["--legacy"] if a.legacy else [])


def ratio(x, y):
    return float(x / y) if y > 0 else None


def time_summary(times, rids):
    """Simulated against real market time over the starts `rids` of one depth (times.json of one stock)."""
    import numpy as np
    rows = [times[str(r)] for r in rids if str(r) in times]
    if not rows:
        return None
    g = lambda k: np.array([r[k] for r in rows], float)
    sb, rb, sc, rc = g("sim_block_s"), g("real_block_s"), g("sim_cum_s"), g("real_cum_s")
    return {"block_ratio_of_medians": ratio(np.median(sb), np.median(rb)), "block_ratio_of_means": ratio(sb.mean(), rb.mean()),
            "cumulative_ratio_of_medians": ratio(np.median(sc), np.median(rc)), "cumulative_ratio_of_means": ratio(sc.mean(), rc.mean()),
            "sim_block_s_median": float(np.median(sb)), "real_block_s_median": float(np.median(rb)),
            "crossed_or_locked_book_rows": int(sum(r["crossed_or_locked_book_rows"] for r in rows)),
            "one_sided_book_rows": int(sum(r["one_sided_book_rows"] for r in rows)),
            "blocks_with_clock_past_16h": int(sum(r["clock_past_16h"] for r in rows)),
            "messages_in_block_mean": float(np.mean([r["messages_in_block"] for r in rows]))}


def labels(a):
    work, scores, src = Path(a.work), Path(a.scores), Path(a.src)
    scores.mkdir(parents=True, exist_ok=True)
    starts = load_starts(a.legacy)
    have = sorted(p.stem for p in (BUNDLE / "data" / "streams").glob("*.npz"))
    symbols = [s for s in starts["symbols"] if s in have and (not a.symbols or s in a.symbols)]
    runner, custom, clone = BUNDLE / "runner" / "run_scores.py", BUNDLE / "runner" / "custom_scores.py", BUNDLE / "lob_bench"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PATH=str(BUNDLE / "bin") + os.pathsep + os.environ.get("PATH", ""))
    bench_py = a.bench_python or sys.executable
    man = json.loads((BUNDLE / "MANIFEST.json").read_text()) if (BUNDLE / "MANIFEST.json").exists() else {}
    t_job = time.time()
    # A. the real side, once per job
    todo = [s for s in symbols if not (work / "real" / tag(a) / s / "DONE").exists()]
    failed = run_pool([(f"real {s}", me(a, "prep-real", sym=s), work / "logs" / f"real_{tag(a)}_{s}.txt", None, None) for s in todo], a.workers, work)
    if failed:
        log(f"the real blocks failed for {sorted(failed)}")
        return 1
    log(f"real blocks of {len(symbols)} stocks ready ({time.time() - t_job:.0f} s)")
    bad = 0
    for label in a.labels:
        a.src = str(src)
        out_label = ("anchor400_" if a.legacy else "") + label
        if (scores / f"{out_label}.json").exists():
            log(f"{out_label}: scored already")
            continue
        t0 = time.time()
        sample = None
        if label not in REAL_LABELS and not a.legacy:
            if not (src / label / "sample.json").exists() or (a.need_done and not (src / label / "DONE").exists()):
                log(f"{label}: no finished rollouts at {src / label}; not scored")
                bad += 1
                continue
            sample = json.loads((src / label / "sample.json").read_text())
        syms = symbols if (label in REAL_LABELS) else [s for s in symbols if (src / label / s).is_dir()]
        if label not in REAL_LABELS:                        # the bucket is slow for many reads: one copy to local disk
            local = work / "in" / tag(a) / label
            shutil.rmtree(local, ignore_errors=True)
            for s in syms:
                shutil.copytree(src / label / s, local / s)
            a.src = str(work / "in" / tag(a))
        # B. the generated side
        shutil.rmtree(work / "gen" / tag(a) / label, ignore_errors=True)
        if label != "real_floor":
            failed = run_pool([(f"{label} {s}", me(a, "prep-gen", label, s), work / "logs" / f"gen_{label}_{s}.txt", None, None) for s in syms], a.workers, work)
            if failed:
                log(f"{label}: conversion failed for {sorted(failed)}; not scored")
                bad += 1
                continue
        # C. one wrapper run per (set, depth, stock)
        stopped_ids = {}                                    # stock -> starts whose rollout was stopped by the sampler
        for e in (sample or {}).get("stopped_rollouts", []):
            stopped_ids.setdefault(e["symbol"], []).append(e["real_id"])
        tasks = []
        for set_name, spec in starts["sets"].items():
            for sym in syms:
                ws = set_windows(starts, sym, set_name)[: a.first]
                if not ws:
                    continue
                for d in spec["depths"]:
                    g = gen_dir(a, label, sym, d)
                    use = [w for w in ws if (g / gen_name(sym, "message", w["real_id"])).exists()]
                    if not use:
                        continue                              # e.g. the deep depths of a label sampled with --max-depth 8000
                    if len(use) != len(ws) and not a.partial and not stopped_ids.get(sym):
                        log(f"{label} {sym} {set_name} depth {d}: {len(use)} of {len(ws)} starts have a rollout; not scored (use --partial for a smoke run)")
                        continue
                    # with stopped rollouts: the starts that still have a block are scored, and the cell says how many are missing
                    base = work / "bench" / label / set_name / f"d{d:05d}" / sym / sym / DATE
                    dirs = {k: base / k for k in ("data_real", "data_cond", "data_gen")}
                    for p in dirs.values():
                        shutil.rmtree(p, ignore_errors=True)
                        p.mkdir(parents=True)
                    for w in use:
                        rid = w["real_id"]
                        for kind in ("message", "orderbook"):
                            os.symlink(real_dir(a, sym, d, "real") / real_name(sym, kind, rid), dirs["data_real"] / real_name(sym, kind, rid))
                            os.symlink(g / gen_name(sym, kind, rid), dirs["data_gen"] / gen_name(sym, kind, rid))
                            if a.legacy and not a.no_cond:
                                os.symlink(BUNDLE / "data" / "ref" / sym / "cond" / real_name(sym, kind, rid), dirs["data_cond"] / real_name(sym, kind, rid))
                    out = work / "out" / out_label / set_name / f"d{d:05d}" / sym
                    shutil.rmtree(out, ignore_errors=True)
                    out.mkdir(parents=True)
                    cmd = [bench_py, "-B", str(runner), "--clone", str(clone), "--real", str(dirs["data_real"]), "--gen", str(dirs["data_gen"]),
                           "--cond", str(dirs["data_cond"]), "--out", str(out / "scores.json"), "--variant", label, "--period", DATE]
                    tasks.append(((set_name, d, sym), cmd, out / "runner.log", str(out), env, len(use), [w["real_id"] for w in use], len(ws)))
        tasks.sort(key=lambda t: -t[5])                    # the large ones first
        log(f"{out_label}: {len(tasks)} scoring runs ({sum(t[5] for t in tasks)} blocks), {a.workers} at a time")
        failed = run_pool([t[:5] for t in tasks], a.workers, work)
        summ = {"label": out_label, "sets": {}, "failed": {"/".join(map(str, k)): v[-600:] for k, v in failed.items()},
                "sample": sample, "legacy_400_message_windows": bool(a.legacy), "partial": bool(a.partial or a.first),
                "scored_on": socket.gethostname(), "when": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "long_score.py",
                "runner_sha256": sha(runner), "custom_scores_sha256": sha(custom), "long_score_sha256": sha(__file__),
                "starts_made": starts.get("made"), "score_bundle_made": man.get("made"), "python": sys.version.split()[0]}
        times = {}
        for s in syms:
            f = work / "gen" / tag(a) / label / s / "times.json"
            times[s] = json.loads(f.read_text()) if f.exists() else {}
        n_ok = 0
        for (set_name, d, sym), _, _, out, _, n_use, rids, n_set in tasks:
            if (set_name, d, sym) in failed or not (Path(out) / "scores.json").exists():
                continue
            entry = json.loads((Path(out) / "scores.json").read_text())
            entry.update({"name": out_label, "symbol": sym, "set": set_name, "depth": d, "n_windows": n_use, "real_ids": rids,
                          "scored_by": "experiments/14_long_scorecard/long_score.py", "runner_sha256": summ["runner_sha256"],
                          "custom_scores_sha256": summ["custom_scores_sha256"]})
            (Path(out) / "scores.json").write_text(json.dumps(entry, indent=1))
            agg = entry["aggregate"]
            cell = {"l1_mean": agg["l1_mean"], "w1_mean": agg["w1_mean"], "l1_median": agg["l1_median"], "n_windows": n_use,
                    "starts_without_a_block": n_set - n_use, "wrapper_seconds": entry.get("wall_s")}
            t = time_summary(times.get(sym, {}).get(str(d), {}), rids)
            if t:
                cell["time"] = t
            summ["sets"].setdefault(set_name, {}).setdefault(str(d), {})[sym] = cell
            n_ok += 1
        if a.legacy:                                        # the anchor: are my real blocks the scorecard's own real files?
            same = total = 0
            for s in syms:
                for w in starts["symbols"][s]["windows"]:
                    for kind in ("message", "orderbook"):
                        mine = real_dir(a, s, 0, "real") / real_name(s, kind, w["real_id"])
                        ref = BUNDLE / "data" / "ref" / s / "real" / real_name(s, kind, w["real_id"])
                        total += 1
                        same += int(mine.read_bytes() == ref.read_bytes())
            summ["real_files_equal_to_the_400_message_scorecards"] = [same, total]
        summ["seconds"] = round(time.time() - t0, 1)
        summ["scoring_runs"] = [n_ok, len(tasks)]
        top = work / "out" / out_label
        top.mkdir(parents=True, exist_ok=True)
        (top / "summary.json").write_text(json.dumps(summ, indent=1))
        tar_local = work / f"{out_label}.tar"
        with tarfile.open(tar_local, "w") as tf:
            tf.add(top / "summary.json", arcname=f"{out_label}/summary.json")
            for (set_name, d, sym), _, _, out, _, _, _, _ in tasks:
                rel = f"{out_label}/{set_name}/d{d:05d}/{sym}"
                if (Path(out) / "scores.json").exists() and (set_name, d, sym) not in failed:
                    tf.add(Path(out) / "scores.json", arcname=f"{rel}/scores.json")
                elif (Path(out) / "runner.log").exists():
                    tf.add(Path(out) / "runner.log", arcname=f"{rel}/FAILED.txt")
            for s in syms:
                f = work / "gen" / tag(a) / label / s / "times.json"
                if f.exists():
                    tf.add(f, arcname=f"{out_label}/times/{s}.json")
        shutil.copyfile(tar_local, scores / f"{out_label}.tar")
        if n_ok:
            tmp = work / f"{out_label}.json"
            tmp.write_text(json.dumps(summ, indent=1))
            shutil.copyfile(tmp, scores / f"{out_label}.json")
        log(f"{out_label}: {n_ok} of {len(tasks)} scoring runs done in {time.time() - t0:.0f} s" + (f"; FAILED: {sorted(failed)}" if failed else ""))
        bad += bool(failed) or not n_ok
        shutil.rmtree(work / "gen" / tag(a) / label, ignore_errors=True)
        shutil.rmtree(work / "bench" / label, ignore_errors=True)
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels")
    p.add_argument("--in", dest="src", required=True); p.add_argument("--work", required=True)
    p.add_argument("--scores", required=True); p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--legacy", action="store_true", help="the anchor: the 400-message scorecard's windows and rollouts, depth 0")
    p.add_argument("--partial", action="store_true", help="score whatever starts have a rollout (a smoke run; not a score)")
    p.add_argument("--first", type=int, default=None, help="a smoke run: only the first N starts of each stock and set (not a score)")
    p.add_argument("--no-cond", action="store_true", help="with --legacy: leave the context folder empty (to show the scores do not read it)")
    p.add_argument("--no-done", dest="need_done", action="store_false")
    p.add_argument("--bench-python", default=None, help="the interpreter for the benchmark wrapper (default: this one)")
    p.add_argument("labels", nargs="+")
    for name in ("prep-real", "prep-gen"):
        q = sub.add_parser(name)
        q.add_argument("--in", dest="src", required=True); q.add_argument("--work", required=True)
        q.add_argument("--symbol", required=True); q.add_argument("--label", default=None)
        q.add_argument("--legacy", action="store_true")
    a = ap.parse_args()
    sys.exit({"labels": labels, "prep-real": prep_real, "prep-gen": prep_gen}[a.cmd](a) or 0)
