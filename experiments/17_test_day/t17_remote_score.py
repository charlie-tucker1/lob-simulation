# Author: Claude Code, 2026-12-01
"""Convert and score the scorecard's rollouts on a machine that has only the score bundle.

Experiment 17's copy of experiments/12_sim_scorecard/remote_score.py (started by t17_score.sh;
t17_prep.py puts it into the day's score bundle as remote_score.py). Three changes, nothing else:
  1. the day is the bundle's (MANIFEST.json "date") instead of a constant, and it is passed to
     every file name (the benchmark's loader reads the date from the names);
  2. the label `real_next400` (the floor) is scored from the csv files of the bundle
     (data/floor/<SYMBOL>/), which t17_prep.py wrote with the converter: there is nothing to convert;
  3. scores.json records `scored_by` as this file.
It reads nothing outside the bundle folder and the folders it is given.

    python remote_score.py labels --in IN --work WORK --scores SCORES --workers N LABEL [LABEL ...]
        IN/<label>/<SYMBOL>/{rollouts.npz,sample.json}   what cloud_sample.py wrote
        SCORES/<label>.tar    one file per label: <label>/<SYMBOL>/{scores.json,sample.json,runner.log}
                              and <label>/summary.json
        SCORES/<label>.json   the summary over symbols, written LAST; a label that has it is skipped
    python remote_score.py one --in IN --work WORK --label LABEL --symbol SYMBOL
        one symbol of one label (what a worker runs): convert, check, score

Per symbol this is what the laptop's convert.py and score.py do, with the same code for the
rows (lobster.py), the same checks, the same benchmark wrapper called the same way, and the
same fields added to scores.json. The real windows, the real streams (for the book each
rollout starts from) and the benchmark come from the bundle.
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

BUNDLE = Path(__file__).resolve().parent
DATE = json.loads((BUNDLE / "MANIFEST.json").read_text())["date"]     # the bundle's day
FLOOR = "real_next400"                                    # scored from the bundle's own csv files
N_ROWS = 400
NEEDED = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest():
    return json.loads((BUNDLE / "MANIFEST.json").read_text())


def ref_file(sym, part, kind, rid):
    return BUNDLE / "data" / "ref" / sym / part / f"{sym}_{DATE}_{kind}_real_id_{int(rid):05d}.csv"


# ----------------------------------------------------------------------------- one symbol

def convert(label, sym, src, gen):
    """rollouts.npz -> the csv files (convert.py's loop). Returns the counts convert.py returns."""
    import numpy as np

    import lobster as L
    windows = json.loads((BUNDLE / "starts_all.json").read_text())["symbols"][sym]["windows"]
    with np.load(src / "rollouts.npz") as z:
        roll = {k: z[k] for k in z.files}
    if len(roll["real_id"]) != len(windows):
        raise SystemExit(f"{sym}: {len(roll['real_id'])} rollouts, the scorecard has {len(windows)} windows")
    with np.load(BUNDLE / "data" / "streams" / f"{sym}.npz") as z:
        stream = {k: z[k] for k in z.files}
    g0 = {w["real_id"]: w["g0"] for w in windows}
    day = L.DayBook(stream)
    order = np.argsort([g0[int(r)] for r in roll["real_id"]])
    info = {"windows": 0, "messages_used": 0, "rows": 0, "replace_cut_at_end": 0}
    for j in order:
        rid = int(roll["real_id"][j])
        cont = {k: roll[k][j] for k in NEEDED}
        if (np.diff(cont["ts"]) < 0).any() or cont["ts"][0] < stream["ts"][g0[rid] - 1]:
            raise ValueError(f"window {rid}: the clock runs backwards")
        msg, books, src_i, _ = L.rows_from_stream(cont, day.at(g0[rid]))
        if len(msg) < N_ROWS:
            raise ValueError(f"window {rid}: {len(msg)} rows, {N_ROWS} needed")
        info["replace_cut_at_end"] += int(len(msg) > N_ROWS and src_i[N_ROWS] == src_i[N_ROWS - 1])
        info["messages_used"] += int(src_i[N_ROWS - 1]) + 1
        L.write_pair(gen, rid, msg[:N_ROWS], books[:N_ROWS], symbol=sym, date=DATE)
        info["windows"] += 1
        info["rows"] += N_ROWS
    return info, windows


def check_folder(gen, windows, symbol):
    """score.py's check of a folder of rollouts, unchanged."""
    import numpy as np

    import lobster as L
    c = {"files": 0, "rows": 0, "crossed_or_locked_book_rows": 0, "one_sided_book_rows": 0,
         "time_goes_back": 0, "starts_before_context_end": 0, "bad_event_type": 0, "bad_direction": 0,
         "non_positive_size": 0, "order_id_over_int32": 0, "event_type_counts": {}}
    types = np.zeros(8, np.int64)
    for w in windows:
        rid = w["real_id"]
        t, m, b = L.read_pair(gen, rid, symbol=symbol, date=DATE)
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


def worst(scores, key="l1", k=3):
    rows = sorted(((v[key], n) for n, v in scores.items() if v[key] is not None), reverse=True)
    return [{"statistic": n, key: round(x, 4)} for x, n in rows[:k]]


def one(a):
    """Convert, check and score one symbol of one label; everything lands in WORK/out/<label>/<SYMBOL>/."""
    sys.path[:0] = [str(BUNDLE), str(BUNDLE / "pylib")]
    import lobster as L
    t0 = time.time()
    label, sym = a.label, a.symbol
    work = Path(a.work)
    src = Path(a.src) / label / sym
    gen = work / "gen" / label / sym
    out = work / "out" / label / sym
    out.mkdir(parents=True, exist_ok=True)
    if label == FLOOR:                                    # the second real sample: csv files of the bundle, nothing to convert
        gen = BUNDLE / "data" / "floor" / sym
        windows = json.loads((BUNDLE / "starts_all.json").read_text())["symbols"][sym]["windows"]
        conv = {"windows": len(windows), "rows": N_ROWS * len(windows), "what": "rows seg_row+500 .. seg_row+899 of the day (real)"}
    else:
        shutil.rmtree(gen, ignore_errors=True)
        conv, windows = convert(label, sym, src, gen)
    t_conv = time.time() - t0
    checks = check_folder(gen, windows, sym)
    base = work / "bench" / label / sym / sym / DATE                    # score.py's layout, as symbolic links
    dirs = {k: base / k for k in ("data_real", "data_cond", "data_gen")}
    for d in dirs.values():
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for w in windows:
        rid = w["real_id"]
        for kind in ("message", "orderbook"):
            os.symlink(ref_file(sym, "real", kind, rid), dirs["data_real"] / ref_file(sym, "real", kind, rid).name)
            os.symlink(ref_file(sym, "cond", kind, rid), dirs["data_cond"] / ref_file(sym, "cond", kind, rid).name)
            os.symlink(gen / L.gen_name(kind, rid, symbol=sym, date=DATE), dirs["data_gen"] / L.gen_name(kind, rid, symbol=sym, date=DATE))
    runner, custom, clone = BUNDLE / "runner" / "run_scores.py", BUNDLE / "runner" / "custom_scores.py", BUNDLE / "lob_bench"
    score_file = out / "scores.json"
    cmd = [sys.executable, "-B", str(runner), "--clone", str(clone), "--real", str(dirs["data_real"]),
           "--gen", str(dirs["data_gen"]), "--cond", str(dirs["data_cond"]), "--out", str(score_file),
           "--variant", label, "--period", DATE]
    # the wrapper asks git for the clone's commit; the bundle carries the commit, not the repository
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PATH=str(BUNDLE / "bin") + os.pathsep + os.environ.get("PATH", ""))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(out), env=env)
    (out / "runner.log").write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
    if r.returncode != 0:
        raise SystemExit(f"{label} {sym}: the benchmark wrapper failed ({r.returncode})\n{r.stderr[-3000:]}")
    man = manifest()
    entry = json.loads(score_file.read_text())
    entry.update({"name": label, "gen_source": str(gen), "n_windows": len(windows), "smoke": False,
                  "checks": checks, "worst3_l1": worst(entry["scores"], "l1"), "worst3_w1": worst(entry["scores"], "w1"),
                  "runner_sha256": sha(runner), "custom_scores_sha256": sha(custom), "starts_sha256": man["starts_sha256"][sym],
                  "symbol": sym, "scored_by": "experiments/17_test_day/t17_remote_score.py (score bundle)",
                  "total_wall_s": round(time.time() - t0, 1), "scored_on": socket.gethostname(),
                  "score_bundle": {"made": man["made"], "data_sha256": man["files"]["data.tar.gz"], "python": sys.version.split()[0]},
                  "convert_seconds": round(t_conv, 1)})
    score_file.write_text(json.dumps(entry, indent=1))
    info = json.loads((src / "sample.json").read_text()) if label != FLOOR else {"label": label, "symbol": sym, "date": DATE}
    info["convert"] = conv
    (out / "sample.json").write_text(json.dumps(info, indent=1))
    agg = entry["aggregate"]
    log(f"{label} {sym}: mean L1 {agg['l1_mean']:.4f}  mean W1 {agg['w1_mean']:.4f}  ({entry['total_wall_s']:.0f} s, convert {t_conv:.0f} s)")
    if label != FLOOR:
        shutil.rmtree(gen, ignore_errors=True)                   # 80,000 rows of csv per symbol: not kept
    shutil.rmtree(work / "bench" / label / sym, ignore_errors=True)


def verify(a):
    """The unpacked bundle against its manifest: the three archives' hashes, the wrapper files, the interpreter."""
    man = manifest()
    bad = [f for f, h in man["files"].items() if sha(BUNDLE / f) != h]
    bad += [n for n, f in (("run_scores.py", "runner_sha256"), ("custom_scores.py", "custom_scores_sha256")) if sha(BUNDLE / "runner" / n) != man[f]]
    here, made = sys.version.split()[0], man["python"]
    if here.split(".")[:2] != made.split(".")[:2]:               # the packages are pinned; the patch level of Python may differ
        bad.append(f"Python {here} (the bundle was made for {made})")
    if bad:
        log(f"the bundle does not match its manifest: {bad}")
        return 1
    log(f"bundle of {man['made']}: {len(man['symbols'])} symbols, benchmark commit {man['lob_bench_commit'][:12]}, made for Python {made}, "
        f"this is Python {here}: verified")
    return 0


# ----------------------------------------------------------------------------- labels

def summary_of(label, done, failed, seconds):
    syms = sorted(done)
    s = {"label": label, "symbols": {k: {"l1_mean": v["aggregate"]["l1_mean"], "w1_mean": v["aggregate"]["w1_mean"],
                                        "l1_median": v["aggregate"]["l1_median"], "n_windows": v["n_windows"]} for k, v in sorted(done.items())},
         "n_symbols": len(syms), "symbols_key": " ".join(syms), "failed": failed, "seconds": round(seconds, 1),
         "scored_on": socket.gethostname(), "when": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "remote_score.py"}
    if syms:
        s["l1_mean_over_symbols"] = sum(done[k]["aggregate"]["l1_mean"] for k in syms) / len(syms)
        s["w1_mean_over_symbols"] = sum(done[k]["aggregate"]["w1_mean"] for k in syms) / len(syms)
    return s


def labels(a):
    work, scores, src = Path(a.work), Path(a.scores), Path(a.src)
    scores.mkdir(parents=True, exist_ok=True)
    order = manifest()["symbols"]
    bad = 0
    for label in a.labels:
        if (scores / f"{label}.json").exists():
            log(f"{label}: scored already ({scores / (label + '.json')})")
            continue
        if not (src / label).is_dir() or (a.need_done and not (src / label / "DONE").exists()):   # the sampling job writes DONE last
            log(f"{label}: no finished rollouts at {src / label}" + (" (no DONE file)" if a.need_done else "") + "; not scored")
            bad += 1
            continue
        t0 = time.time()
        local = work / "in" / label                               # the bucket is slow for many reads: one copy to local disk
        shutil.rmtree(local, ignore_errors=True)
        shutil.copytree(src / label, local)
        syms = [s for s in order if (local / s / "rollouts.npz").exists() and (local / s / "sample.json").exists()]
        if label == FLOOR:
            syms = [s for s in order if (BUNDLE / "data" / "floor" / s).is_dir()]
        unknown = sorted(p.name for p in local.iterdir() if p.is_dir() and p.name not in order)
        log(f"{label}: {len(syms)} symbols, {a.workers} at a time" + (f"; not in the bundle, skipped: {unknown}" if unknown else ""))
        todo, running, failed = list(syms), [], {}
        while todo or running:
            while todo and len(running) < a.workers:
                s = todo.pop(0)
                lg = open(work / f"log_{label}_{s}.txt", "w")
                p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "one", "--in", str(work / "in"), "--work", str(work),
                                      "--label", label, "--symbol", s], stdout=lg, stderr=subprocess.STDOUT)
                running.append((s, p, lg))
            time.sleep(1)
            for s, p, lg in list(running):
                if p.poll() is not None:
                    running.remove((s, p, lg))
                    lg.close()
                    tail = (work / f"log_{label}_{s}.txt").read_text()[-1500:]
                    if p.returncode != 0:
                        failed[s] = tail
                        log(f"{label} {s}: FAILED (exit {p.returncode}): {tail[-400:]}")
                    else:
                        print(tail.strip().splitlines()[-1] if tail.strip() else f"{label} {s}: done", flush=True)
        out = work / "out" / label
        out.mkdir(parents=True, exist_ok=True)
        done = {s: json.loads((out / s / "scores.json").read_text()) for s in syms if s not in failed and (out / s / "scores.json").exists()}
        summ = summary_of(label, done, failed, time.time() - t0)
        (out / "summary.json").write_text(json.dumps(summ, indent=1))
        tar_local = work / f"{label}.tar"
        with tarfile.open(tar_local, "w") as tf:                  # one whole file per label goes to the bucket
            tf.add(out / "summary.json", arcname=f"{label}/summary.json")
            for s in sorted(done):
                for name in ("scores.json", "sample.json", "runner.log"):
                    tf.add(out / s / name, arcname=f"{label}/{s}/{name}")
            for s in failed:
                tf.add(work / f"log_{label}_{s}.txt", arcname=f"{label}/{s}/FAILED.txt")
        shutil.copyfile(tar_local, scores / f"{label}.tar")
        if done:                                                  # the summary last: its presence says the tar is complete
            tmp = work / f"{label}.json"
            tmp.write_text(json.dumps(summ, indent=1))
            shutil.copyfile(tmp, scores / f"{label}.json")
        mean = f"mean L1 over them {summ['l1_mean_over_symbols']:.4f}" if done else "nothing scored"
        log(f"{label}: {len(done)} of {len(syms)} symbols scored in {time.time() - t0:.0f} s; {mean}"
            + (f"; FAILED: {sorted(failed)}" if failed else ""))
        bad += bool(failed) or not done
        shutil.rmtree(local, ignore_errors=True)
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels")
    p.add_argument("--in", dest="src", required=True); p.add_argument("--work", required=True)
    p.add_argument("--scores", required=True); p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--no-done", dest="need_done", action="store_false",
                   help="score a label folder that has no DONE file (rollouts sampled on this machine, known to be complete)")
    p.add_argument("labels", nargs="+")
    q = sub.add_parser("one")
    q.add_argument("--in", dest="src", required=True); q.add_argument("--work", required=True)
    q.add_argument("--label", required=True); q.add_argument("--symbol", required=True)
    sub.add_parser("verify")
    a = ap.parse_args()
    sys.exit({"labels": labels, "one": one, "verify": verify}[a.cmd](a))
