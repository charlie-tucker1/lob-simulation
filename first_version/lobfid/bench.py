# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Every call into the LOB-Bench clone goes through here (directive §9.4, §9.6, §9.12, §10.2).
Assembles data/bench/<MODEL>/INTC/<PERIOD>/{data_real,data_gen,data_cond} from the canonical segments (symlinks),
runs lobbench_runner/run_scores.py under the lobbench interpreter as a subprocess, applies the empty-stream rule,
writes scores.json in the §9.12 schema, and converts distances to floor units. Imports no core module."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOBBENCH_HASH = "276baf3039bf7630b555891b9d04ad49a92b3356"
DEFAULT_SCORES = ["spread", "orderbook_imbalance", "log_inter_arrival_time", "log_time_to_cancel", "ask_volume_touch",
                  "bid_volume_touch", "ask_volume", "bid_volume", "limit_ask_order_depth", "limit_bid_order_depth",
                  "ask_cancellation_depth", "bid_cancellation_depth", "limit_ask_order_levels", "limit_bid_order_levels",
                  "ask_cancellation_levels", "bid_cancellation_levels", "vol_per_min", "ofi", "ofi_up", "ofi_stay", "ofi_down"]
CUSTOM_SCORES = ["message_type_mix", "returns"]
SCORE_NAMES = DEFAULT_SCORES + CUSTOM_SCORES
SCHEMA_KEYS = ["variant", "model", "period", "real_dir", "gen_dir", "cond_dir", "n_real", "n_gen", "L_seq", "lobbench_hash",
               "wall_s", "scores", "aggregate", "impact", "degenerate"]
SCORE_KEYS = ["l1", "l1_ci", "w1", "w1_ci", "l1_floor_units", "w1_floor_units"]
AGG_KEYS = ["l1_mean", "l1_median", "l1_iqm", "w1_mean", "w1_median", "w1_iqm", "l1_mean_floor_units"]


def lobbench_python():
    for cand in (pathlib.Path.home() / "venvs" / "lobbench" / "bin" / "python", ROOT / ".venv-lobbench" / "bin" / "python"):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("no lobbench interpreter: ~/venvs/lobbench or .venv-lobbench")


def _link(src, dst):
    src, dst = pathlib.Path(src).resolve(), pathlib.Path(dst)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        dst.write_bytes(src.read_bytes())


def assemble_layout(bench_root, model, symbol, period, real_files, gen_files, cond_files):
    base = pathlib.Path(bench_root) / model / symbol / period
    dirs = {"real_dir": base / "data_real", "gen_dir": base / "data_gen", "cond_dir": base / "data_cond"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for src in real_files:
        _link(src, dirs["real_dir"] / pathlib.Path(src).name)
    for src in gen_files:
        _link(src, dirs["gen_dir"] / pathlib.Path(src).name)
    for src in cond_files:
        _link(src, dirs["cond_dir"] / pathlib.Path(src).name)
    return dirs


def _count(d, pattern="*message*.csv"):
    return len(list(pathlib.Path(d).glob(pattern)))


def check_equal_n(real_dir, gen_dir):
    n_real, n_gen = _count(real_dir), _count(gen_dir)
    if n_real != n_gen:
        raise ValueError(f"equal n enforced: {n_real} real vs {n_gen} generated message files")
    return n_real


def empty_stream_entry(variant, period, n_real, model=None, L_seq=500, dirs=None):
    scores = {n: {"l1": 1.0, "l1_ci": [1.0, 1.0], "w1": None, "w1_ci": None, "l1_floor_units": None, "w1_floor_units": None} for n in SCORE_NAMES}
    return {"variant": variant, "model": model or variant, "period": period,
            "real_dir": str(dirs["real_dir"]) if dirs else None, "gen_dir": str(dirs["gen_dir"]) if dirs else None,
            "cond_dir": str(dirs["cond_dir"]) if dirs else None, "n_real": int(n_real), "n_gen": 0, "L_seq": L_seq,
            "lobbench_hash": LOBBENCH_HASH, "wall_s": 0.0, "scores": scores,
            "aggregate": {"l1_mean": 1.0, "l1_median": 1.0, "l1_iqm": 1.0, "w1_mean": None, "w1_median": None, "w1_iqm": None, "l1_mean_floor_units": None},
            "impact": None, "degenerate": "empty-stream",
            "note": "the library's own empty-side rule: l1_by_group returns 1 when either side is empty; W1 undefined -> null; the loader was never invoked (directive §10.2)"}


def validate_scores(d):
    missing = [k for k in SCHEMA_KEYS if k not in d]
    if missing:
        raise ValueError(f"scores.json missing keys {missing}")
    if set(d["scores"]) != set(SCORE_NAMES):
        raise ValueError(f"scores.json score set differs from the 21 + 2: {sorted(set(d['scores']) ^ set(SCORE_NAMES))}")
    for n, v in d["scores"].items():
        if [k for k in SCORE_KEYS if k not in v]:
            raise ValueError(f"score {n} missing keys")
    if [k for k in AGG_KEYS if k not in d["aggregate"]]:
        raise ValueError("aggregate missing keys")
    if d["degenerate"] not in (False, "empty-stream"):
        raise ValueError("degenerate must be false or 'empty-stream'")
    return True


def apply_floor_units(entry, floor):
    """floor: {'scores': {name: {'l1_median': x, 'w1_median': y}}} from results/floor/between-day.json."""
    out = json.loads(json.dumps(entry))
    fl = floor["scores"]
    for n, v in out["scores"].items():
        f = fl.get(n)
        if not f:
            continue
        v["l1_floor_units"] = (v["l1"] / f["l1_median"]) if (v["l1"] is not None and f.get("l1_median")) else None
        v["w1_floor_units"] = (v["w1"] / f["w1_median"]) if (v["w1"] is not None and f.get("w1_median")) else None
    fu = [v["l1_floor_units"] for v in out["scores"].values() if v["l1_floor_units"] is not None]
    out["aggregate"]["l1_mean_floor_units"] = (sum(fu) / len(fu)) if fu else None
    return out


def _subprocess_runner(clone, dirs, out_path, python=None, n_seq=None, variant=None, period=None):
    cmd = [python or lobbench_python(), str(ROOT / "lobbench_runner" / "run_scores.py"), "--clone", str(clone),
           "--real", str(dirs["real_dir"]), "--gen", str(dirs["gen_dir"]), "--cond", str(dirs["cond_dir"]),
           "--out", str(out_path), "--variant", str(variant), "--period", str(period)]
    if n_seq:
        cmd += ["--n-seq", str(n_seq)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"run_scores.py failed ({r.returncode}):\n{r.stderr[-4000:]}")
    return json.loads(pathlib.Path(out_path).read_text())


def run_scores(dirs, variant, period, out_path, runner=None, clone=ROOT / "external" / "lob_bench", n_seq=None, python=None, L_seq=500, model=None):
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_real = _count(dirs["real_dir"])
    if _count(dirs["gen_dir"]) == 0:
        entry = empty_stream_entry(variant, period, n_real, model=model, L_seq=L_seq, dirs=dirs)
        validate_scores(entry)
        out_path.write_text(json.dumps(entry, indent=2) + "\n")
        return entry
    check_equal_n(dirs["real_dir"], dirs["gen_dir"])
    runner = runner or _subprocess_runner
    t0 = time.time()
    raw = runner(clone=clone, dirs=dirs, out_path=out_path, python=python, n_seq=n_seq, variant=variant, period=period)
    entry = dict(raw)
    entry.setdefault("variant", variant)
    entry.setdefault("model", model or variant)
    entry.setdefault("period", period)
    entry.setdefault("real_dir", str(dirs["real_dir"]))
    entry.setdefault("gen_dir", str(dirs["gen_dir"]))
    entry.setdefault("cond_dir", str(dirs["cond_dir"]))
    entry.setdefault("n_real", n_real)
    entry.setdefault("n_gen", _count(dirs["gen_dir"]))
    entry.setdefault("L_seq", L_seq)
    entry.setdefault("lobbench_hash", LOBBENCH_HASH)
    entry.setdefault("wall_s", round(time.time() - t0, 2))
    entry.setdefault("impact", None)
    entry.setdefault("degenerate", False)
    floor_path = ROOT / "results" / "floor" / "between-day.json"
    if floor_path.exists():
        entry = apply_floor_units(entry, json.loads(floor_path.read_text()))
    validate_scores(entry)
    out_path.write_text(json.dumps(entry, indent=2) + "\n")
    return entry


def segment_files(date, symbol="INTC", root=ROOT):
    seg = pathlib.Path(root) / "data" / "segments" / date
    real = sorted((seg / "real").glob(f"{symbol}_{date}_*_real_id_*.csv"))
    cond = sorted((seg / "cond").glob(f"{symbol}_{date}_*_real_id_*.csv"))
    return real, cond
