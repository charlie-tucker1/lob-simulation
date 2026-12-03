# Author: Claude Code, 2026-12-01
"""Laptop-side proof (no sampling, no full scoring) that long_score.py cuts the 400-message scorecard's own
windows into the files that scorecard scored, and that the scores do not read the context folder.

    ./.venv/bin/python experiments/14_long_scorecard/check_blocks.py [--bundle DIR]

DIR is the unpacked score bundle of the 400-message scorecard (data/sim12/score_bundle/*.tar.gz); default
data/sim14/score_bundle_unpacked, unpacked there if missing (about 500 MB). Steps, written to
data/sim14/checks/blocks.json:
  1. `long_score.py prep-real --legacy` and `prep-gen --legacy` for INTC and AMZN (label ladder_M_5d_2p_seed0,
     rollouts from data/sim12/cloud_out): the generated csv files against data/sim12/{gen,sym/AMZN/gen}/<label>/,
     the real blocks against the bundle's data/ref/<SYM>/real, the floor blocks against .../gen/real_next400.
     INTC's real files of the scorecard carry the exchange's order ids, this experiment's the renumbered ones:
     for those the other five columns are compared and the ids are checked to be a one-to-one renaming.
  2. The benchmark wrapper on the first 5 INTC windows three ways: directly on the scorecard's own files;
     through long_score.py --legacy; and the same with an empty context folder (--no-cond). About 30 s of CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM12, OUT = ROOT / "data" / "sim12", ROOT / "data" / "sim14"
LABEL = "ladder_M_5d_2p_seed0"
BENCH_PY = Path(os.environ.get("LOBBENCH_PYTHON", Path.home() / "venvs" / "lobbench" / "bin" / "python"))  # the benchmark's interpreter


def msg_equal_up_to_ids(a, b):
    A = [l.split(",") for l in a.read_text().splitlines()]
    B = [l.split(",") for l in b.read_text().splitlines()]
    if len(A) != len(B) or any(x[:2] + x[3:] != y[:2] + y[3:] for x, y in zip(A, B)):
        return False
    m1, m2 = {}, {}
    return all(m1.setdefault(x[2], y[2]) == y[2] and m2.setdefault(y[2], x[2]) == x[2] for x, y in zip(A, B))


def compare(mine, ref):
    names = sorted(p.name for p in mine.glob("*.csv"))
    same = sum((mine / n).read_bytes() == (ref / n).read_bytes() for n in names)
    ids = sum(msg_equal_up_to_ids(mine / n, ref / n) for n in names if "_message_" in n and (mine / n).read_bytes() != (ref / n).read_bytes())
    return {"files": len(names), "byte_equal": int(same), "message_files_equal_up_to_a_one_to_one_renaming_of_order_ids": int(ids),
            "all_accounted_for": same + ids == len(names)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(OUT / "score_bundle_unpacked"))
    ap.add_argument("--no-wrapper", action="store_true")
    a = ap.parse_args()
    bundle = Path(a.bundle)
    if not (bundle / "lobster.py").exists():
        bundle.mkdir(parents=True, exist_ok=True)
        for t in ("code", "lob_bench", "data"):
            with tarfile.open(SIM12 / "score_bundle" / f"{t}.tar.gz") as tf:
                tf.extractall(bundle, filter="data")
        shutil.copy(SIM12 / "score_bundle" / "MANIFEST.json", bundle / "MANIFEST.json")
    shutil.copy(HERE / "starts_long.json", bundle / "starts_long.json")
    work = OUT / "tmp_check_blocks"
    shutil.rmtree(work, ignore_errors=True)
    env = dict(os.environ, LONG_BUNDLE=str(bundle))
    run = lambda *args: subprocess.run([sys.executable, str(HERE / "long_score.py"), *args], env=env, check=True, capture_output=True, text=True)
    res = {"label": LABEL, "files": {}, "script": "check_blocks.py", "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    for sym in ("INTC", "AMZN"):
        run("prep-real", "--in", str(SIM12 / "cloud_out"), "--work", str(work), "--symbol", sym, "--legacy")
        run("prep-gen", "--in", str(SIM12 / "cloud_out"), "--work", str(work), "--symbol", sym, "--legacy", "--label", LABEL)
        old = SIM12 if sym == "INTC" else SIM12 / "sym" / sym
        res["files"][sym] = {"generated": compare(work / "gen" / "legacy" / LABEL / sym / "d00000", old / "gen" / LABEL),
                             "real": compare(work / "real" / "legacy" / sym / "d00000" / "real", bundle / "data" / "ref" / sym / "real"),
                             "floor": compare(work / "real" / "legacy" / sym / "d00000" / "floor", old / "gen" / "real_next400")}
        print(sym, res["files"][sym])
    if not a.no_wrapper:
        lf = Path(os.environ.get("LOBFID", ROOT / "first_version"))          # the first version (LOB-Bench wrapper); read only
        d = work / "direct"
        for part in ("real", "cond", "gen"):
            (d / part).mkdir(parents=True)
        for i in range(1, 6):
            for kind in ("message", "orderbook"):
                for part in ("real", "cond"):
                    n = f"INTC_2019-12-30_{kind}_real_id_{i:05d}.csv"
                    os.symlink(lf / "data" / "segments" / "2019-12-30" / part / n, d / part / n)
                n = f"INTC_2019-12-30_{kind}_real_id_{i:05d}_gen_id_0.csv"
                os.symlink(SIM12 / "gen" / LABEL / n, d / "gen" / n)
        subprocess.run([str(BENCH_PY), "-B", str(lf / "lobbench_runner" / "run_scores.py"), "--clone", str(lf / "external" / "lob_bench"),
                        "--real", str(d / "real"), "--gen", str(d / "gen"), "--cond", str(d / "cond"), "--out", str(d / "scores.json"),
                        "--variant", "x", "--period", "2019-12-30"], check=True, capture_output=True, cwd=str(d), env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        direct = json.loads((d / "scores.json").read_text())
        res["wrapper_first_5_INTC_windows"] = {"l1_mean_direct_on_the_scorecards_files": direct["aggregate"]["l1_mean"]}
        for name, extra in (("through_long_score", []), ("through_long_score_empty_context_folder", ["--no-cond"])):
            sc = work / f"scores_{name}"
            run("labels", LABEL, "--in", str(SIM12 / "cloud_out"), "--work", str(work), "--scores", str(sc), "--workers", "2", "--legacy",
                "--symbols", "INTC", "--first", "5", "--bench-python", str(BENCH_PY), *extra)
            with tarfile.open(sc / f"anchor400_{LABEL}.tar") as tf:
                mine = json.load(tf.extractfile(f"anchor400_{LABEL}/main/d00000/INTC/scores.json"))
            eq = all(direct["scores"][k][m] == mine["scores"][k][m] for k in direct["scores"] for m in ("l1", "w1", "l1_ci", "w1_ci"))
            res["wrapper_first_5_INTC_windows"][name] = {"l1_mean": mine["aggregate"]["l1_mean"], "all_23_l1_w1_and_intervals_equal_to_direct": bool(eq)}
        print(res["wrapper_first_5_INTC_windows"])
    shutil.rmtree(work, ignore_errors=True)
    (OUT / "checks").mkdir(parents=True, exist_ok=True)
    (OUT / "checks" / "blocks.json").write_text(json.dumps(res, indent=1))
