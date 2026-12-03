# Author: Claude Code, 2026-11-24; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Dry run of the one-line repair of the `returns` score: recompute that one statistic for every scored simulator and
every real-against-real pair through LOB-Bench's own run_benchmark, with "discrete": True. Reads results/ and the exported
books under data/bench/, writes only next to this script. Changes no score file. Run with the LOB-Bench interpreter:
~/venvs/lobbench/bin/python rulers/returns_dryrun/dryrun.py"""
import json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "lob_bench")); sys.path.insert(0, str(ROOT / "lobbench_runner"))
sys.dont_write_bytecode = True
import numpy as np
import data_loading, run_bench, scoring
import custom_scores
OUT = pathlib.Path(__file__).resolve().parent / "returns_discrete.json"
done = json.loads(OUT.read_text()) if OUT.exists() else {}
cfg = {"returns": {**custom_scores.CONFIG["returns"], "discrete": True}}
paths = sorted((ROOT / "results").glob("*/scores.json")) + sorted((ROOT / "results" / "floor" / "pairs").glob("*/scores.json"))
for sp in paths:
    sc = json.loads(sp.read_text())
    key = ("floor/" if sp.parent.parent.name == "pairs" else "") + sp.parent.name
    if key in done or sc.get("degenerate") or "returns" not in sc.get("scores", {}) or not sc.get("gen_dir"):
        continue
    t0 = time.time()
    loader = data_loading.Simple_Loader(sc["real_dir"], sc["gen_dir"], sc["cond_dir"])
    for s in loader:
        s.materialize()
    scores, _, _ = scoring.run_benchmark(loader, cfg, run_bench.DEFAULT_METRICS)
    md = scores["returns"]; f = lambda x: None if x is None else float(x)
    done[key] = {"l1": f(md["l1"][0]), "l1_ci": [f(v) for v in md["l1"][1]], "w1": f(md["wasserstein"][0]), "w1_ci": [f(v) for v in md["wasserstein"][1]],
                 "stored_l1": sc["scores"]["returns"]["l1"], "stored_w1": sc["scores"]["returns"]["w1"], "wall_s": round(time.time() - t0, 2)}
    OUT.write_text(json.dumps(done, indent=1) + "\n")
    print(key, done[key]["l1"], "stored", done[key]["stored_l1"], "w1", done[key]["w1"], "stored", done[key]["stored_w1"], "wall", done[key]["wall_s"], flush=True)
print("total", len(done))
