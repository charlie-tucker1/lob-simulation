# Author: Claude Code, 2026-12-01
"""Compare the score files of a remotely scored label (a tar written by remote_score.py) with the
score files local scoring wrote for the same label.

    ../../.venv/bin/python compare_remote_score.py --tar data/sim12/cloud_scores_check/<label>.tar

For every symbol: the 23 L1 and the 23 W1 values, their confidence intervals, the aggregates and
the checks of the folder must be EQUAL (as numbers, exactly); anything else that differs is
listed by key. Result: results.json, remote_score_check.<label>.
"""
from __future__ import annotations

import argparse
import json
import tarfile

from common import SYMBOL, log, sym_root, update_results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True); ap.add_argument("--seconds", type=float, default=None); ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    res = {"tar": a.tar, "symbols": {}, "script": "compare_remote_score.py", "wall_seconds_of_the_whole_job": a.seconds, "workers": a.workers}
    with tarfile.open(a.tar) as tf:
        names = tf.getnames()
        label = names[0].split("/")[0]
        summary = json.load(tf.extractfile(f"{label}/summary.json"))
        for n in sorted(names):
            if not n.endswith("/scores.json"):
                continue
            sym = n.split("/")[1]
            remote = json.load(tf.extractfile(n))
            local = json.loads((sym_root(sym) / "scores" / label / "scores.json").read_text())
            l1 = sum(remote["scores"][k]["l1"] != local["scores"][k]["l1"] for k in local["scores"])
            w1 = sum(remote["scores"][k]["w1"] != local["scores"][k]["w1"] for k in local["scores"])
            ci = sum(remote["scores"][k][c] != local["scores"][k][c] for k in local["scores"] for c in ("l1_ci", "w1_ci"))
            other = sorted(k for k in set(remote) | set(local) if k != "scores" and remote.get(k) != local.get(k))
            res["symbols"][sym] = {"statistics": len(local["scores"]), "same_statistics": set(remote["scores"]) == set(local["scores"]),
                                   "l1_values_differing": int(l1), "w1_values_differing": int(w1), "confidence_intervals_differing": int(ci),
                                   "aggregate_equal": remote["aggregate"] == local["aggregate"], "checks_equal": remote["checks"] == local["checks"],
                                   "n_windows_equal": remote["n_windows"] == local["n_windows"],
                                   "hashes_equal": all(remote[k] == local[k] for k in ("runner_sha256", "custom_scores_sha256", "starts_sha256", "lobbench_hash")),
                                   "other_keys_differing": other, "remote_seconds": remote["total_wall_s"], "local_seconds": local["total_wall_s"]}
    s = res["symbols"]
    res.update({"label": label, "symbols_compared": len(s), "failed_remotely": summary.get("failed", {}),
                "symbols_with_all_46_values_equal": sum(v["l1_values_differing"] == 0 and v["w1_values_differing"] == 0 and v["same_statistics"] for v in s.values()),
                "symbols_with_everything_but_paths_equal": sum(v["aggregate_equal"] and v["checks_equal"] and v["hashes_equal"] and v["confidence_intervals_differing"] == 0 for v in s.values()),
                "keys_that_differ_anywhere": sorted({k for v in s.values() for k in v["other_keys_differing"]}),
                "cpu_seconds_scoring_sum": sum(v["remote_seconds"] for v in s.values()), "label_seconds": summary.get("seconds")})
    update_results("remote_score_check", res, f"{label} ({len(s)} symbols)")
    log(f"{label}: {res['symbols_compared']} symbols compared; all 23 L1 and 23 W1 equal on {res['symbols_with_all_46_values_equal']}; "
        f"aggregates, checks, hashes and intervals equal on {res['symbols_with_everything_but_paths_equal']}; keys that differ: {res['keys_that_differ_anywhere']}; "
        f"label scored in {res['label_seconds']} s (sum over symbols {res['cpu_seconds_scoring_sum']:.0f} s)")
