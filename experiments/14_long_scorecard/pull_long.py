# Author: Claude Code, 2026-12-01
"""Long-rollout scores made on a remote machine -> data/sim14/scores/ and experiments/14_long_scorecard/results.json.

    (first copy <bucket>/sim/scores_long to data/sim14/cloud_scores)
    ./.venv/bin/python experiments/14_long_scorecard/pull_long.py

Every complete label of data/sim14/cloud_scores (its .json is there: the job writes it last) is
unpacked to data/sim14/scores/<label>/<set>/d<depth>/<SYM>/scores.json, and results.json is
rebuilt from ALL of them, so the command can be run any number of times.

results.json
    definition, sets          what is scored (from starts_long.json)
    floor.<set>.<depth>.<SYM> mean L1 (23 statistics) of the second real sample (label real_floor)
    labels.<label>.<set>.<depth>
        floors                mean over the set's stocks of  L1 of the label / L1 of the floor  (same stock,
                              same depth, same starts): 1.0 = as close to the real block as real data is to itself
        l1_mean, floor        the two means over stocks that the ratio is made of
        floors_without_clock_statistics   the same ratio from the 20 statistics that do not read the clock (all but
                              log_inter_arrival_time, log_time_to_cancel, vol_per_min)
        l1_by_statistic, floor_l1_by_statistic   mean over stocks of each statistic's L1, label and floor
        time_ratio            simulated / real market time of the 400 messages of the block: geometric mean over
                              stocks of (median over starts simulated) / (median over starts real)
        time_ratio_cumulative the same from the start of the rollout to the end of the block
        per_stock.<SYM>       l1_mean, floor, floors, time_ratio, n_windows
        missing_stocks        stocks of the set with no score at this depth (the wrapper failed); the means are
                              over the others
        starts_without_a_block  starts whose rollout was stopped by the sampler before this depth (no valid
                              message could be drawn); the label is scored on the other starts
    labels.<label>.stopped_rollouts   which rollouts, at which message, and the book they stopped on
    checks                    the anchor against the 400-message scorecard, the two real labels, the sampler check
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data" / "sim14"
SIM12 = ROOT / "data" / "sim12"


def write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def geo(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def unpack(src):
    done = []
    for js in sorted(src.glob("*.json")):
        tar = src / f"{js.stem}.tar"
        if not tar.exists():
            continue
        dest = OUT / "scores"
        mark = dest / js.stem / ".pulled"
        if not mark.exists() or mark.read_text() != str(tar.stat().st_mtime_ns):
            with tarfile.open(tar) as tf:
                tf.extractall(dest, filter="data")
            mark.write_text(str(tar.stat().st_mtime_ns))
        done.append(js.stem)
    return done


CLOCK_STATS = ("log_inter_arrival_time", "log_time_to_cancel", "vol_per_min")     # the three statistics that read the clock


def stat_l1(label, set_name, d, sym):
    """{statistic: L1} of one scoring run, from its score file (None if it is not there)."""
    p = OUT / "scores" / label / set_name / f"d{int(d):05d}" / sym / "scores.json"
    if not p.exists():
        return None
    return {k: v["l1"] for k, v in json.loads(p.read_text())["scores"].items() if v["l1"] is not None}


def old_scores(label, sym):
    p = (SIM12 / "scores" / label / "scores.json") if sym == "INTC" else (SIM12 / "sym" / sym / "scores" / label / "scores.json")
    return json.loads(p.read_text()) if p.exists() else None


def anchor_check(label, old_label):
    """anchor400_<label>: this experiment's path on the 400-message scorecard's windows against that scorecard's own file."""
    base = OUT / "scores" / f"anchor400_{label}"
    if not (base / "summary.json").exists():
        return None
    summ = json.loads((base / "summary.json").read_text())
    res = {"real_files_equal_to_the_400_message_scorecards": summ.get("real_files_equal_to_the_400_message_scorecards"), "stocks": {}}
    for sym, cell in summ["sets"].get("main", {}).get("0", {}).items():
        new = json.loads((base / "main" / "d00000" / sym / "scores.json").read_text())
        old = old_scores(old_label, sym)
        if old is None:
            continue
        diffs = [abs(new["scores"][k][m] - old["scores"][k][m]) for k in old["scores"] for m in ("l1", "w1")
                 if old["scores"][k][m] is not None and new["scores"][k][m] is not None]
        res["stocks"][sym] = {"l1_mean_here": new["aggregate"]["l1_mean"], "l1_mean_400_message_scorecard": old["aggregate"]["l1_mean"],
                              "n_windows": cell["n_windows"], "statistics_compared": len(diffs) // 2,
                              "largest_difference_of_any_l1_or_w1": max(diffs) if diffs else None,
                              "all_equal_exactly": bool(diffs) and max(diffs) == 0.0 and set(new["scores"]) == set(old["scores"]),
                              "file_of_the_400_message_scorecard": f"data/sim12/{'scores' if sym == 'INTC' else 'sym/' + sym + '/scores'}/{old_label}/scores.json"}
    return res


def main():
    src = OUT / "cloud_scores"
    done = unpack(src)
    starts = json.loads((HERE / "starts_long.json").read_text())
    res = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "pull_long.py",
           "definition": {
               "date": starts["date"], "block_rows": starts["block_rows"],
               "depth": "counted in generated MESSAGES: the block at depth d is the first 400 rows from message d of the rollout on, "
                        "compared with the first 400 real rows from real message (start + d) on",
               "floor": "the next 400 real rows (rows 400 to 799 from real message start + d), scored as if generated (label real_floor)",
               "floors": "per stock L1 of the label / L1 of the floor at the same depth and starts, then the mean over the set's stocks",
               "starts_rule": starts["rule"], "starts_made": starts["made"]},
           "sets": {k: {"depths": v["depths"], "messages_per_rollout": v["messages_per_rollout"], "stocks": v["symbols"],
                        "n_stocks": v["n_symbols"], "n_starts": v["n_windows"]} for k, v in starts["sets"].items()},
           "excluded_stocks": starts["excluded"], "floor": {}, "labels": {}, "checks": {}}
    summaries = {l: json.loads((src / f"{l}.json").read_text()) for l in done}
    floor = summaries.get("real_floor", {}).get("sets", {})
    for set_name, by_depth in floor.items():
        res["floor"][set_name] = {d: {s: c["l1_mean"] for s, c in cells.items()} for d, cells in by_depth.items()}
    for label, summ in sorted(summaries.items()):
        if label.startswith("anchor400_") or summ.get("partial"):
            continue
        sample = summ.get("sample") or {}
        entry = {"scored": summ["when"], "scoring_runs": summ.get("scoring_runs"), "failed_runs": sorted(summ.get("failed", {})),
                 "seconds_scoring": summ.get("seconds")}
        if sample:
            entry.update({"parameters": sample.get("parameters"), "n_ctx": sample.get("config", {}).get("n_ctx"),
                          "context_messages": sample.get("context_messages"), "time_tilt": sample.get("time_tilt"),
                          "seed": sample.get("seed"), "deep_sampled": sample.get("deep_sampled"),
                          "sample_seconds": sample.get("sample_seconds"), "sample_wall_seconds": sample.get("wall_seconds"),
                          "messages": sample.get("messages"), "messages_per_second": sample.get("messages_per_second"),
                          "rejected_draws": sample.get("rejected_draws"), "draws": sample.get("draws"),
                          "forced_adds": sample.get("repaired_messages_forced_add"), "peak_gpu_mb": sample.get("peak_gpu_mb"),
                          "checkpoint_sha256": sample.get("checkpoint_sha256"), "groups": sample.get("groups"),
                          "stopped_rollouts": sample.get("stopped_rollouts", [])})
        for set_name, spec in starts["sets"].items():
            for d in map(str, spec["depths"]):
                cells = summ["sets"].get(set_name, {}).get(d, {})
                fl = res["floor"].get(set_name, {}).get(d, {})
                per, missing = {}, []
                for s in spec["symbols"]:
                    if s in cells and s in fl and fl[s]:
                        t = cells[s].get("time") or {}
                        per[s] = {"l1_mean": cells[s]["l1_mean"], "floor": fl[s], "floors": cells[s]["l1_mean"] / fl[s],
                                  "time_ratio": t.get("block_ratio_of_medians"), "time_ratio_cumulative": t.get("cumulative_ratio_of_medians"),
                                  "n_windows": cells[s]["n_windows"], "starts_without_a_block": cells[s].get("starts_without_a_block", 0),
                                  "blocks_with_clock_past_16h": t.get("blocks_with_clock_past_16h"),
                                  "crossed_or_locked_book_rows": t.get("crossed_or_locked_book_rows"), "one_sided_book_rows": t.get("one_sided_book_rows")}
                    else:
                        missing.append(s)
                if not per:
                    continue
                n = len(per)
                # the same without the three statistics that read the clock, and the mean L1 of every statistic
                rest, by_stat, by_stat_floor = [], {}, {}
                for sname in per:
                    a, b = stat_l1(label, set_name, d, sname), stat_l1("real_floor", set_name, d, sname)
                    if not a or not b:
                        continue
                    keep = [k for k in a if k in b and k not in CLOCK_STATS]
                    if keep and sum(b[k] for k in keep) > 0:
                        per[sname]["floors_without_clock_statistics"] = sum(a[k] for k in keep) / sum(b[k] for k in keep)
                        rest.append(per[sname]["floors_without_clock_statistics"])
                    for k in a:
                        if k in b:
                            by_stat.setdefault(k, []).append(a[k]); by_stat_floor.setdefault(k, []).append(b[k])
                entry.setdefault(set_name, {})[d] = {
                    "floors": sum(v["floors"] for v in per.values()) / n, "l1_mean": sum(v["l1_mean"] for v in per.values()) / n,
                    "floor": sum(v["floor"] for v in per.values()) / n,
                    "time_ratio": geo([v["time_ratio"] for v in per.values()]),
                    "time_ratio_cumulative": geo([v["time_ratio_cumulative"] for v in per.values()]),
                    "n_stocks": n, "n_windows": sum(v["n_windows"] for v in per.values()), "missing_stocks": missing,
                    "starts_without_a_block": sum(v["starts_without_a_block"] for v in per.values()),
                    "blocks_with_clock_past_16h": sum(v["blocks_with_clock_past_16h"] or 0 for v in per.values()),
                    "one_sided_book_rows": sum(v["one_sided_book_rows"] or 0 for v in per.values()),
                    "floors_without_clock_statistics": sum(rest) / len(rest) if len(rest) == n else None,
                    "l1_by_statistic": {k: sum(v) / len(v) for k, v in by_stat.items()},
                    "floor_l1_by_statistic": {k: sum(v) / len(v) for k, v in by_stat_floor.items()}, "per_stock": per}
        res["labels"][label] = entry
    # checks
    a = anchor_check("ladder_M_5d_2p_seed0", "ladder_M_5d_2p_seed0")
    if a:
        res["checks"]["anchor_ladder_M_5d_2p_seed0"] = a
    a = anchor_check("real_floor", "real_next400")
    if a:
        res["checks"]["anchor_floor_against_real_next400"] = a
    for l in ("real_as_generated", "real_shift400"):
        if l in res["labels"]:
            e = res["labels"][l]
            res["checks"][l] = {set_name: {d: {"floors": round(c["floors"], 4), "largest_l1_of_a_stock": max(v["l1_mean"] for v in c["per_stock"].values()),
                                               "floors_smallest_and_largest_stock": [round(min(v["floors"] for v in c["per_stock"].values()), 4),
                                                                                    round(max(v["floors"] for v in c["per_stock"].values()), 4)],
                                               "time_ratio": c["time_ratio"]} for d, c in e[set_name].items()}
                                    for set_name in starts["sets"] if set_name in e}
    f = OUT / "checks" / "sampler_long.json"
    if f.exists():
        res["checks"]["sampler_batch_of_several_stocks_equals_generate2"] = json.loads(f.read_text())
    f = OUT / "checks" / "smoke.json"
    if f.exists():
        res["checks"]["smoke"] = json.loads(f.read_text())
    f = OUT / "checks" / "final_script.json"
    if f.exists():
        res["checks"]["final_scoring_script_in_the_bucket"] = json.loads(f.read_text())
    f = OUT / "checks" / "blocks.json"
    if f.exists():
        res["checks"]["block_files_on_the_laptop"] = json.loads(f.read_text())
    f = OUT / "checks" / "scorecard400_same_stocks.json"
    if f.exists():
        res["checks"]["the_400_message_scorecard_on_the_same_stocks"] = json.loads(f.read_text())
    with open(HERE / ".results.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_json(HERE / "results.json", res)
    for label, e in res["labels"].items():
        for set_name in starts["sets"]:
            if set_name in e:
                print(f"{label:40s} {set_name:5s} floors " + "  ".join(f"{d}: {c['floors']:.2f}" for d, c in e[set_name].items())
                      + "   time " + "  ".join(f"{c['time_ratio']:.2f}" if c["time_ratio"] else "-" for c in e[set_name].values()))
    return res


if __name__ == "__main__":
    main()
