# Author: Claude Code, 2026-12-01
"""The proof on the validation day, read on the laptop: does experiment 17's path reproduce what exists?

    ./.venv/bin/python experiments/17_test_day/t17_valcheck.py        -> VALCHECK.md, valcheck.json

Reads   data/test17/val/   what t17_run.sh pulled of this folder's run on 2019-12-30 (compare.json,
                           floor_hashes.json, scores/<label>.tar, rollcmp/<run>.json, bits/<run>.json)
        data/sim12/        the existing validation-day files (read only): score files per label and stock,
                           the floor sample's csv files, the rollouts' records
Checks  1. compare.json (made in the cloud by t17_compare.py): pack, vendor-view pack, starts, real rows
        2. the floor sample's csv files, by SHA-256, against the laptop's (16 stocks; INTC's existing
           files carry the exchange's order ids, this path's the renumbered ones: compared by score)
        3. every label scored by this path: per stock, the 23 L1 and 23 W1 values, their confidence
           intervals and the aggregates against the existing score file: exactly equal or not
        4. the rollouts against the existing ones, array for array (made in the cloud by t17_rollcmp.py)
        5. bits per message of INTC's validation day against the number stored in each checkpoint
"""
from __future__ import annotations

import hashlib
import json
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM12 = ROOT / "data" / "sim12"
D = ROOT / "data" / "test17" / "val"
SYMS = ["INTC", "CSCO", "MSFT", "AAPL", "AMZN", "BKNG", "SPY", "QQQ", "SIRI", "NIO", "TLT", "C", "ROKU", "ADBE", "COG", "PTON", "VIAC"]


def old_scores(sym, label):
    p = (SIM12 / "scores" / label / "scores.json") if sym == "INTC" else (SIM12 / "sym" / sym / "scores" / label / "scores.json")
    return json.loads(p.read_text()) if p.exists() else None


def floors(per):
    """mean over the 17 stocks of l1_mean / the existing floor's l1_mean."""
    v = [(per.get(s), old_scores(s, "real_next400")["aggregate"]["l1_mean"]) for s in SYMS]
    return None if any(x is None for x, _ in v) else sum(x / y for x, y in v) / len(v)


def main():
    res = {"made": time.strftime("%Y-%m-%d %H:%M:%S")}
    L = ["# Experiment 17: the proof on the validation day 2019-12-30", "",
         f"Made {res['made']} by `t17_valcheck.py`. This folder's whole path (raw file -> pack -> starts -> bundles -> sampling -> "
         "conversion -> scoring), run in the cloud on the validation day, against what the scorecard already has.", ""]
    # 1
    cmp_ = json.loads((D / "compare.json").read_text())
    res["compare"] = {"passed": cmp_["passed"], "pack_sha256_equal": cmp_["pack"]["sha256_equal"], "pack_streams_equal": cmp_["pack"]["all_streams_equal"],
                      "vendor_pack_sha256_equal": cmp_["vendor_pack"]["sha256_equal"], "vendor_pack_streams_equal": cmp_["vendor_pack"]["all_streams_equal"],
                      "starts_equal": cmp_["starts"]["all_equal"], "windows": cmp_["starts"]["windows"],
                      "score_bundle_streams_equal": cmp_["score_bundle_data"]["all_streams_equal"], "score_bundle_ref_ok": cmp_["score_bundle_data"]["ref_ok"],
                      "ref": cmp_["score_bundle_data"]["ref"]}
    ref = cmp_["score_bundle_data"]["ref"]
    n_files = sum(c["files"] for c in ref.values())
    n_same = sum(c["identical"] for c in ref.values())
    L += ["## 1. Pack, starts, real rows (compared in the cloud, `compare.json`)", "",
          f"- the pack of the 17 stocks made from the raw file: SHA-256 equal to the existing bundle's: {cmp_['pack']['sha256_equal']}; every column of every stream equal: {cmp_['pack']['all_streams_equal']}",
          f"- the vendor-view pack: SHA-256 equal: {cmp_['vendor_pack']['sha256_equal']}; every stream equal: {cmp_['vendor_pack']['all_streams_equal']}",
          f"- the starts: every field of all {cmp_['starts']['windows']} windows of the 17 stocks equal to the existing bundle's (and to the vendor bundle's): {cmp_['starts']['all_equal']}",
          f"- the score bundle's streams (17 stocks, seven columns): equal: {cmp_['score_bundle_data']['all_streams_equal']}",
          f"- the score bundle's real rows: {n_same} of {n_files} csv files byte for byte equal; "
          + "; ".join(f"{s}: {c['message_files_differing_in_ids_only_one_to_one']} message files differ in the order-id column only, ids one to one, "
                      f"{c['differing_otherwise']} differ otherwise, {c['missing']} missing" for s, c in ref.items() if c["identical"] != c["files"]),
          f"- verdict of the cloud comparison: {'PASSED' if cmp_['passed'] else 'FAILED'}", ""]
    # 2
    fh = json.loads((D / "floor_hashes.json").read_text())
    fl = {}
    for s in SYMS:
        folder = SIM12 / "gen" / "real_next400" if s == "INTC" else SIM12 / "sym" / s / "gen" / "real_next400"
        files = sorted(folder.glob("*.csv"))
        same = sum(hashlib.sha256(p.read_bytes()).hexdigest() == fh.get(s, {}).get(p.name) for p in files)
        fl[s] = {"files": len(files), "identical": same, "mine": len(fh.get(s, {}))}
    res["floor_files"] = fl
    ok16 = all(v["files"] == v["identical"] == v["mine"] for s, v in fl.items() if s != "INTC")
    L += ["## 2. The floor sample's files", "",
          f"- 16 stocks other than INTC: {sum(v['identical'] for s, v in fl.items() if s != 'INTC')} of {sum(v['files'] for s, v in fl.items() if s != 'INTC')} csv files have the SHA-256 of the laptop's files: {'all equal' if ok16 else 'NOT all equal'}",
          f"- INTC: {fl['INTC']['identical']} of {fl['INTC']['files']} equal (its existing files carry the exchange's order ids; this path renumbers them; see the score below)", ""]
    # 3
    L += ["## 3. Scores of this path against the existing score files", "",
          "| label | stocks scored | stocks with all 23 L1 and 23 W1 values exactly equal | largest absolute difference in a stock's mean L1 | floors: existing | floors: this path |",
          "|---|---:|---:|---:|---:|---:|"]
    res["labels"] = {}
    for p in sorted((D / "scores").glob("*.tar")):
        label = p.stem
        if not (D / "scores" / f"{label}.json").exists():
            continue
        per, exact, worst, n, missing_old = {}, 0, 0.0, 0, []
        with tarfile.open(p) as tf:
            for m in tf.getmembers():
                parts = m.name.split("/")
                if len(parts) == 3 and parts[2] == "scores.json":
                    new = json.loads(tf.extractfile(m).read())
                    sym = parts[1]
                    per[sym] = new["aggregate"]["l1_mean"]
                    old = old_scores(sym, label)
                    if old is None:
                        missing_old.append(sym)
                        continue
                    n += 1
                    same = (new["scores"] == old["scores"] and
                            all(new["aggregate"][k] == old["aggregate"][k] for k in ("l1_mean", "w1_mean", "l1_median", "w1_median", "l1_iqm", "w1_iqm")))
                    exact += same
                    worst = max(worst, abs(new["aggregate"]["l1_mean"] - old["aggregate"]["l1_mean"]))
        old_per = {s: (old_scores(s, label) or {}).get("aggregate", {}).get("l1_mean") for s in SYMS}
        e = {"stocks": len(per), "compared": n, "exactly_equal": exact, "largest_abs_difference_l1_mean": worst, "no_existing_score": missing_old,
             "floors_existing": floors(old_per), "floors_this_path": floors(per), "l1_mean_per_stock": per}
        res["labels"][label] = e
        f = lambda x: "none" if x is None else f"{x:.4f}"
        L.append(f"| `{label}` | {len(per)} | {exact} of {n}" + (f" ({len(missing_old)} without an existing score)" if missing_old else "")
                 + f" | {worst:.2e} | {f(e['floors_existing'])} | {f(e['floors_this_path'])} |")
    L.append("")
    # 4
    L += ["## 4. Rollouts against the existing ones, array for array (compared in the cloud)", ""]
    res["rollouts"] = {}
    for p in sorted((D / "rollcmp").glob("*.json")) if (D / "rollcmp").is_dir() else []:
        r = json.loads(p.read_text())
        for label, v in r.items():
            if not isinstance(v, dict):
                continue
            res["rollouts"][label] = v
            if v["all_identical"]:
                L.append(f"- `{label}`: identical rollouts in {v['symbols_identical']} of {v['symbols_compared']} stocks")
            else:
                d = {s: x for s, x in v["symbols"].items() if x is not True}
                L.append(f"- `{label}`: identical in {v['symbols_identical']} of {v['symbols_compared']} stocks; differing: "
                         + "; ".join(f"{s}: {x['rollouts_differing']} of {x['rollouts']} rollouts" if isinstance(x, dict) else f"{s}: {x}" for s, x in d.items()))
    L.append("")
    # 5
    L += ["## 5. Bits per message, INTC, whole validation day", ""]
    res["bits"] = {}
    for p in sorted((D / "bits").glob("*.json")) if (D / "bits").is_dir() else []:
        b = json.loads(p.read_text())
        res["bits"][p.stem] = {"this_path": b["bpm"], "stored_in_the_checkpoint": b["val_bpm_stored_in_the_checkpoint"], "n": b["n"]}
        L.append(f"- `{p.stem}`: this path {b['bpm']}, stored in the checkpoint by the training job {b['val_bpm_stored_in_the_checkpoint']} ({b['n']:,} messages)")
    L.append("")
    (HERE / "valcheck.json").write_text(json.dumps(res, indent=1))
    (HERE / "VALCHECK.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
