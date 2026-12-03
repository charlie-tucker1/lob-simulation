"""Every model of the scorecard in floors, from results.json only: tables_floors.md.

    python floors_table.py                   (from this folder; reads results.json and symbols.json, writes tables_floors.md)
    python floors_table.py --stocks INTC     (the same table for the named stocks only; printed, not written)

For a label (a model, without its _seed<k>) and a stock: the mean L1 over the 23 statistics, averaged over the
sampler seeds 0 and 1, divided by the mean L1 of the stock's second real sample (`real_next400`, the floor).
The score of a model is the plain mean of that ratio over the stocks: all 17, the 9 of list A (in the 24-stock
panel) and the 8 of list B (outside it). The per-seed columns are the same mean with one seed alone; their
difference is the sampler-seed gap. Only labels with both seeds scored on all 17 stocks are listed.
With --stocks the first score column is the mean over the named stocks, with their mean L1 beside it.
results.json is not written.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLOOR = "real_next400"
SEEDS = (0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks", nargs="+", default=None, help="only these stocks of the 17 (printed, tables_floors.md is not written)")
    args = ap.parse_args()
    res = json.loads((HERE / "results.json").read_text())
    lists = json.loads((HERE / "symbols.json").read_text())
    a, b = lists["A"]["symbols"], lists["B"]["symbols"]
    syms = a + b

    def scores(sym):
        return res["scores"] if sym == "INTC" else res["by_symbol"][sym]["scores"]

    def samples(sym):
        return res["samples"] if sym == "INTC" else res["by_symbol"][sym].get("samples", {})

    def l1(sym, label):
        v = scores(sym).get(label)
        return None if v is None or v.get("smoke") else v["l1_mean"]

    def floors(name, group, seeds):
        return sum(sum(l1(s, f"{name}_seed{k}") for k in seeds) / len(seeds) / l1(s, FLOOR) for s in group) / len(group)

    names = sorted({m.group(1) for s in syms for label in scores(s) if (m := re.match(r"(.*)_seed\d+$", label))})
    rows = []
    for name in names:
        if any(l1(s, f"{name}_seed{k}") is None for s in syms for k in SEEDS):
            continue
        info = samples("INTC").get(f"{name}_seed0", {})
        per_seed = [floors(name, syms, (k,)) for k in SEEDS]
        rows.append({"name": name, "all": floors(name, syms, SEEDS), "A": floors(name, a, SEEDS), "B": floors(name, b, SEEDS),
                     "per_seed": per_seed, "gap": abs(per_seed[0] - per_seed[1]), "parameters": info.get("parameters"),
                     "context": info.get("context_messages"), "tilt": info.get("time_tilt", 0.0)})
    if args.stocks:
        pick = [s for s in args.stocks if s in syms]
        print(f"| label | floors, {' '.join(pick)} | mean L1 over them (seeds 0 and 1) | floor, mean L1 over them |\n|---|---:|---:|---:|")
        for r in rows:
            raw = sum(sum(l1(s, f"{r['name']}_seed{k}") for k in SEEDS) / len(SEEDS) for s in pick) / len(pick)
            print(f"| `{r['name']}` | {floors(r['name'], pick, SEEDS):.2f} | {raw:.4f} | {sum(l1(s, FLOOR) for s in pick) / len(pick):.6f} |")
        return
    n = sum(scores(s)[FLOOR]["n_windows"] for s in syms)
    out = ["# The scorecard in floors (built by floors_table.py from results.json)", "",
           f"Validation day 2019-12-30, {len(syms)} stocks, {n:,} starting moments, 400 generated messages, 23 statistics, "
           "sampler seeds 0 and 1 averaged. One floor is the distance of a second real sample of the same stock. Lower is better.", "",
           "| label | parameters | real messages in view at the start | tilt | floors, 17 stocks | 9 stocks in the panel | 8 stocks outside | seed 0 | seed 1 | seed gap |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        par = "" if r["parameters"] is None else f"{r['parameters']:,}"
        ctx = "" if r["context"] is None else f"{r['context']:,}"
        out.append(f"| `{r['name']}` | {par} | {ctx} | {r['tilt']:g} | {r['all']:.2f} | {r['A']:.2f} | {r['B']:.2f} | "
                   f"{r['per_seed'][0]:.3f} | {r['per_seed'][1]:.3f} | {r['gap']:.3f} |")
    out += ["", "## The floor of each stock", "", "| list | stock | starting moments | floor: mean L1 of the second real sample |", "|---|---|---:|---:|"]
    for s in syms:
        v = scores(s)[FLOOR]
        out.append(f"| {'A' if s in a else 'B'} | {s} | {v['n_windows']} | {v['l1_mean']:.4f} |")
    (HERE / "tables_floors.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
