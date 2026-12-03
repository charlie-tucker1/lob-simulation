# Author: Claude Code, 2026-12-01
"""The simulation table of the README: this experiment's rollouts next to the scorecard's references.

    ./.venv/bin/python experiments/11_fsq_tokenizer/gen_table.py          (CPU, reads only)

One row per model: the two sampler seeds' mean L1 and mean W1 over the scorecard's 23 statistics
(lower is better; real rows against themselves give 0), their average, and the gap between the
seeds, which is the noise bar. Rows of this experiment come from extra_gen_<label>.json (written
by gen.py --score); reference rows are read from experiments/12_sim_scorecard/results.json, which
belongs to the scorecard and is not written here. Also writes extra_gen_summary.json.

    gen_table.py --detail MODEL_A MODEL_B ...     adds the L1 of each statistic (mean of the seeds),
                                                  models named as in the first column of the table
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARD = HERE.parent / "12_sim_scorecard" / "results.json"


def seeds_of(scores, stem):
    """{seed: (l1_mean, w1_mean, entry)} for the labels <stem>_seed<k> that are real scores."""
    out = {}
    for label, v in scores.items():
        if label.startswith(stem + "_seed") and label[len(stem) + 5:].isdigit() and not v.get("smoke"):
            out[int(label[len(stem) + 5:])] = v
    return out


def main():
    card = json.loads(CARD.read_text()).get("scores", {}) if CARD.exists() else {}
    mine = {}
    for f in sorted(HERE.glob("extra_gen_fsq11_*.json")):
        e = json.loads(f.read_text())
        if not e.get("smoke"):
            mine[e["label"]] = {"l1_mean": e["aggregate"]["l1_mean"], "w1_mean": e["aggregate"]["w1_mean"],
                                "l1": e.get("l1", {}), "generation": e.get("generation", {})}
    stems = sorted({k.rsplit("_seed", 1)[0] for k in mine})
    refs = sorted({k.rsplit("_seed", 1)[0] for k in card if "_seed" in k and not k.startswith("fsq11_")})
    rows = []
    for source, table, names in (("scorecard", card, refs), ("this experiment", mine, stems)):
        for stem in names:
            s = seeds_of(table, stem)
            if not s:
                continue
            l1 = [s[k]["l1_mean"] for k in sorted(s)]
            w1 = [s[k]["w1_mean"] for k in sorted(s)]
            rej = [s[k].get("generation", {}).get("fraction_of_messages_with_a_rejection") for k in sorted(s)]
            rows.append({"model": stem, "source": source, "seeds": sorted(s), "l1_mean_by_seed": [round(v, 4) for v in l1],
                         "w1_mean_by_seed": [round(v, 4) for v in w1], "l1_mean": round(sum(l1) / len(l1), 4),
                         "w1_mean": round(sum(w1) / len(w1), 4),
                         "l1_seed_gap": round(max(l1) - min(l1), 4) if len(l1) > 1 else None,
                         "w1_seed_gap": round(max(w1) - min(w1), 4) if len(w1) > 1 else None,
                         "fraction_of_messages_with_a_rejection": rej})
    single = {k: {"l1_mean": round(v["l1_mean"], 4), "w1_mean": round(v["w1_mean"], 4)} for k, v in card.items()
              if "_seed" not in k and not v.get("smoke")}
    out = {"script": "experiments/11_fsq_tokenizer/gen_table.py", "rows": rows, "scorecard_single_labels": single,
           "note": "l1/w1 = mean over the scorecard's 23 statistics, 200 INTC windows of 2019-12-30 x 400 rows; lower is better"}
    (HERE / "extra_gen_summary.json").write_text(json.dumps(out, indent=1))
    for k, v in single.items():
        print(f"reference {k}: mean L1 {v['l1_mean']:.4f}, mean W1 {v['w1_mean']:.4f}")
    print("| model | from | mean L1 by sampler seed | mean W1 by sampler seed | mean L1 | L1 seed gap | mean W1 | W1 seed gap | messages redrawn |")
    print("|---|---|---|---|---:|---:|---:|---:|---|")
    detail = sys.argv[2:] if len(sys.argv) > 2 and sys.argv[1] == "--detail" else []
    if detail:
        per = {}
        for name in detail:
            s = seeds_of(card, name)              # the scorecard's results.json has the statistics of every label
            stats = sorted(set().union(*[set(v.get("l1", {})) for v in s.values()]))
            per[name] = {st: round(sum(v["l1"][st] for v in s.values()) / len(s), 4) for st in stats}
        out["l1_by_statistic"] = per
        (HERE / "extra_gen_summary.json").write_text(json.dumps(out, indent=1))
        stats = sorted(set().union(*[set(v) for v in per.values()]))
        print("| statistic | " + " | ".join(detail) + " |")
        print("|---|" + "---:|" * len(detail))
        for st in stats:
            print(f"| {st} | " + " | ".join(f"{per[n].get(st, float('nan')):.3f}" for n in detail) + " |")
        print()
    for r in rows:
        gap = lambda v: "" if v is None else f"{v:.4f}"                         # noqa: E731
        rej = " / ".join("" if v is None else f"{100 * v:.1f} %" for v in r["fraction_of_messages_with_a_rejection"])
        print(f"| {r['model']} | {r['source']} | " + " / ".join(f"{v:.4f}" for v in r["l1_mean_by_seed"]) + " | "
              + " / ".join(f"{v:.4f}" for v in r["w1_mean_by_seed"]) + f" | {r['l1_mean']:.4f} | {gap(r['l1_seed_gap'])} | "
              f"{r['w1_mean']:.4f} | {gap(r['w1_seed_gap'])} | {rej} |")


if __name__ == "__main__":
    sys.exit(main())
