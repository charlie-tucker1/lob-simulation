# Author: Claude Code, 2026-12-01
"""The scorecard as tables, from results.json only: tables.md.

    ../../.venv/bin/python make_table.py

One row per scored label; labels that differ only in `_seed<k>` are also put side by side with
their gap (the noise bar). Smoke runs (fewer than 200 windows) are left out.
"""
from __future__ import annotations

import json
import re

from common import HERE, OUT, update_results

FLOOR = "real_next400"          # the second real sample: what a perfect simulator would score, up to sampling noise


def main():
    res = json.loads((HERE / "results.json").read_text())
    scores = {k: v for k, v in res.get("scores", {}).items() if not v.get("smoke")}
    samples = res.get("samples", {})
    order = sorted(scores, key=lambda k: (not k.startswith("real"), k))
    out = ["# Scorecard tables (built by make_table.py from results.json)", "",
           "INTC 2019-12-30, 200 windows x 400 rows, 23 statistics. L1 and W1 as the benchmark reports them; lower is better.", "",
           "| label | mean L1 | mean W1 | median L1 | worst three statistics by L1 | worst three by L1 above the second real sample |",
           "|---|---:|---:|---:|---|---|"]
    floor = scores.get(FLOOR, {}).get("l1")
    for k in order:
        v = scores[k]
        worst = ", ".join(f"{w['statistic']} {w['l1']:.3f}" for w in v["worst3_l1"])
        over = ""
        if floor and k not in (FLOOR, "real_as_generated"):
            ex = sorted(((v["l1"][n] - floor[n], n) for n in floor), reverse=True)[:3]
            over = ", ".join(f"{n} +{x:.3f}" for x, n in ex)
        out.append(f"| `{k}` | {v['l1_mean']:.4f} | {v['w1_mean']:.4f} | {v['l1_median']:.4f} | {worst} | {over} |")
    groups = {}
    for k in order:
        m = re.match(r"(.*)_seed(\d+)$", k)
        if m:
            groups.setdefault(m.group(1), []).append(k)
    out += ["", "## Seed pairs: the noise bar", "",
            "| model | seeds | mean L1 per seed | gap | mean W1 per seed | gap | largest per-statistic L1 gap |", "|---|---|---|---:|---|---:|---|"]
    spread = {}
    mean = lambda x: sum(x) / len(x)
    sd = lambda x: (sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) ** 0.5
    for g, ks in groups.items():
        if len(ks) < 2:
            continue
        l1 = [scores[k]["l1_mean"] for k in ks]
        w1 = [scores[k]["w1_mean"] for k in ks]
        stat = max(scores[ks[0]]["l1"], key=lambda n: max(scores[k]["l1"][n] for k in ks) - min(scores[k]["l1"][n] for k in ks))
        gap = max(scores[k]["l1"][stat] for k in ks) - min(scores[k]["l1"][stat] for k in ks)
        out.append(f"| `{g}` | {len(ks)} | {', '.join(f'{x:.4f}' for x in l1)} | {max(l1) - min(l1):.4f} | "
                   f"{', '.join(f'{x:.4f}' for x in w1)} | {max(w1) - min(w1):.4f} | {stat} {gap:.3f} |")
        if len(ks) >= 3:                                  # enough seeds for a standard deviation
            spread[g] = {"seeds": len(ks), "l1_mean": mean(l1), "l1_sd": sd(l1), "w1_mean": mean(w1), "w1_sd": sd(w1),
                         "l1_min": min(l1), "l1_max": max(l1), "w1_min": min(w1), "w1_max": max(w1), "script": "make_table.py"}
    for g, v in spread.items():
        out += ["", f"`{g}`, {v['seeds']} seeds: mean L1 {v['l1_mean']:.4f} with standard deviation {v['l1_sd']:.4f} "
                    f"(range {v['l1_min']:.4f} to {v['l1_max']:.4f}); mean W1 {v['w1_mean']:.4f} with standard deviation "
                    f"{v['w1_sd']:.4f} (range {v['w1_min']:.4f} to {v['w1_max']:.4f})."]
    if spread:
        update_results("seed_spread", spread)
    # differences between models that have at least three seeds each, with the standard error of the
    # difference of two means (independent seeds): sqrt(sd_a^2 / n_a + sd_b^2 / n_b)
    comp = {}
    names = sorted(spread)
    for i, ga in enumerate(names):
        for gb in names[i + 1:]:
            a_, b_ = spread[ga], spread[gb]
            row = {"script": "make_table.py"}
            for m in ("l1", "w1"):
                diff = b_[f"{m}_mean"] - a_[f"{m}_mean"]
                se = (a_[f"{m}_sd"] ** 2 / a_["seeds"] + b_[f"{m}_sd"] ** 2 / b_["seeds"]) ** 0.5
                row[m] = {"difference_b_minus_a": diff, "standard_error": se, "in_standard_errors": diff / se if se else None}
            comp[f"{gb} minus {ga}"] = row
    if comp:
        update_results("seed_comparisons", comp)
        out += ["", "Differences of the seed means (second minus first), with the standard error of the difference:", "",
                "| comparison | mean L1 | standard error | in standard errors | mean W1 | standard error | in standard errors |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for k, v in comp.items():
            out.append(f"| {k} | {v['l1']['difference_b_minus_a']:+.4f} | {v['l1']['standard_error']:.4f} | {v['l1']['in_standard_errors']:+.1f} | "
                       f"{v['w1']['difference_b_minus_a']:+.4f} | {v['w1']['standard_error']:.4f} | {v['w1']['in_standard_errors']:+.1f} |")
    out += ["", "## Sampling: speed, rejections, repairs", "",
            "| label | parameters | device | messages per second | passes per message step | rejected draws | messages with a rejection | forced adds | most tries | rollouts past 16:00 |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in sorted(samples):
        s = samples[k]
        pas = f"{s['passes_per_message_step']:.2f}" if "passes_per_message_step" in s else "not recorded"
        out.append(f"| `{k}` | {s['parameters']:,} | {s['device']} | {s['messages_per_second']:,.0f} | {pas} | "
                   f"{s['rejected_draws']:,} of {s['draws']:,} ({100 * s['rejected_draws'] / s['draws']:.2f} %) | "
                   f"{s['messages_with_a_rejection']:,} ({100 * s['fraction_of_messages_with_a_rejection']:.2f} %) | "
                   f"{s['repaired_messages_forced_add']} | {s['most_tries_for_one_message']} | {s.get('rollouts_whose_clock_passed_16h', 'not recorded')} |")
    stats = sorted(next(iter(scores.values()))["l1"]) if scores else []
    out += ["", "## Every statistic, L1", "", "| statistic | " + " | ".join(f"`{k}`" for k in order) + " |", "|---|" + "---:|" * len(order)]
    for n in stats:
        out.append(f"| {n} | " + " | ".join(f"{scores[k]['l1'][n]:.3f}" for k in order) + " |")
    out += ["", "## Every statistic, W1", "", "| statistic | " + " | ".join(f"`{k}`" for k in order) + " |", "|---|" + "---:|" * len(order)]
    for n in stats:
        out.append(f"| {n} | " + " | ".join("n/a" if scores[k]["w1"][n] is None else f"{scores[k]['w1'][n]:.3f}" for k in order) + " |")
    # how long scoring took, per label of this experiment (from the score files; older entries of
    # results.json do not carry it)
    walls = {}
    for k in order:
        f = OUT / "scores" / k / "scores.json"
        if f.exists() and not k.startswith("fsq11"):
            walls[k] = json.loads(f.read_text()).get("total_wall_s")
    if walls:
        vals = [v for v in walls.values() if v]
        update_results("scoring_wall_seconds", {"per_label": walls, "min": min(vals), "max": max(vals),
                                                "median": sorted(vals)[len(vals) // 2], "script": "make_table.py"})
        out += ["", f"Scoring took {min(vals):.0f} to {max(vals):.0f} s per label (median {sorted(vals)[len(vals) // 2]:.0f} s) on the CPU."]
    (HERE / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:12 + len(order) + 3 * len(groups)]))


if __name__ == "__main__":
    main()
