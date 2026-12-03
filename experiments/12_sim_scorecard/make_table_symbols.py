# Author: Claude Code, 2026-12-01
"""The scorecard over symbols, from results.json only: tables_symbols.md.

    ../../.venv/bin/python make_table_symbols.py

1. the symbols: price, spread, speed, how many windows;
2. the floor (the second real sample `real_next400`) per symbol;
3. the two small baselines per symbol, two sampler seeds each, with the gap between the seeds
   and the distance in units of that symbol's floor;
4. every label that has scores on more than one symbol: its mean L1 per symbol and over symbols.
"""
from __future__ import annotations

import json

import summarize
from common import HERE, SYMBOL, update_results

FLOOR = "real_next400"
BASE = (("S_v2", "S (2.1 M)"), ("M_v2c_4x", "M 4x, count positions (7.6 M)"))


def main():
    summary = summarize.main()
    res = json.loads((HERE / "results.json").read_text())
    lists = json.loads((HERE / "symbols.json").read_text())
    by = res.get("by_symbol", {})
    order = [s for g in ("A", "B") if g in lists for s in lists[g]["symbols"]]
    group = {s: g for g in ("A", "B") if g in lists for s in lists[g]["symbols"]}

    def sc(sym, label):
        d = res.get("scores", {}) if sym == SYMBOL else by.get(sym, {}).get("scores", {})
        return d.get(label)

    out = ["# The scorecard over symbols (built by make_table_symbols.py from results.json)", "",
           "Validation day 2019-12-30; windows of 100 real context rows and 400 scored rows between 09:45 and 15:45; "
           "23 statistics; L1 and W1 as the benchmark reports them, lower is better.", "",
           "## 1. The symbols", "",
           "| list | symbol | mid price | spread, cents | spread, basis points | rows 09:45 to 15:45 | windows | seconds per 400 rows |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in order:
        w = by.get(s, {}).get("windows")
        if w:
            out.append(f"| {group[s]} | {s} | {w['median_mid_price_dollars']:.2f} | {w['median_spread_ticks']:.0f} | "
                       f"{w['median_spread_basis_points']:.1f} | {w['day_rows_0945_1545']:,} | {w['n_windows']} | "
                       f"{w['median_seconds_spanned_by_400_rows']:.1f} |")
    out += ["", "## 2. The floor: a second real sample of the same symbol-day, scored as if generated", "",
            "| list | symbol | windows | mean L1 | mean W1 | median L1 | worst three statistics by L1 |", "|---|---|---:|---:|---:|---:|---|"]
    floors = {}
    for s in order:
        v = sc(s, FLOOR)
        if v:
            floors[s] = v
            worst = ", ".join(f"{w['statistic']} {w['l1']:.3f}" for w in v["worst3_l1"])
            out.append(f"| {group[s]} | {s} | {v['n_windows']} | {v['l1_mean']:.4f} | {v['w1_mean']:.4f} | {v['l1_median']:.4f} | {worst} |")
    if floors:
        l1 = [v["l1_mean"] for v in floors.values()]
        full = [v["l1_mean"] for v in floors.values() if v["n_windows"] == 200]
        spread = {"symbols": len(l1), "l1_mean_min": min(l1), "l1_mean_max": max(l1),
                  "symbols_with_200_windows": len(full), "l1_mean_min_200": min(full) if full else None,
                  "l1_mean_max_200": max(full) if full else None, "script": "make_table_symbols.py"}
        update_results("floor_spread_over_symbols", spread)
        out += ["", f"Floor mean L1 over {len(l1)} symbols: {min(l1):.4f} to {max(l1):.4f}"
                    + (f"; over the {len(full)} symbols with 200 windows: {min(full):.4f} to {max(full):.4f}." if full else ".")]
    out += ["", "## 3. The two small baselines, sampler seeds 0 and 1", "",
            "| list | symbol | floor L1 | " + " | ".join(f"{n}: L1 seed 0, seed 1 | gap | in floors" for _, n in BASE)
            + " | " + " | ".join(f"{n}: W1 seed 0, seed 1" for _, n in BASE) + " | worst three by L1 above the floor (S seed 0) |",
            "|---|---|---:|" + "---|---:|---:|" * len(BASE) + "---|" * len(BASE) + "---|"]
    for s in order:
        if s not in floors:
            continue
        cells, wcells = [], []
        for key, _ in BASE:
            a, b = sc(s, f"{key}_seed0"), sc(s, f"{key}_seed1")
            if a and b:
                m = (a["l1_mean"] + b["l1_mean"]) / 2
                cells.append(f"{a['l1_mean']:.4f}, {b['l1_mean']:.4f} | {abs(a['l1_mean'] - b['l1_mean']):.4f} | {m / floors[s]['l1_mean']:.2f}")
                wcells.append(f"{a['w1_mean']:.4f}, {b['w1_mean']:.4f}")
            else:
                cells.append("not scored | | ")
                wcells.append("not scored")
        a = sc(s, "S_v2_seed0")
        over = ""
        if a:
            ex = sorted(((a["l1"][n] - floors[s]["l1"][n], n) for n in a["l1"]), reverse=True)[:3]
            over = ", ".join(f"{n} +{x:.3f}" for x, n in ex)
        out.append(f"| {group[s]} | {s} | {floors[s]['l1_mean']:.4f} | " + " | ".join(cells) + " | " + " | ".join(wcells) + f" | {over} |")
    out += ["", "'In floors': the mean of the two seeds divided by the floor of the same symbol (1.00 = as close to the real "
                "windows as a second real sample is)."]
    # the same per list: how far each baseline is on the symbols it trained on (A) and on those it never saw (B)
    by_list = {}
    for g in ("A", "B"):
        for key, name in BASE:
            rows = []
            for s in order:
                a, b = sc(s, f"{key}_seed0"), sc(s, f"{key}_seed1")
                if group[s] == g and s in floors and a and b:
                    rows.append((s, (a["l1_mean"] + b["l1_mean"]) / 2, floors[s]["l1_mean"], abs(a["l1_mean"] - b["l1_mean"]),
                                 (a["w1_mean"] + b["w1_mean"]) / 2, floors[s]["w1_mean"]))
            if rows:
                ratio = [r[1] / r[2] for r in rows]
                by_list[f"{g} {key}"] = {
                    "symbols": [r[0] for r in rows], "l1_mean_over_symbols": sum(r[1] for r in rows) / len(rows),
                    "w1_mean_over_symbols": sum(r[4] for r in rows) / len(rows),
                    "floor_l1_mean_over_symbols": sum(r[2] for r in rows) / len(rows),
                    "floor_w1_mean_over_symbols": sum(r[5] for r in rows) / len(rows),
                    "in_floors_mean": sum(ratio) / len(ratio), "in_floors_min": min(ratio), "in_floors_max": max(ratio),
                    "seed_gap_l1_mean": sum(r[3] for r in rows) / len(rows), "seed_gap_l1_max": max(r[3] for r in rows),
                    "script": "make_table_symbols.py"}
    if by_list:
        update_results("baselines_by_list", by_list)
        out += ["", "| list | baseline | symbols | mean L1 over them | floor, mean L1 over them | in floors: mean (smallest to largest) | seed gap in mean L1: mean, largest | mean W1 over them | floor, mean W1 |",
                "|---|---|---:|---:|---:|---|---|---:|---:|"]
        names = dict(BASE)
        for k, v in by_list.items():
            g, key = k.split(" ")
            out.append(f"| {g} | {names[key]} | {len(v['symbols'])} | {v['l1_mean_over_symbols']:.4f} | {v['floor_l1_mean_over_symbols']:.4f} | "
                       f"{v['in_floors_mean']:.2f} ({v['in_floors_min']:.2f} to {v['in_floors_max']:.2f}) | "
                       f"{v['seed_gap_l1_mean']:.4f}, {v['seed_gap_l1_max']:.4f} | {v['w1_mean_over_symbols']:.4f} | {v['floor_w1_mean_over_symbols']:.4f} |")
    # the second baseline against the first, symbol by symbol (two-seed means)
    (ka, na), (kb, nb) = BASE
    lower = {"l1": [], "w1": []}
    both = []
    for s in order:
        v = [sc(s, f"{k}_seed{i}") for k in (ka, kb) for i in (0, 1)]
        if all(v):
            both.append(s)
            for m in ("l1", "w1"):
                if v[2][f"{m}_mean"] + v[3][f"{m}_mean"] < v[0][f"{m}_mean"] + v[1][f"{m}_mean"]:
                    lower[m].append(s)
    if both:
        update_results("baseline_comparison_over_symbols", {
            "question": f"on how many symbols is {kb} lower than {ka} (means of seeds 0 and 1)", "symbols": both,
            "lower_in_mean_l1": lower["l1"], "lower_in_mean_w1": lower["w1"], "script": "make_table_symbols.py"})
        out += ["", f"{nb} is lower than {na} (means of the two seeds) on {len(lower['l1'])} of {len(both)} symbols in mean L1 "
                    f"({', '.join(lower['l1'])}) and on {len(lower['w1'])} in mean W1 ({', '.join(lower['w1'])})."]
    multi = [l for l, v in summary.items() if v["n_symbols"] > 1 and l != FLOOR]
    cols = [s for s in order if any(s in summary[l]["symbols"] for l in multi)]
    out += ["", "## 4. Mean L1 per label and symbol", "", "| label | symbols | mean over them | " + " | ".join(cols) + " |",
            "|---|---:|---:|" + "---:|" * len(cols)]
    for l in [FLOOR] + sorted(multi):
        v = summary.get(l)
        if v:
            out.append(f"| `{l}` | {v['n_symbols']} | {v['l1_mean_over_symbols']:.4f} | "
                       + " | ".join(f"{v['symbols'][s]['l1_mean']:.4f}" if s in v["symbols"] else "" for s in cols) + " |")
    out += ["", "## 5. Mean W1 per label and symbol", "", "| label | symbols | mean over them | " + " | ".join(cols) + " |",
            "|---|---:|---:|" + "---:|" * len(cols)]
    for l in [FLOOR] + sorted(multi):
        v = summary.get(l)
        if v:
            out.append(f"| `{l}` | {v['n_symbols']} | {v['w1_mean_over_symbols']:.4f} | "
                       + " | ".join(f"{v['symbols'][s]['w1_mean']:.4f}" if s in v["symbols"] else "" for s in cols) + " |")
    out += ["", "A mean over symbols is comparable between two labels only when both have the same symbols."]
    out += ["", "## 6. Sampling per symbol (seed 0 of the two baselines, CPU, 4 threads)", "",
            "| symbol | rollouts | " + " | ".join(f"{n}: messages per second | rejected draws | messages redrawn | forced adds | rollouts past 16:00" for _, n in BASE) + " |",
            "|---|---:|" + "---:|---:|---:|---:|---:|" * len(BASE)]
    tot = {key: {"messages": 0, "rejected_draws": 0, "draws": 0, "forced": 0, "seconds": 0.0, "past16": 0} for key, _ in BASE}
    for s in order:
        cells, n_roll = [], ""
        for key, _ in BASE:
            d = res.get("samples", {}) if s == SYMBOL else by.get(s, {}).get("samples", {})
            v = d.get(f"{key}_seed0")
            if not v:
                cells.append(" | | | | ")
                continue
            n_roll = v["rollouts"]
            cells.append(f"{v['messages_per_second']:,.0f} | {100 * v['rejected_draws'] / v['draws']:.2f} % | "
                         f"{100 * v['fraction_of_messages_with_a_rejection']:.2f} % | {v['repaired_messages_forced_add']} | "
                         f"{v['rollouts_whose_clock_passed_16h']}")
            t = tot[key]
            t["messages"] += v["messages"]; t["rejected_draws"] += v["rejected_draws"]; t["draws"] += v["draws"]
            t["forced"] += v["repaired_messages_forced_add"]; t["seconds"] += v["sample_seconds"]; t["past16"] += v["rollouts_whose_clock_passed_16h"]
        out.append(f"| {s} | {n_roll} | " + " | ".join(cells) + " |")
    update_results("sampling_over_symbols_seed0", {**tot, "script": "make_table_symbols.py"})
    for key, n in BASE:
        t = tot[key]
        if t["draws"]:
            out += ["", f"{n}, all symbols: {t['messages']:,} messages in {t['seconds']:.0f} s of sampling; {100 * t['rejected_draws'] / t['draws']:.2f} % "
                        f"of draws rejected; {t['forced']} forced adds; {t['past16']} rollouts whose clock passed 16:00."]
    # every sample and every score of the symbols other than INTC, all labels of this experiment's baselines
    mine = lambda label: label.split("_seed")[0] in ("S_v2", "M_v2c_4x", "S_v2_gpu")
    sam = [(s, l, v) for s in by for l, v in by[s].get("samples", {}).items() if mine(l)]
    scs = [(s, l, v) for s in by for l, v in by[s].get("scores", {}).items() if mine(l) and not v.get("smoke")]
    if sam:
        rej = [100 * v["rejected_draws"] / v["draws"] for _, _, v in sam]
        allsam = {"runs": len(sam), "runs_on_cpu": sum(1 for _, _, v in sam if v["device"] == "cpu"),
                  "messages": sum(v["messages"] for _, _, v in sam),
                  "forced_adds": sum(v["repaired_messages_forced_add"] for _, _, v in sam),
                  "rollouts_past_16h": sum(v["rollouts_whose_clock_passed_16h"] for _, _, v in sam),
                  "rejected_draws_percent_min": min(rej), "rejected_draws_percent_max": max(rej),
                  "symbol_with_min": sam[rej.index(min(rej))][0], "symbol_with_max": sam[rej.index(max(rej))][0],
                  "scored_labels": len(scs),
                  "crossed_or_locked_book_rows": sum(v["checks"]["crossed_or_locked_book_rows"] for _, _, v in scs),
                  "one_sided_book_rows": sum(v["checks"]["one_sided_book_rows"] for _, _, v in scs),
                  "clock_goes_back": sum(v["checks"]["time_goes_back"] for _, _, v in scs),
                  "script": "make_table_symbols.py"}
        update_results("sampling_over_symbols_all", allsam)
        out += ["", f"All baseline runs on the symbols other than INTC: {allsam['runs']} runs ({allsam['runs_on_cpu']} on the CPU), "
                    f"{allsam['messages']:,} messages, {allsam['forced_adds']} forced adds, {allsam['rollouts_past_16h']} rollouts whose clock "
                    f"passed 16:00, {allsam['rejected_draws_percent_min']:.2f} % ({allsam['symbol_with_min']}) to "
                    f"{allsam['rejected_draws_percent_max']:.2f} % ({allsam['symbol_with_max']}) of draws rejected per run; in the "
                    f"{allsam['scored_labels']} scored folders {allsam['crossed_or_locked_book_rows']} crossed or locked book rows, "
                    f"{allsam['one_sided_book_rows']} one-sided book rows, {allsam['clock_goes_back']} clocks going back."]
    (HERE / "tables_symbols.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
