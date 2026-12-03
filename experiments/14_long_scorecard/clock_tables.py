# Author: Claude Code, 2026-12-01
"""The clock-controller comparison as tables: tables_clock.md and results_clock.json.

    ./.venv/bin/python experiments/14_long_scorecard/clock_tables.py

Reads   results.json (the long scorecard, rebuilt by pull_long.py), data/sim14/tune_clock/*.json (train-day
        tuning, synced from the bucket's sim/tune_clock/), data/sim14/gov400/floors.json (pull_gov400.py, if the
        400-message scorecard was sampled with a controller), data/sim14/logs/jobs_clock.log (this task's jobs)
Writes  tables_clock.md and results_clock.json (the numbers of the tables)

Per model four clock settings on the SAME long-scorecard starts, sampler seed 0:
    as trained          <run>_seed0
    constant tilt       <run>_tiltfit_seed0    one number for the whole rollout, fitted on the train day (experiment 12)
    governor            <run>_gov_seed0        the existing controller of api2.sample on the mean time octave (horizon 64)
    governor 128        <run>_gov128_seed0     the same with horizon 128, the better horizon on the train day
    pace controller     <run>_pace_seed0       the new controller on elapsed time (cloud_sample_clock.py)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data" / "sim14"
ORDER = ["ladder_M_5d_2p", "ctx512_M_5d_2p", "ctx2048_M_5d_2p", "ladder_L_5d_2p", "ctx2048_L_5d_2p", "std_L_c2048_dec8", "ladder_XXL_5d_2p", "std_XXL_c2048_13d",
         "std_XXL_c8192_13d", "ladder_H_5d_2p"]                     # the order of the tables; other runs follow by name


def runs_of(L):
    """[(run, name)] of every run that has a pace-controller label or a chosen start value (data/sim14/pace)."""
    found = {l[: -len("_pace_seed0")] for l in L if l.endswith("_pace_seed0")} | {f.stem for f in (OUT / "pace").glob("*.json")}
    out = []
    for run in [r for r in ORDER if r in found] + sorted(found - set(ORDER)):
        info = next((L[x] for x in (f"{run}_pace_seed0", f"{run}_seed0") if x in L and L[x].get("parameters")), None)
        if info is None and (OUT / "pace" / f"{run}.json").exists():
            pj = json.loads((OUT / "pace" / f"{run}.json").read_text())
            info = {"parameters": pj.get("parameters"), "n_ctx": pj.get("n_ctx"), "context_messages": pj.get("context_messages")}
        if info and info.get("parameters"):
            m = info["parameters"] / 1e6
            name = (f"{m:.1f}M" if m < 10 else f"{m:.0f}M") + (f", window {info['n_ctx']:,}" if info.get("n_ctx") else "")
            if info.get("n_ctx") and info.get("context_messages") and info["context_messages"] != info["n_ctx"] // 2:
                name += f" (starts from {info['context_messages']:,} real messages)"
        else:
            name = run
        out.append((run, name))
    return out
METHODS = [("", "as trained"), ("_tiltfit", "constant tilt"), ("_gov", "governor (mean octave), as it was"),
           ("_gov128", "governor, horizon 128 (train-day choice)"), ("_pace", "pace controller (elapsed time)")]
def f2(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    res = json.loads((HERE / "results.json").read_text())
    L = res["labels"]
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "from": "experiments/14_long_scorecard/results.json of " + res["made"], "models": {}}
    md = [f"# Clock controllers on the long scorecard (tables of {out['made']})", "",
          "Four clock settings per model on the same starts, sampler seed 0. Floors: 1.0 = a second real sample. Clock: simulated / real",
          "market time of the block's 400 messages (1 = real; below 1 = too fast). Everything is read from `results.json`.", ""]
    RUNS = runs_of(L)
    g400 = json.loads((OUT / "gov400" / "floors.json").read_text()).get("by_run", {}) if (OUT / "gov400" / "floors.json").exists() else {}
    # ---- the table for a slide: every model, as trained / constant tilt / pace controller
    slide, depths4 = [], ["0", "2000", "4000", "8000"]
    md += ["## The table for a slide", "",
           "Long-rollout scorecard, main set (14 stocks, 859 starts, sampler seed 0): distance from real in floors and the clock (simulated / real time of the",
           "block) after 0 / 2,000 / 4,000 / 8,000 generated messages. Last column: the 400-message scorecard (17 stocks, its own windows, floor `real_next400`),",
           "mean of sampler seeds 0 and 1. `-` = that label does not exist. Pace controller: K = 250, gain 0.05, bound 0.1, start value per model (next table).", "",
           "| model | setting | floors 0 | 2,000 | 4,000 | 8,000 | clock 0 | 2,000 | 4,000 | 8,000 | 400-message floors |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run, name in RUNS:
        for suf, kind in (("", "as trained"), ("_tiltfit", "constant tilt"), ("_pace", "pace controller")):
            e = L.get(f"{run}{suf}_seed0", {}).get("main", {})
            v400 = g400.get(run, {}).get(kind)
            if not e and not v400:
                continue
            row = {"run": run, "model": name, "setting": kind, "label_long": f"{run}{suf}_seed0" if e else None,
                   "floors": {d: e[d]["floors"] for d in depths4 if d in e}, "clock": {d: e[d]["time_ratio"] for d in depths4 if d in e},
                   "floors_400_mean_of_seeds": v400["mean"] if v400 else None, "floors_400_seeds": v400["seeds"] if v400 else None,
                   "floors_400_source": v400["source"] if v400 else None}
            slide.append(row)
            md.append(f"| {name} (`{run}`) | {kind} | " + " | ".join(f2(row["floors"].get(d)) for d in depths4) + " | " + " | ".join(f2(row["clock"].get(d)) for d in depths4)
                      + f" | {f2(row['floors_400_mean_of_seeds'], 3)}" + ("" if not v400 or v400["n_seeds"] == 2 else f" ({v400['n_seeds']} seed)") + " |")
    out["slide_table"] = slide
    md.append("")
    pace = {f.stem: json.loads(f.read_text()) for f in sorted((OUT / "pace").glob("*.json"))}
    if pace:
        out["pace_start_values"] = pace
        md += ["Start value of the pace controller per model, chosen on train-day rollouts (2019-10-30; `data/sim14/pace/<run>.json`): the candidate whose first block of",
               "400 messages is closest to the real clock.", "",
               "| model | run | start value | candidates tried | their first-block clock | train-day starts | start context |", "|---|---|---:|---:|---|---:|---:|"]
        names = dict(RUNS)
        for run, _ in RUNS:
            if run in pace:
                pj = pace[run]
                md.append(f"| {names[run]} | `{run}` | {pj['b0']} | {pj['candidates_tried']} | " + ", ".join(f"{c['b0']}: {c['first_block_ratio']:.2f}" for c in pj["candidates"])
                          + f" | {pj['train_day_starts']} | {pj.get('context_messages') or '-'} |" + (" (choice at the edge of the grid)" if pj.get("choice_at_the_edge_of_the_grid") and pj["candidates_tried"] >= 8 else ""))
        md.append("")
    for run, name in RUNS:
        entry = {}
        md += [f"## {name} (`{run}`)", ""]
        for set_name in ("main", "deep"):
            depths = [str(d) for d in res["sets"][set_name]["depths"]]
            head = ["| setting | " + " | ".join(f"{int(d):,}" for d in depths) + " |", "|---|" + "---:|" * len(depths)]
            rows = {k: [] for k in ("floors", "time_ratio", "floors_without_clock_statistics", "counts", "stocks")}
            for suf, mname in METHODS:
                e = L.get(f"{run}{suf}_seed0", {}).get(set_name)
                if not e:
                    continue
                entry.setdefault(mname, {})[set_name] = {d: {k: e[d].get(k) for k in ("floors", "time_ratio", "time_ratio_cumulative", "floors_without_clock_statistics",
                                                                                         "one_sided_book_rows", "blocks_with_clock_past_16h", "starts_without_a_block", "n_windows")}
                                                         for d in depths if d in e}
                for d in depths:                             # the clock of the fastest and the slowest stock at this depth
                    if d in e:
                        tr = [v["time_ratio"] for v in e[d]["per_stock"].values() if v.get("time_ratio")]
                        entry[mname][set_name][d]["time_ratio_fastest_stock"], entry[mname][set_name][d]["time_ratio_slowest_stock"] = min(tr), max(tr)
                rows["stocks"].append(f"| {mname} | " + " | ".join(f"{entry[mname][set_name][d]['time_ratio_fastest_stock']:.2f} to {entry[mname][set_name][d]['time_ratio_slowest_stock']:.2f}" if d in e else "-" for d in depths) + " |")
                for k in ("floors", "time_ratio", "floors_without_clock_statistics"):
                    rows[k].append(f"| {mname} | " + " | ".join(f2(e[d].get(k)) if d in e else "-" for d in depths) + " |")
                rows["counts"].append(f"| {mname} | " + " | ".join(f"{e[d]['one_sided_book_rows']:,} / {e[d]['blocks_with_clock_past_16h']} / {e[d]['starts_without_a_block']}" if d in e else "-" for d in depths) + " |")
            n = res["sets"][set_name]["n_starts"]
            md += [f"### {set_name} set ({res['sets'][set_name]['n_stocks']} stocks, {n} starts)", "", "Distance from real, in floors:", ""] + head + rows["floors"]
            md += ["", "Simulated / real market time of the block:", ""] + head + rows["time_ratio"]
            md += ["", "The same clock ratio of single stocks: the fastest to the slowest stock of the set:", ""] + head + rows["stocks"]
            md += ["", "Floors from the 20 statistics that do not read the clock:", ""] + head + rows["floors_without_clock_statistics"]
            md += ["", f"Book rows with an empty side (of {n * 400:,}) / blocks with the simulated clock past 16:00 (of {n}) / starts without a block (rollout stopped):", ""] + head + rows["counts"] + [""]
        # depth 0: the inter-arrival statistic by itself, and the stopped rollouts
        md += ["Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:", "",
               "| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |", "|---|---:|---:|---:|---:|"]
        for suf, mname in METHODS:
            lab = f"{run}{suf}_seed0"
            if lab not in L or "main" not in L[lab] or mname not in entry or "0" not in L[lab]["main"] or "8000" not in L[lab]["main"]:
                continue
            e = L[lab]["main"]
            a, b = e["0"]["l1_by_statistic"].get("log_inter_arrival_time"), e["0"]["floor_l1_by_statistic"].get("log_inter_arrival_time")
            a8 = e["8000"]["l1_by_statistic"].get("log_inter_arrival_time")
            st = L[lab].get("stopped_rollouts") or []
            entry[mname]["log_inter_arrival_time_l1_depth0"] = a
            entry[mname]["log_inter_arrival_time_floor_l1_depth0"] = b
            entry[mname]["log_inter_arrival_time_l1_depth8000"] = a8
            entry[mname]["stopped_rollouts"] = st
            entry[mname]["label"] = lab
            sf = OUT / "cloud_scores" / f"{lab}.json"            # the sampler's own record of the setting
            entry[mname]["clock_setting"] = (json.loads(sf.read_text()).get("sample") or {}).get("clock_control") if sf.exists() else None
            entry[mname]["time_tilt"] = L[lab].get("time_tilt")
            md.append(f"| {mname} | {f2(a, 3)} | {f2(a / b if a is not None and b else None)} | {f2(a8, 3)} | {len(st)} |")
        md.append("")
        out["models"][run] = entry
    # the train-day tuning
    tune_dir = OUT / "tune_clock"
    tunes = {}
    for f in sorted(tune_dir.glob("*.json")) if tune_dir.exists() else []:
        t = json.loads(f.read_text())
        for sname, row in t["tune"].items():
            br = row["block_ratio_of_medians_over_stocks"]
            tunes[f"{f.stem} {sname}"] = {"file": f"data/sim14/tune_clock/{f.name}", "setting": row["setting"], "starts": sum(t["starts_per_stock"].values()),
                                          "messages": t["tune_messages"], "block_ratio": {str(i * 400): br[i] for i in range(len(br))},
                                          "worst_log_block_ratio": row["worst_log_block_ratio"], "worst_log_block_ratio_of_a_stock": row["worst_log_block_ratio_of_a_stock"],
                                          "gap_octave_l1_first_block": row["gap_octave_l1_over_stocks"][0], "gap_octave_l1_last_block": row["gap_octave_l1_over_stocks"][-1],
                                          "stopped": row["stopped"], "clock_past_16h_at_end": row["clock_past_16h_at_end"],
                                          "one_sided_books_at_end": row["one_sided_books_at_end"], "tilt_at_bound_at_end": row["tilt_at_bound_at_end"],
                                          "tilt_mean_first_and_last_block": [float(sum(y["tilt_mean_by_block"][i] for y in row["symbols"].values()) / len(row["symbols"])) for i in (0, -1)]}
    if tunes:
        out["train_day_tuning"] = tunes
        md += ["## Train day 2019-10-30: the settings tried (INTC, AAPL, AMZN, SPY; no validation-day number was used to choose)", "",
               "Block ratio = simulated / real time of blocks of 400 messages, geometric mean over the four stocks of the ratio of medians over starts.",
               "`worst` = the largest |log ratio| over all blocks to 8,400 (0 = the real clock everywhere; 0.69 = a factor 2). Gap L1 = half the L1 between the",
               "simulated and real histograms of the gaps by octave, first block. Sorted by `worst`.", "",
               "| run and name | setting | 0 | 2,000 | 4,000 | 8,000 | worst | worst of one stock | gap L1 first block | stopped / past 16h / one-sided / at bound |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for key, t in sorted(tunes.items(), key=lambda kv: kv[1]["worst_log_block_ratio"]):
            s = ",".join(f"{k}={v:g}" for k, v in t["setting"].items()) or "none"
            b = t["block_ratio"]
            md.append(f"| {key} | `{s}` | {f2(b.get('0'))} | {f2(b.get('2000'))} | {f2(b.get('4000'))} | {f2(b.get('8000'))} | {t['worst_log_block_ratio']:.2f} | "
                      f"{t['worst_log_block_ratio_of_a_stock']:.2f} | {t['gap_octave_l1_first_block']:.3f} | {t['stopped']} / {t['clock_past_16h_at_end']} / {t['one_sided_books_at_end']} / {t['tilt_at_bound_at_end']} |")
        md.append("")
    g = OUT / "gov400" / "floors.json"
    if g.exists():
        gv = json.loads(g.read_text())
        out["scorecard_400"] = gv
        md += ["## The 400-message scorecard (17 stocks, its own windows and floor `real_next400`) with a controller", "",
               "| label | scored by | stocks | floors | simulated / real time of the 400 rows |", "|---|---|---:|---:|---:|"]
        for row in gv["rows"]:
            md.append(f"| `{row['label']}` | {row['source']} | {row['n_stocks']} | {f2(row['floors'], 3)} | {f2(row.get('span_ratio'))} |")
        md.append("")
    (HERE / "tables_clock.md").write_text("\n".join(md) + "\n")
    (HERE / "results_clock.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md[:8]))
    print(f"... {len(md)} lines")


if __name__ == "__main__":
    main()
