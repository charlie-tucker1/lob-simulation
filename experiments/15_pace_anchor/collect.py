# Author: Claude Code, 2026-12-01
"""Everything measured in experiments/15_pace_anchor, from the files in results/ -> results/results.json and results/tables.md.

    ../../.venv/bin/python collect.py

Reads (all inside this folder's results/; the per-job score files are not stored in the hand-in repository):
    results/runs/<run>/result.json                 a run's result (bits per message)
    results/scores_long/<label>.json               long-rollout scores (long_score.py)
    results/scores_400/<label>.json                400-message scores (remote_score.py)
    results/samples_long/<label>/sample.json       the long sampler's record, with its clock summary
    results/ref/real_floor.json                    the long scorecard's floor (copied from the bucket's sim/scores_long/)
    results/ref/long_ctx2048_M_5d_2p_seed0.json    the reference run's existing long scores (the same)
    results/ref/s400_ctx2048_M_5d_2p_seed{0,1}.json  the reference run's existing 400-message scores (sim/scores/)
    results/ref/s400_real_next400.json             the 400-message scorecard's floor (experiments/12_sim_scorecard/results.json)
The arithmetic is that of experiments/14_long_scorecard/pull_long.py (floors: per stock L1 of the label / L1 of the floor
at the same depth, mean over the set's stocks; time ratio: geometric mean over stocks of the ratio of medians) and of
experiments/12_sim_scorecard/make_table_symbols.py (in floors: per symbol the mean L1 of the two seeds / the floor's L1,
mean over symbols). Nothing is computed that is not in those files; a missing file is a missing row.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REF = "ctx2048_M_5d_2p"
RUNS = [(REF, "reference (no anchor, no noise)"), ("pace_A", "A: anchor + pace noise (warp)"), ("pace_A2", "A2: anchor + pace noise (integer shift of every gap)"),
        ("pace_B", "B: anchor only"), ("pace_C", "C: pace noise (warp) only"),
        ("pace_H", "H (added): anchor + slow gaps censored"), ("pace_H0", "H0 (added): slow gaps censored, no anchor"),
        ("pace_H1", "H1 (added): anchor + every gap's length censored"),
        ("pace_G", "G (added): forward pace as a goal input; its bits are NOT a codelength"),
        ("pace_A_s1", "A again, training seed 1"), ("pace_H_s1", "H again, training seed 1"),
        ("pace_R_s1", "the reference's recipe again, training seed 1 (no anchor, no noise)"), ("pace_B_s1", "B again, training seed 1"),
        ("pace_H1_s1", "H1 again, training seed 1")]


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def geo(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def long_rows(scores, floor):
    """{set: {depth: {floors, l1_mean, floor, time_ratio, time_ratio_cumulative, stocks, missing}}} of one label."""
    out = {}
    for set_name, by_depth in scores["sets"].items():
        out[set_name] = {}
        for d, cells in by_depth.items():
            fl = floor["sets"][set_name][d]
            per = {s: c for s, c in cells.items() if s in fl and "l1_mean" in c}
            if not per:
                continue
            n = len(per)
            t = {s: c.get("time") or {} for s, c in per.items()}
            out[set_name][d] = {
                "floors": sum(c["l1_mean"] / fl[s]["l1_mean"] for s, c in per.items()) / n,
                "l1_mean": sum(c["l1_mean"] for c in per.values()) / n, "floor": sum(fl[s]["l1_mean"] for s in per) / n,
                "time_ratio": geo([t[s].get("block_ratio_of_medians") for s in per]),
                "time_ratio_cumulative": geo([t[s].get("cumulative_ratio_of_medians") for s in per]),
                "stocks": n, "missing_stocks": sorted(set(fl) - set(per)),
                "starts_without_a_block": int(sum(c.get("starts_without_a_block", 0) for c in per.values())),
                "blocks_with_clock_past_16h": int(sum(t[s].get("blocks_with_clock_past_16h", 0) for s in per)),
                "one_sided_book_rows": int(sum(t[s].get("one_sided_book_rows", 0) for s in per))}
    return out


def s400_row(a, b, floor):
    """The 400-message scorecard in floors, from the two seeds' summaries (either may be missing)."""
    have = [x for x in (a, b) if x]
    if not have:
        return None
    syms = sorted(set.intersection(*[set(x["symbols"]) for x in have]) & set(floor["symbols"]))
    ratios = {s: sum(x["symbols"][s]["l1_mean"] for x in have) / len(have) / floor["symbols"][s]["l1_mean"] for s in syms}
    return {"in_floors_mean": sum(ratios.values()) / len(ratios), "in_floors_min": min(ratios.values()), "in_floors_max": max(ratios.values()),
            "symbols": len(syms), "seeds": len(have), "l1_mean_over_symbols": [x["l1_mean_over_symbols"] for x in have],
            "failed": [x.get("failed") for x in have], "per_symbol": ratios}


def clock_rows(clock, keep=None, depths=("0", "2000", "4000", "8000")):
    """From a label's clock.json (per stock and depth, one entry per rollout): per depth the geometric mean over
    stocks of the per-stock median simulated rate (400 messages / block seconds), real rate, and the rate the
    held anchor names. keep: {stock: set of real_id}, to compare two labels on the same starts."""
    import statistics as st
    out = {}
    for d in depths:
        sim, real, anc, n = [], [], [], 0
        for s, by_depth in clock.items():
            e = by_depth.get(d)
            if not e:
                continue
            idx = [i for i, r in enumerate(e["real_id"]) if keep is None or r in keep.get(s, ())]
            if not idx:
                continue
            sb, rb = st.median(e["sim_block_s"][i] for i in idx), st.median(e["real_block_s"][i] for i in idx)
            if sb <= 0 or rb <= 0:
                continue
            n += len(idx)
            sim.append(400 / sb)
            real.append(400 / rb)
            if e["anchor"][0] is not None:
                anc.append(st.median(2.0 ** ((e["anchor"][i] - 96) / 8) for i in idx))
        if sim:
            out[d] = {"stocks": len(sim), "starts": n, "sim_rate": geo(sim), "real_rate": geo(real), "anchor_rate": geo(anc),
                      "time_ratio": geo([r / s_ for s_, r in zip(sim, real)])}
    return out


def starts_of(clock):
    return {s: set(by_depth["0"]["real_id"]) for s, by_depth in clock.items() if "0" in by_depth}


def bits_row(res):
    if res is None:
        return None
    v = res["val"]["all"]
    return {"intc_val_day_bpm": v["total"], "intc_time_group_bpm": v["groups"]["time"], "intc_dt_oct_bpm": res["val_slot_bpm"]["dt_oct"],
            "panel_spans_best_bpm": res["best_val_subset"], "panel_spans_final_bpm": res["final_val_subset"], "params": res["params"],
            "train_sec": res["train_sec"], "steps": res["steps_done"], "anchor": bool(res.get("anchor")), "pace_noise": res.get("pace_noise"),
            "init_sha256": res.get("init_sha256"), "code_sha256": res.get("code", {}).get("sha256")}


SETTINGS = [("", "as trained"), ("_tiltfit", "+ constant tilt fitted on a train day"),
            ("_anchorfit", "+ anchor offset fitted on a train day"), ("_anchorgov", "+ anchor governor (feedback through the anchor)")]


def fits():
    """The train-day fits brought home (results/fits/): the tilt and the anchor offset of each run."""
    out = {}
    for f in sorted((RES / "fits").glob("*.json")) if (RES / "fits").exists() else []:
        j = load(f)
        if "anchor_shift" in j:
            out[f.stem] = {"anchor_shift": j["anchor_shift"], "slope_log_ratio_per_code": j["slope"], "date": j["date"],
                           "trace": [(t["shift"], round(t["ratio"], 3)) for t in j["trace"]]}
        else:
            out[f.stem] = {"tilt": j["tilt"], "date": j["date"], "trace": [(round(t["tilt"], 4), round(t["ratio"], 3)) for t in j["trace"]]}
    return out


def main():
    floor = load(RES / "ref" / "real_floor.json")
    floor400 = load(RES / "ref" / "s400_real_next400.json")
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "collect.py", "runs": {}, "labels_long": {}, "dial": {}, "fits": fits()}
    for run, name in RUNS:
        e = {"name": name, "bits": bits_row(load(RES / "runs" / run / "result.json")), "long": {}, "long_sampler": {}, "s400": {}}
        for suffix, what in SETTINGS:
            sources = [(what, RES / "scores_long" / f"{run}{suffix}_seed0.json")]
            if run == REF and suffix in ("", "_tiltfit"):
                sources.insert(0, (what + " (existing scores of experiments/14_long_scorecard)", RES / "ref" / f"long_{run}{suffix}_seed0.json"))
                sources[1] = (what + " (as scored here)", sources[1][1])
            for w, path in sources:
                if load(path) and floor:
                    e["long"][w] = long_rows(load(path), floor)
            smp = load(RES / "samples_long" / f"{run}{suffix}_seed0" / "sample.json")
            if run == REF and suffix == "":                 # sampled once more for the how-often / how-long split (the same rollouts)
                smp = load(RES / "samples_long" / f"{run}_v2_seed0" / "sample.json") or smp
            if run == "pace_A" and suffix == "" and smp and "slow_count_ratio" in (load(RES / "samples_long" / "pace_A_v2_seed0" / "sample.json") or {}).get("clock_summary", {}).get("main", {}).get("0", {}):
                smp = load(RES / "samples_long" / "pace_A_v2_seed0" / "sample.json")
            if smp:
                e["long_sampler"][what] = {
                    "clock_summary": {s_: {d: {k: v[k] for k in v if k != "per_stock"} for d, v in bd.items()} for s_, bd in smp["clock_summary"].items()},
                    "stopped_rollouts": len(smp["stopped_rollouts"]), "messages": smp["messages"],
                    "fraction_of_messages_with_a_rejection": smp["fraction_of_messages_with_a_rejection"],
                    "forced_adds": smp["repaired_messages_forced_add"], "checkpoint_sha256": smp["checkpoint_sha256"],
                    "time_tilt": smp.get("time_tilt"), "anchor_shift": smp.get("anchor_shift"),
                    "anchor_governor": smp.get("anchor_governor") and {k: v for k, v in smp["anchor_governor"].items() if k != "mean_offset_every_100_messages"}}
            if floor400:
                if run == REF and suffix == "":
                    r = s400_row(load(RES / "ref" / f"s400_{run}_seed0.json"), load(RES / "ref" / f"s400_{run}_seed1.json"), floor400)
                    if r:
                        e["s400"][what + " (existing scores of experiments/12_sim_scorecard)"] = r
                r = s400_row(load(RES / "scores_400" / f"{run}{suffix}_seed0.json"), load(RES / "scores_400" / f"{run}{suffix}_seed1.json"), floor400)
                if r:
                    e["s400"][what + (" (as scored here)" if run == REF and suffix == "" else "")] = r
        out["runs"][run] = e
    # the dial: a label sampled with a shifted anchor (<run>_up8, <run>_dn8, ...) against the run's own label on the SAME starts
    for p in sorted((RES / "samples_long").glob("*/sample.json")) if (RES / "samples_long").exists() else []:
        smp, label = load(p), p.parent.name
        clock = load(p.parent / "clock.json")
        if not smp.get("anchor") or not smp.get("anchor_shift") or clock is None or not smp.get("smoke") or smp.get("anchor_governor"):
            continue                                      # only the dial labels (25 starts per stock, a shifted anchor, no governor)
        run = next((r for r, _ in RUNS if label.startswith(r + "_")), None)
        base = (load(RES / "samples_long" / f"{run}_seed0" / "clock.json") or load(RES / "samples_long" / f"{run}_v2_seed0" / "clock.json")) if run else None
        e = {"run": run, "anchor_shift": smp["anchor_shift"], "starts_per_stock": smp["symbols"], "shifted": clock_rows(clock)}
        if base:
            e["as_measured_same_starts"] = clock_rows(base, keep=starts_of(clock))
        out["dial"][label] = e
    (RES / "results.json").write_text(json.dumps(out, indent=1))

    # ------------------------------------------------------------------ tables
    f2 = lambda x: "-" if x is None else f"{x:.2f}"
    f3 = lambda x: "-" if x is None else f"{x:.3f}"
    L = ["# experiments/15_pace_anchor: tables", "", f"Made {out['made']} by collect.py from results/results.json. Missing cells: not measured (yet).", ""]
    # one line per (run, sampler setting): everything at a glance
    L += ["## Summary (main set of the long scorecard: 14 stocks, 859 starts; depths 0 / 2,000 / 4,000 / 8,000 messages already generated)", "",
          "Bits: INTC whole validation day. Clock: simulated / real time of the block's 400 messages (1 = real). Floors: distance from real "
          "(1 = a second real sample). 400: the 400-message scorecard in floors (17 stocks, two sampler seeds).", "",
          "| run | sampler | bits | clock | floors | 400 |", "|---|---|---:|---|---|---:|"]
    for run, name in RUNS:
        e = out["runs"][run]
        for suffix, what in SETTINGS:
            keys = [k for k in e["long"] if k == what or k.startswith(what + " (")]
            rows = e["long"][keys[-1]]["main"] if keys and "main" in e["long"][keys[-1]] else None
            smp = e["long_sampler"].get(what)
            s4 = [v for k, v in e["s400"].items() if k == what or k.startswith(what + " (")]
            if not rows and not smp and not s4:
                continue
            dd = ("0", "2000", "4000", "8000")
            clock = (" / ".join(f2(rows.get(d, {}).get("time_ratio")) for d in dd) if rows else
                     " / ".join(f2(smp["clock_summary"]["main"].get(d, {}).get("time_ratio")) for d in dd) + " (sampler's record)" if smp else "-")
            L.append(f"| {name} | {what} | {e['bits']['intc_val_day_bpm']:.3f} | {clock} | "
                     + (" / ".join(f2(rows.get(d, {}).get("floors")) for d in dd) if rows else "-") + f" | {f2(s4[-1]['in_floors_mean']) if s4 else '-'} |"
                     if e["bits"] else f"| {name} | {what} | - | {clock} | " + (" / ".join(f2(rows.get(d, {}).get('floors')) for d in dd) if rows else "-")
                     + f" | {f2(s4[-1]['in_floors_mean']) if s4 else '-'} |")
    L += ["", "## Bits per message (validation day 2019-12-30; ideal codelength, frozen weights, bf16)", "",
          "| run | INTC whole day | of which time group | time-octave slot | panel spans (kept weights) | parameters | training s |", "|---|---:|---:|---:|---:|---:|---:|"]
    for run, name in RUNS:
        b = out["runs"][run]["bits"]
        if b:
            L.append(f"| {name} `{run}` | {b['intc_val_day_bpm']:.3f} | {b['intc_time_group_bpm']:.3f} | {b['intc_dt_oct_bpm']:.3f} | "
                     f"{b['panel_spans_best_bpm']:.3f} | {b['params']:,} | {b['train_sec']:.0f} |")
    for set_name, depths in (("main", ["0", "2000", "4000", "8000"]), ("deep", ["0", "2000", "4000", "8000", "12000", "16000"])):
        for key, title in (("floors", "distance from real in floors"), ("time_ratio", "simulated / real market time of the block's 400 messages")):
            L += ["", f"## Long rollouts, {set_name} set: {title}, by messages already generated", "",
                  "| run | sampler | " + " | ".join(f"{int(d):,}" for d in depths) + " |", "|---|---|" + "---:|" * len(depths)]
            for run, name in RUNS:
                for what, rows in out["runs"][run]["long"].items():
                    if set_name in rows:
                        L.append(f"| {name} | {what} | " + " | ".join(f2(rows[set_name].get(d, {}).get(key)) for d in depths) + " |")
    L += ["", "## Long rollouts: the clock as the sampler itself recorded it (main set; no scoring job needed)", "",
          "| run | sampler | 0 | 2,000 | 4,000 | 8,000 | stopped rollouts |", "|---|---|---:|---:|---:|---:|---:|"]
    for run, name in RUNS:
        for what, sm in out["runs"][run]["long_sampler"].items():
            L.append(f"| {name} | {what} | " + " | ".join(f2(sm["clock_summary"]["main"].get(d, {}).get("time_ratio")) for d in ("0", "2000", "4000", "8000"))
                     + f" | {sm['stopped_rollouts']} |")
    L += ["", "## Long rollouts: the clock error split into HOW OFTEN and HOW LONG (main set, from the sampler's clock.json)", "",
          "A slow gap is one of 1.05 ms or more; the slow gaps hold nearly all of a block's time. Per depth: simulated / real number of slow gaps "
          "in a block, and simulated / real mean length of a slow gap (geometric means over stocks; each stock's sums over its starts). "
          "Their product is about the block time summed over starts (third number; it is a ratio of SUMS, which a few very long gaps "
          "can carry, where the scorecard's time ratio is a ratio of medians).", "",
          "| run | sampler | 0 | 2,000 | 4,000 | 8,000 |", "|---|---|---|---|---|---|"]
    for run, name in RUNS:
        for what, sm in out["runs"][run]["long_sampler"].items():
            cs = sm["clock_summary"].get("main", {})
            if cs and cs.get("0", {}).get("slow_count_ratio"):
                L.append(f"| {name} | {what} | " + " | ".join(f"often {f2(cs[d].get('slow_count_ratio'))} x long {f2(cs[d].get('slow_length_ratio'))} ~ {f2(cs[d].get('time_ratio_of_means'))}"
                                                            for d in ("0", "2000", "4000", "8000") if d in cs) + " |")
    L += ["", "## The 400-message scorecard (17 stocks, sampler seeds 0 and 1), in floors of `real_next400`", "",
          "| run | sampler | in floors: mean (smallest to largest stock) | stocks | seeds | mean L1 over stocks, per seed |", "|---|---|---:|---:|---:|---|"]
    for run, name in RUNS:
        for what, r in out["runs"][run]["s400"].items():
            L.append(f"| {name} | {what} | {r['in_floors_mean']:.2f} ({r['in_floors_min']:.2f} to {r['in_floors_max']:.2f}) | {r['symbols']} | {r['seeds']} | "
                     + ", ".join(f"{x:.4f}" for x in r["l1_mean_over_symbols"]) + " |")
    if out["fits"]:
        L += ["", "## Train-day fits (2019-10-30; 100 windows each of INTC, AAPL, AMZN, SPY; 400 messages; the trace is (setting, simulated / real span))", "",
              "| fit | value | trace |", "|---|---:|---|"]
        for k, v in out["fits"].items():
            if "tilt" in v:
                L.append(f"| `{k}` constant tilt | {v['tilt']} | {v['trace']} |")
            else:
                L.append(f"| `{k}` anchor offset (codes) | {v['anchor_shift']} (slope {v['slope_log_ratio_per_code']:.4f} log ratio per code) | {v['trace']} |")
    if out["dial"]:
        L += ["", "## The dial: the anchor set by hand (8 codes = one octave = twice the message rate), same starts with the anchor as measured", "",
              "Rates are messages per second of the 400-message block: geometric means over stocks of per-stock medians.", "",
              "| label | anchor shift | depth | simulated rate | real rate | rate the held anchor names | simulated rate with the anchor as measured (same starts) | ratio of the two simulated rates | the dial asks for |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, e in sorted(out["dial"].items()):
            for d, v in e["shifted"].items():
                b = e.get("as_measured_same_starts", {}).get(d)
                L.append(f"| `{label}` | {e['anchor_shift']} | {int(d):,} | {f3(v['sim_rate'])} | {f3(v['real_rate'])} | {f3(v['anchor_rate'])} | "
                         f"{f3(b['sim_rate']) if b else '-'} | {f2(v['sim_rate'] / b['sim_rate']) if b else '-'} | {2.0 ** (e['anchor_shift'] / 8):.2f} |")
    # the table a slide can be built from: reference, B, A, H1, each with its second training seed, as trained
    S = ["# As trained: reference, anchor only, anchor + pace noise, anchor + every gap length hidden", "",
         f"Made {out['made']} by collect.py. Validation day 2019-12-30; 7.6M parameters, window 2,048; long scorecard main set (14 stocks, 859 "
         "starts, sampler seed 0) at 0 / 2,000 / 4,000 / 8,000 generated messages; 400-message scorecard: 17 stocks, sampler seeds 0 and 1.", "",
         "| model | training seed | bits per message (INTC) | clock: simulated / real time | floors (1 = real) | 400-message floors |",
         "|---|---:|---:|---|---|---:|"]
    for label, pair in (("reference: no anchor, no noise", (REF, "pace_R_s1")), ("B: anchor only", ("pace_B", "pace_B_s1")),
                        ("A: anchor + pace noise (warp)", ("pace_A", "pace_A_s1")),
                        ("H1: anchor + every gap length hidden from the trunk", ("pace_H1", "pace_H1_s1"))):
        for seed, run in enumerate(pair):
            e = out["runs"].get(run)
            keys = [k for k in e["long"] if k.startswith("as trained")] if e else []
            if not e or not e["bits"]:
                S.append(f"| {label} | {seed} | not trained | | | |")
                continue
            if not keys:                                    # trained, never sampled
                S.append(f"| {label} | {seed} | {e['bits']['intc_val_day_bpm']:.3f} | not sampled | not sampled | not sampled |")
                continue
            rows = e["long"][keys[-1]]["main"]
            s4 = [v for k, v in e["s400"].items() if k.startswith("as trained")]
            dd = ("0", "2000", "4000", "8000")
            S.append(f"| {label} | {seed} | {e['bits']['intc_val_day_bpm']:.3f} | " + " / ".join(f2(rows[d]["time_ratio"]) for d in dd) + " | "
                     + " / ".join(f2(rows[d]["floors"]) for d in dd) + f" | {f2(s4[-1]['in_floors_mean']) if s4 else '-'} |")
    S += ["", "\"Not sampled\": the run is trained and its bits are measured, but its rollouts were not sampled before the work stopped.", "",
          "The other model trained twice (H: anchor + slow gaps' lengths hidden from the trunk), same columns:", "",
          "| model | training seed | bits per message (INTC) | clock | floors | 400-message floors |", "|---|---:|---:|---|---|---:|"]
    for seed, run in enumerate(("pace_H", "pace_H_s1")):
        e = out["runs"][run]
        keys = [k for k in e["long"] if k.startswith("as trained")]
        if e["bits"] and keys:
            rows = e["long"][keys[-1]]["main"]
            s4 = [v for k, v in e["s400"].items() if k.startswith("as trained")]
            dd = ("0", "2000", "4000", "8000")
            S.append(f"| H | {seed} | {e['bits']['intc_val_day_bpm']:.3f} | " + " / ".join(f2(rows[d]["time_ratio"]) for d in dd) + " | "
                     + " / ".join(f2(rows[d]["floors"]) for d in dd) + f" | {f2(s4[-1]['in_floors_mean']) if s4 else '-'} |")
    (RES / "slide_table.md").write_text("\n".join(S) + "\n")
    (RES / "tables.md").write_text("\n".join(L) + "\n")
    # README.md carries a copy of the summary table and of the fits between two marker lines, kept in step here
    readme = HERE / "README.md"
    text = readme.read_text()
    a, b = "<!-- SUMMARY: written by collect.py, do not edit -->", "<!-- /SUMMARY -->"
    if a in text and b in text:
        i0, i1 = L.index(next(x for x in L if x.startswith("## Summary"))), L.index(next(x for x in L if x.startswith("## Bits per message")))
        block = [x for x in L[i0 + 1:i1]]
        if out["fits"]:
            j0 = L.index(next(x for x in L if x.startswith("## Train-day fits")))
            j1 = next((k for k in range(j0 + 1, len(L)) if L[k].startswith("## ")), len(L))
            block += ["**Train-day fits** (2019-10-30; 100 windows each of INTC, AAPL, AMZN, SPY; 400 messages; trace = (setting, simulated / real span)):", ""] + L[j0 + 2:j1]
        readme.write_text(text[:text.index(a) + len(a)] + "\n" + "\n".join(block).rstrip() + "\n" + text[text.index(b):])
    print("\n".join(L))


if __name__ == "__main__":
    main()
