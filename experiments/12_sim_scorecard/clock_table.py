# Author: Claude Code, 2026-12-01
"""The clock repair on the scorecard: tables_clock.md and results.json key `clock.table`.

    ../../.venv/bin/python clock_table.py --base ladder_M_5d_2p --entry ladder_M_5d_2p_longfit "repaired, ..." [--entry ...]
                                          [--reference M_v2c_4x]

Each name is a label without its _seed<k>; seeds 0 and 1 are averaged. For the 17 symbols:
mean L1 and the same in floors (the symbol's second real sample = 1), the three timing
statistics as L1 above the floor, the time the rollouts span against the real continuation,
and for all 23 statistics the L1 above the floor averaged over the symbols, with the count of
statistics that moved closer to or further from the floor against the unrepaired label.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import HERE, SYMBOL, update_results_at

FLOOR = "real_next400"
TIMING = ("log_inter_arrival_time", "log_time_to_cancel", "vol_per_min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--entry", nargs=2, action="append", default=[], metavar=("NAME", "WHAT"),
                    help="a label (without _seed<k>) and what it is, e.g. --entry X_longfit 'repaired, fitted on a train day'; repeat")
    ap.add_argument("--reference", default="M_v2c_4x")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    res = json.loads((HERE / "results.json").read_text())
    lists = json.loads((HERE / "symbols.json").read_text())
    symbols = [s for g in ("A", "B") for s in lists[g]["symbols"]]
    by = res["by_symbol"]
    clock = res.get("clock", {}).get("existing", {})

    def sc(sym, label):
        return (res["scores"] if sym == SYMBOL else by[sym]["scores"]).get(label)

    names = [("unrepaired", a.base)] + [(what, name) for name, what in a.entry]
    names.append(("reference: 24-stock model of the same size", a.reference))
    stats = sorted(sc(SYMBOL, FLOOR)["l1"])
    table = {}
    for title, name in names:
        labels = [f"{name}_seed{k}" for k in a.seeds]
        rows, missing = {}, []
        for s in symbols:
            got = [sc(s, l) for l in labels]
            if not all(got):
                missing.append(s)
                continue
            f = sc(s, FLOOR)
            l1 = float(np.mean([g["l1_mean"] for g in got]))
            ratios = [clock.get(l, {}).get(s, {}).get("span_ratio_of_medians") for l in labels]
            rows[s] = {"l1_mean": l1, "w1_mean": float(np.mean([g["w1_mean"] for g in got])), "in_floors": l1 / f["l1_mean"],
                       "seed_values_l1": [g["l1_mean"] for g in got],
                       "above_floor": {n: float(np.mean([g["l1"][n] for g in got]) - f["l1"][n]) for n in stats},
                       "span_ratio": float(np.mean(ratios)) if all(r is not None for r in ratios) else None}
        if not rows:
            continue
        syms = list(rows)
        span = [rows[s]["span_ratio"] for s in syms if rows[s]["span_ratio"] is not None]
        table[name] = {"title": title, "symbols": syms, "missing": missing, "per_symbol": rows,
                       "l1_mean_over_symbols": float(np.mean([rows[s]["l1_mean"] for s in syms])),
                       "w1_mean_over_symbols": float(np.mean([rows[s]["w1_mean"] for s in syms])),
                       "in_floors_mean": float(np.mean([rows[s]["in_floors"] for s in syms])),
                       "per_seed_l1_mean_over_symbols": [float(np.mean([rows[s]["seed_values_l1"][i] for s in syms])) for i in range(len(a.seeds))],
                       "above_floor_mean_over_symbols": {n: float(np.mean([rows[s]["above_floor"][n] for s in syms])) for n in stats},
                       "span_ratio_geometric_mean": float(np.exp(np.mean(np.log(span)))) if span else None,
                       "symbols_with_span_ratio_between_0.67_and_1.5": int(sum(0.67 <= x <= 1.5 for x in span)) if span else None}
    base = table[a.base]
    for name, t in table.items():
        if name == a.base:
            continue
        common = [s for s in t["symbols"] if s in base["per_symbol"]]
        d = {n: float(np.mean([t["per_symbol"][s]["above_floor"][n] - base["per_symbol"][s]["above_floor"][n] for s in common])) for n in stats}
        others = [n for n in stats if n not in TIMING]
        t["against_unrepaired"] = {"change_in_l1_above_floor": d, "statistics_closer": sorted(n for n in stats if d[n] < 0),
                                   "statistics_further": sorted(n for n in stats if d[n] > 0),
                                   "other_20_closer": int(sum(d[n] < 0 for n in others)), "other_20_further": int(sum(d[n] > 0 for n in others)),
                                   "other_20_mean_change": float(np.mean([d[n] for n in others])),
                                   "other_20_largest_worsening": max(((d[n], n) for n in others))[::-1],
                                   "other_20_largest_improvement": min(((d[n], n) for n in others))[::-1],
                                   "symbols_with_lower_mean_l1": int(sum(t["per_symbol"][s]["l1_mean"] < base["per_symbol"][s]["l1_mean"] for s in common)),
                                   "symbols_compared": len(common)}
    update_results_at(["clock", "table"], {"labels": {k: v["title"] for k, v in table.items()}, "seeds": a.seeds, **table, "script": "clock_table.py"})

    out = ["# The clock repair on the scorecard (built by clock_table.py from results.json)", "",
           "Validation day 2019-12-30, 17 symbols, sampler seeds " + ", ".join(map(str, a.seeds)) + " averaged. L1 as the benchmark reports it; "
           "'in floors' divides by the mean L1 of the symbol's second real sample; 'above the floor' subtracts that sample's L1 of the same statistic.", "",
           "| label | what it is | symbols | mean L1 | in floors | " + " | ".join(f"{n}: L1 above the floor" for n in TIMING) + " | span of 400 messages, generated / real | symbols within 0.67 to 1.5 |",
           "|---|---|---:|---:|---:|" + "---:|" * len(TIMING) + "---:|---:|"]
    for name, t in table.items():
        af = t["above_floor_mean_over_symbols"]
        sr = "" if t["span_ratio_geometric_mean"] is None else f"{t['span_ratio_geometric_mean']:.2f}"
        out.append(f"| `{name}` | {t['title']} | {len(t['symbols'])} | {t['l1_mean_over_symbols']:.4f} | {t['in_floors_mean']:.2f} | "
                   + " | ".join(f"{af[n]:+.3f}" for n in TIMING) + f" | {sr} | {t['symbols_with_span_ratio_between_0.67_and_1.5']} |")
    out += ["", "## Against the unrepaired label", "",
            "| label | symbols with a lower mean L1 | other 20 statistics closer to the floor / further | their mean change | largest worsening | largest improvement |",
            "|---|---:|---:|---:|---|---|"]
    for name, t in table.items():
        if "against_unrepaired" in t:
            v = t["against_unrepaired"]
            out.append(f"| `{name}` | {v['symbols_with_lower_mean_l1']} of {v['symbols_compared']} | {v['other_20_closer']} / {v['other_20_further']} | {v['other_20_mean_change']:+.4f} | "
                       f"{v['other_20_largest_worsening'][0]} {v['other_20_largest_worsening'][1]:+.3f} | {v['other_20_largest_improvement'][0]} {v['other_20_largest_improvement'][1]:+.3f} |")
    out += ["", "## Per symbol: mean L1 (in floors), and the span ratio", "", "| symbol | " + " | ".join(f"`{n}`" for n in table) + " |", "|---|" + "---|" * len(table)]
    for s in symbols:
        cells = []
        for name, t in table.items():
            r = t["per_symbol"].get(s)
            cells.append("" if r is None else f"{r['l1_mean']:.4f} ({r['in_floors']:.2f})" + ("" if r["span_ratio"] is None else f", span {r['span_ratio']:.2f}"))
        out.append(f"| {s} | " + " | ".join(cells) + " |")
    out += ["", "## Every statistic: L1 above the floor, mean over the symbols", "", "| statistic | " + " | ".join(f"`{n}`" for n in table) + " |", "|---|" + "---:|" * len(table)]
    for n in stats:
        out.append(f"| {n} | " + " | ".join(f"{t['above_floor_mean_over_symbols'][n]:+.3f}" for t in table.values()) + " |")
    out += diagnosis(res.get("clock", {}))
    (HERE / "tables_clock.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:16]))


def diagnosis(c):
    """The diagnosis of diag_clock.py and fit_tilt.py as tables (everything from results.json, key clock)."""
    out = ["", "# Diagnosis (diag_clock.py)", "", "## a. Teacher forced on the validation day: is the predicted time gap calibrated?", "",
           "Real stream fed in; the model's probability of each time octave, type summed out, averaged over the 400 real messages after "
           "every window start, against the real frequency. 'One-step draw': one gap drawn per message from the model and thrown away.", "",
           "| model | symbol | P(gap >= 8.4 ms): predicted, real | P(gap >= 134 ms): predicted, real | P(gap >= 1.07 s): predicted, real | share above 10 ms: one-step draw, real | above 100 ms: one-step draw, real | mean gap ms: one-step draw, real |",
           "|---|---|---|---|---|---|---|---|"]
    for tag, d in c.get("calibration", {}).items():
        for sym, v in d.items():
            o, r = v["one_step_draw"], v["real"]
            out.append(f"| `{tag}` | {sym} | {v['predicted_above_8.4ms']:.4f}, {v['real_above_8.4ms']:.4f} | {v['predicted_above_134ms']:.4f}, {v['real_above_134ms']:.4f} | "
                       f"{v['predicted_above_1.07s']:.4f}, {v['real_above_1.07s']:.4f} | {o['share_above_10ms']:.4f}, {r['share_above_10ms']:.4f} | "
                       f"{o['share_above_100ms']:.4f}, {r['share_above_100ms']:.4f} | {o['gap_ms_mean']:.1f}, {r['gap_ms_mean']:.1f} |")
    out += ["", "## b, c. Free-running rollouts against the real continuation of the same windows", "",
            "Span = time the 400 generated messages cover; ratio of the medians over the windows. Quarters: messages 1 to 100 and 301 to 400.", "",
            "| run (model, day, real messages in the window at the start, tilt, seed) | symbol | span ratio | share above 10 ms: generated, real | above 100 ms: generated, real | mean gap ms: generated, real | first quarter span, generated / real | last quarter |",
            "|---|---|---:|---|---|---|---:|---:|"]
    for key, d in c.get("rollouts", {}).items():
        for sym, v in d.items():
            g, r = v["generated"], v["real"]
            out.append(f"| `{key}` | {sym} | {v['span_ratio_of_medians']:.2f} | {g['share_above_10ms']:.3f}, {r['share_above_10ms']:.3f} | {g['share_above_100ms']:.3f}, {r['share_above_100ms']:.3f} | "
                       f"{g['gap_ms_mean']:.1f}, {r['gap_ms_mean']:.1f} | {g['span_first_quarter_s_median'] / r['span_first_quarter_s_median']:.2f} | "
                       f"{g['span_last_quarter_s_median'] / r['span_last_quarter_s_median']:.2f} |")
    out += ["", "Rollouts already on disk (validation day), span ratio over the symbols (geometric mean, smallest to largest):", ""]
    for label, d in c.get("existing", {}).items():
        if "_all" in d:
            v = d["_all"]
            out.append(f"- `{label}`: {v['span_ratio_geometric_mean']:.2f} ({v['span_ratio_min']:.2f} to {v['span_ratio_max']:.2f}), {v['symbols']} symbols")
    out += ["", "## Where the feedback runs", "",
            "The model's own probability that the next gap is 8.4 ms or longer, averaged over the windows, by quarter of the rollout. "
            "free: everything sampled; real_gaps: the real time gaps fed in, the rest sampled; real_rest: the real messages, only the gaps sampled.", "",
            "| run | symbol | model's P(gap >= 8.4 ms), quarters 1 to 4 | real frequency, quarters 1 to 4 | span ratio | share of executions (E), quarter 1 -> 4, real |",
            "|---|---|---|---|---:|---|"]
    for key, d in c.get("drift", {}).items():
        for sym, v in d.items():
            ty = v["generated_type_shares_by_quarter_AFDXECU"]
            out.append(f"| `{key}` | {sym} | " + ", ".join(f"{x:.3f}" for x in v["predicted_share_at_or_above_8.4ms_by_quarter"]) + " | "
                       + ", ".join(f"{x:.3f}" for x in v["real_share_at_or_above_8.4ms_by_quarter"]) + f" | {v['span_ratio_of_medians']:.2f} | "
                       f"{ty[0][4]:.3f} -> {ty[3][4]:.3f}, {v['real_type_shares_AFDXECU'][4]:.3f} |")
    out += ["", "## The fit of the one number (fit_tilt.py)", "",
            "tilt: the odds of every time octave against the one below are multiplied by exp(number). long_bias: the odds of a gap of "
            "8.4 ms or more against a shorter one are multiplied by exp(number).", "",
            "| fit | which number | where it was fitted | fitted value | measured: value -> span ratio (geometric mean over the symbols) |", "|---|---|---|---:|---|"]
    for key, v in c.get("tilt_fit", {}).items():
        out.append(f"| `{key}` ({', '.join(v['symbols'])}) | {v.get('kind_of_number', 'tilt')} | {v['kind']} | {v['tilt']:.3f} | "
                   + "; ".join(f"{t['tilt']:.4f} -> {t['ratio']:.3f}" for t in v["trace"]) + " |")
    return out


if __name__ == "__main__":
    main()
