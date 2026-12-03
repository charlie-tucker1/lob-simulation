# Author: Claude Code, 2026-12-01
"""The tables of experiment 17, from the score files that t17_run.sh pulled: results.json and RESULTS.md.

    ./.venv/bin/python experiments/17_test_day/t17_table.py [--day test]

Reads   data/test17/<day>/{prep.json, scores/<label>.tar, bits/<run>.json}   this experiment's own files
        data/sim12/{scores,sym/<SYM>/scores}/<label>/scores.json            the VALIDATION day's score files (read only)
        experiments/17_test_day/registered.json                              the registered list
Every number and every answer follows the preregistration (PREREGISTRATION.md, sections 4 and 6)
mechanically: a label's score in floors = mean over the stocks of its mean L1 divided by the mean
L1 of `real_next400` of the same stock on the same day; a model's score = mean of sampler seeds
0 and 1; sampler-seed gap = their absolute difference; two models differ only if their scores
differ by more than twice the largest of their two sampler-seed gaps on the test day and the
training-seed gap of the validation day (0.06 as trained, 0.02 repaired).
With --day val the same tables are made from this experiment's validation-day proof (data/test17/val).
"""
from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM12 = ROOT / "data" / "sim12"
T_SEED = {"as_trained": 0.06, "repaired": 0.02}           # training-seed gap, validation day (preregistration, section 6)
SUFFIX = {"as_trained": "", "repaired": "_tiltfit"}
FLOOR = "real_next400"


_VAL_TARS = {}                                           # label -> {symbol: l1_mean}, from a copy of the bucket's validation-day tar


def val_l1(sym, label):
    """A label's mean L1 for one stock on the VALIDATION day: the laptop's score file (data/sim12, read only), else the
    bucket's own tar of that label (sim/scores/<label>.tar, copied to data/test17/val_existing/ by `t17_run.sh conditional`
    for runs whose validation scores were not on the laptop yet)."""
    p = (SIM12 / "scores" / label / "scores.json") if sym == "INTC" else (SIM12 / "sym" / sym / "scores" / label / "scores.json")
    try:
        return json.loads(p.read_text())["aggregate"]["l1_mean"]
    except (OSError, ValueError, KeyError):
        pass
    if label not in _VAL_TARS:
        _VAL_TARS[label] = {}
        t = ROOT / "data" / "test17" / "val_existing" / f"{label}.tar"
        if t.exists():
            try:
                with tarfile.open(t) as tf:
                    for m in tf.getmembers():
                        parts = m.name.split("/")
                        if len(parts) == 3 and parts[2] == "scores.json":
                            _VAL_TARS[label][parts[1]] = json.loads(tf.extractfile(m).read())["aggregate"]["l1_mean"]
            except (OSError, tarfile.TarError, ValueError, KeyError):
                pass
    return _VAL_TARS[label].get(sym)


def read_tar(path):
    """{symbol: {"scores": scores.json, "sample": sample.json}}, summary of one label's tar."""
    out, summ = {}, None
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            parts = m.name.split("/")
            if len(parts) == 2 and parts[1] == "summary.json":
                summ = json.loads(tf.extractfile(m).read())
            elif len(parts) == 3 and parts[2] in ("scores.json", "sample.json"):
                out.setdefault(parts[1], {})[parts[2][:-5]] = json.loads(tf.extractfile(m).read())
    return out, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="test", choices=["test", "val", "selftest"])
    a = ap.parse_args()
    reg = json.loads((HERE / "registered.json").read_text())
    D = ROOT / "data" / "test17" / ("val" if a.day == "selftest" else a.day)
    prep = json.loads((D / "prep.json").read_text())
    symbols = prep["symbols"]
    labels = {}
    if a.day == "selftest":
        # a check of this script alone: the EXISTING validation-day score files (data/sim12) put where the day's own
        # scores would be. Every "this day" number must then equal its "validation" number.
        names = [FLOOR, "real_as_generated"] + [f"{r}{suf}_seed{k}" for r in reg["runs"] for suf in SUFFIX.values() for k in reg["seeds"]]
        for label in names:
            got = {}
            for s in symbols:
                q = (SIM12 / "scores" / label / "scores.json") if s == "INTC" else (SIM12 / "sym" / s / "scores" / label / "scores.json")
                if q.exists():
                    got[s] = {"scores": json.loads(q.read_text())}
            if got:
                labels[label] = (got, None)
    for p in sorted((D / "scores").glob("*.tar")) if a.day != "selftest" else []:
        if (D / "scores" / (p.stem + ".json")).exists():           # the summary is written last: the tar is complete
            labels[p.stem] = read_tar(p)
    res = {"day": a.day, "date": prep["date"], "made": time.strftime("%Y-%m-%d %H:%M:%S"), "symbols": symbols,
           "absent": prep["absent"], "failed": prep["failed"], "no_windows": prep["no_windows"], "labels_scored": sorted(labels)}

    # ------------------------------------------------------------------ the day: stocks, starts, floor
    floor = {s: v["scores"]["aggregate"]["l1_mean"] for s, v in labels.get(FLOOR, ({}, None))[0].items() if "scores" in v}
    zero = {s: v["scores"]["aggregate"]["l1_mean"] for s, v in labels.get("real_as_generated", ({}, None))[0].items() if "scores" in v}
    val_starts = json.loads((SIM12 / "cloud" / "starts_all.json").read_text())["symbols"]
    facts = {}
    for s in reg["symbols"]:
        f = prep["facts"].get(s, {})
        facts[s] = {"starts_test" if a.day == "test" else "starts": f.get("n_windows"), "starts_validation": val_starts[s]["n_windows"],
                    "floor_l1": floor.get(s), "floor_l1_validation": val_l1(s, FLOOR), "real_as_generated_l1": zero.get(s),
                    "messages": f.get("stream_messages"), "messages_validation": val_starts[s]["stream_messages"],
                    "rows_0945_1545": f.get("day_rows_0945_1545"), "rows_0945_1545_validation": val_starts[s]["day_rows_0945_1545"],
                    "median_seconds_spanned_by_400_rows": f.get("median_seconds_spanned_by_400_rows"),
                    "median_spread_ticks": f.get("median_spread_ticks"), "median_mid_price_dollars": f.get("median_mid_price_dollars"),
                    "messages_before_the_first_window": f.get("messages_before_the_first_window")}
    res["stocks"] = facts
    if floor:
        res["floor_mean_l1_over_stocks"] = sum(floor.values()) / len(floor)
        res["floor_mean_l1_over_stocks_validation"] = sum(val_l1(s, FLOOR) for s in floor) / len(floor)

    # ------------------------------------------------------------------ a label's score in floors
    def score(label, syms=None):
        got = labels.get(label)
        if got is None or not floor:
            return None
        per = {s: v["scores"]["aggregate"]["l1_mean"] for s, v in got[0].items() if "scores" in v}
        use = [s for s in (syms or symbols) if s in per and s in floor]
        if not use:
            return None
        return {"floors": sum(per[s] / floor[s] for s in use) / len(use), "stocks": len(use), "missing": [s for s in symbols if s not in per],
                "l1_mean_over_stocks": sum(per[s] for s in use) / len(use), "per_stock_floors": {s: per[s] / floor[s] for s in use}}

    def val_score(label, syms):
        v = [(val_l1(s, label), val_l1(s, FLOOR)) for s in syms]
        if not all(x is not None and y for x, y in v):
            return None
        return sum(x / y for x, y in v) / len(v)

    models = {}
    for run, r in reg["runs"].items():
        m = {"conditional": r["conditional"], "registered_tilt": r["tilt"], "bundle": r["bundle"]}
        for kind, suf in SUFFIX.items():
            seeds = [score(f"{run}{suf}_seed{k}") for k in reg["seeds"]]
            vals = [val_score(f"{run}{suf}_seed{k}", symbols) for k in reg["seeds"]]
            vals17 = [val_score(f"{run}{suf}_seed{k}", reg["symbols"]) for k in reg["seeds"]]
            e = {"seeds": [None if x is None else x["floors"] for x in seeds],
                 "stocks": [None if x is None else x["stocks"] for x in seeds],
                 "validation_seeds": vals, "validation_seeds_17_stocks": vals17}
            if all(x is not None for x in seeds):
                both = [s for s in symbols if all(s in x["per_stock_floors"] for x in seeds)]      # the stocks both seeds have
                over = [sum(x["per_stock_floors"][s] for s in both) / len(both) for x in seeds]
                e["score"] = sum(over) / len(over)
                e["seed_gap"] = abs(over[0] - over[1])
                e["seeds_over_the_common_stocks"] = over
                e["stocks_in_the_score"] = len(both)
                e["stocks_left_out"] = [s for s in symbols if s not in both]
                e["per_stock_floors"] = {s: sum(x["per_stock_floors"][s] for x in seeds) / len(seeds) for s in both}
                if len(both) < len(symbols):                # the validation score over the same stocks, next to the usual one
                    v2 = [val_score(f"{run}{suf}_seed{k}", both) for k in reg["seeds"]]
                    if all(x is not None for x in v2):
                        e["validation_score_over_the_same_stocks"] = sum(v2) / len(v2)
            if all(x is not None for x in vals):
                e["validation_score"] = sum(vals) / len(vals)
                e["validation_seed_gap"] = abs(vals[0] - vals[1])
            m[kind] = e
            # what the rollouts themselves recorded
            rec = []
            for k in reg["seeds"]:
                got = labels.get(f"{run}{suf}_seed{k}")
                if got is None:
                    continue
                samples = [v["sample"] for v in got[0].values() if "sample" in v]
                if samples:
                    rec.append({"label": f"{run}{suf}_seed{k}", "checkpoint_sha256": sorted({x.get("checkpoint_sha256") for x in samples}),
                                "time_tilt": sorted({x.get("time_tilt") for x in samples}), "context_messages": sorted({x.get("context_messages") for x in samples}),
                                "date": sorted({x.get("date") for x in samples}), "seed": sorted({x.get("seed") for x in samples}),
                                "window": sorted({x.get("config", {}).get("n_ctx") for x in samples}),
                                "windows_with_a_shortened_start": {x["symbol"]: x.get("shortened_start_messages") for x in samples if x.get("windows_with_a_shortened_start")},
                                "forced_adds": sum(x.get("repaired_messages_forced_add", 0) for x in samples),
                                "rejected_draws_share": sum(x.get("rejected_draws", 0) for x in samples) / max(sum(x.get("draws", 0) for x in samples), 1),
                                "stocks_failed_in_scoring": sorted((got[1] or {}).get("failed", {}))})
            m[kind]["rollouts"] = rec
        bits = D / "bits" / f"{run}.json"
        if bits.exists():
            b = json.loads(bits.read_text())
            m["bits_intc"] = {"bpm": b["bpm"], "n": b["n"], "validation_bpm_stored_in_the_checkpoint": b["val_bpm_stored_in_the_checkpoint"]}
        models[run] = m
    res["models"] = models

    # ------------------------------------------------------------------ the registered comparisons
    # Every comparison is made over the stocks that ALL the labels it involves have (rule 6 of the preregistration and
    # deviation D1); when no label lacks a stock that is all the stocks of the day and the numbers are those of the table.
    def per_stock(label):
        got = labels.get(label)
        if got is None:
            return {}
        return {s: v["scores"]["aggregate"]["l1_mean"] / floor[s] for s, v in got[0].items() if "scores" in v and s in floor}

    def common(pairs):
        """The day's stocks that every label of the (run, kind) pairs has, in the day's order."""
        sets = [set(per_stock(f"{run}{SUFFIX[kind]}_seed{k}")) for run, kind in pairs for k in reg["seeds"]]
        if not sets or not all(sets):
            return []
        keep = set.intersection(*sets)
        return [s for s in symbols if s in keep]

    def entry_over(run, kind, syms):
        """A model's score and sampler-seed gap over the stocks `syms`."""
        if not syms:
            return None
        per = [per_stock(f"{run}{SUFFIX[kind]}_seed{k}") for k in reg["seeds"]]
        vals = [sum(q[s] for s in syms) / len(syms) for q in per]
        return {"score": sum(vals) / len(vals), "seed_gap": abs(vals[0] - vals[1]), "seeds": vals}

    def left_out(syms):
        return [s for s in symbols if s not in syms]

    def differ(x, y, kind, t=None):
        """(x - y, threshold, passes) for two models' entries of one kind, by the noise rule."""
        if x is None or y is None:
            return None
        thr = 2 * max(x["seed_gap"], y["seed_gap"], T_SEED[kind] if t is None else t)
        d = x["score"] - y["score"]
        return {"difference": d, "threshold": thr, "differ": abs(d) > thr}

    def pair(a_run, b_run):
        out = {}
        for kind in SUFFIX:
            syms = common([(a_run, kind), (b_run, kind)])
            x, y = entry_over(a_run, kind, syms), entry_over(b_run, kind, syms)
            c = differ(x, y, kind)
            if c is not None:
                c.update({"first": a_run, "second": b_run, "first_score": x["score"], "second_score": y["score"],
                          "first_seed_gap": x["seed_gap"], "second_seed_gap": y["seed_gap"], "stocks": len(syms), "stocks_left_out": left_out(syms),
                          "first_is_better": bool(c["differ"] and c["difference"] < 0), "second_is_better": bool(c["differ"] and c["difference"] > 0)})
            out[kind] = c
        return out

    sizes = ["ladder_L_5d_2p", "ladder_XL_5d_2p", "ladder_XXL_5d_2p", "ladder_H_5d_2p"]
    qa = {}
    for kind in SUFFIX:
        syms = common([(x, kind) for x in sizes])
        ent = {x: entry_over(x, kind, syms) for x in sizes}
        pairs = [(x, y, differ(ent[x], ent[y], kind)) for i, x in enumerate(sizes) for y in sizes[i + 1:]]
        if syms and all(c is not None for _, _, c in pairs):
            sc = {x: ent[x]["score"] for x in sizes}
            qa[kind] = {"scores": sc, "seed_gaps": {x: ent[x]["seed_gap"] for x in sizes}, "range": max(sc.values()) - min(sc.values()),
                        "stocks": len(syms), "stocks_left_out": left_out(syms),
                        "pairs_that_differ": [{"first": x, "second": y, **c} for x, y, c in pairs if c["differ"]],
                        "largest_threshold": max(c["threshold"] for _, _, c in pairs), "smallest_threshold": min(c["threshold"] for _, _, c in pairs),
                        "flat": not any(c["differ"] for _, _, c in pairs)}
        else:
            qa[kind] = None
    qe = {"models": {}}
    for run, m in models.items():
        syms = common([(run, "as_trained"), (run, "repaired")])
        x, y = entry_over(run, "as_trained", syms), entry_over(run, "repaired", syms)
        if x is not None and y is not None:
            thr = 2 * max(x["seed_gap"], y["seed_gap"], T_SEED["as_trained"])
            d = x["score"] - y["score"]
            qe["models"][run] = {"as_trained": x["score"], "repaired": y["score"], "as_trained_minus_repaired": d, "threshold": thr,
                                 "improves_by_the_rule": d > thr, "repaired_is_lower": d > 0, "conditional": m["conditional"],
                                 "stocks": len(syms), "stocks_left_out": left_out(syms)}
    main_list = [v for v in qe["models"].values() if not v["conditional"]]
    if main_list:
        qe.update({"main_list_models": len(main_list), "improve_by_the_rule": sum(v["improves_by_the_rule"] for v in main_list),
                   "repaired_is_lower": sum(v["repaired_is_lower"] for v in main_list),
                   "mean_as_trained_minus_repaired": sum(v["as_trained_minus_repaired"] for v in main_list) / len(main_list)})
    res["questions"] = {
        "a_flat_across_sizes_from_31M": qa,
        "b_window_2048_against_128": {"7.6M": pair("ctx2048_M_5d_2p", "ladder_M_5d_2p"), "31M": pair("ctx2048_L_5d_2p", "ladder_L_5d_2p")},
        "c_whole_market_against_24_stocks_31M": pair("ladder_L_5d_2p", "data_L_panel_eqsteps"),
        "d_december_days_against_older_days": pair("dbn_L_dec3d", "dbn_L_old3d"),
        "e_clock_repair": qe}
    res["rule"] = {"training_seed_gap": T_SEED, "text": "two models differ only if |difference| > 2 x max(sampler-seed gap of each on this day, training-seed gap)"}
    out_json = HERE / {"test": "results.json", "val": "results_val.json", "selftest": "results_selftest.json"}[a.day]
    out_json.write_text(json.dumps(res, indent=1))

    # ------------------------------------------------------------------ RESULTS.md
    f4 = lambda x: "" if x is None else f"{x:.4f}"
    f3 = lambda x: "" if x is None else f"{x:.3f}"
    title = {"test": "the test day 2020-01-30", "val": "the proof on the validation day 2019-12-30",
             "selftest": "SELF-TEST of t17_table.py on the existing validation-day scores (not a result of this experiment)"}[a.day]
    L = [f"# Experiment 17: {title}", "",
         f"Made {res['made']} by `t17_table.py` from `data/test17/{a.day}/`; every number is in `{out_json.name}`. "
         "Scores are in floors (lower is better; 1.00 = as close to the real continuation as a second real sample of the same stock and day).", "",
         "## 1. The day", "",
         f"Stocks with windows: {len(symbols)} of {len(reg['symbols'])}"
         + (f"; absent {prep['absent']}, failed {prep['failed']}, no windows {prep['no_windows']}" if (prep['absent'] or prep['failed'] or prep['no_windows']) else "") + ".", "",
         "| stock | starts, this day | starts, validation | rows 09:45 to 15:45, this day | validation | floor mean L1, this day | validation | real continuation through the converter, mean L1 | seconds spanned by 400 rows (median) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in reg["symbols"]:
        f = facts[s]
        L.append(f"| {s} | {f.get('starts_test', f.get('starts'))} | {f['starts_validation']} | {f['rows_0945_1545']} | {f['rows_0945_1545_validation']} | "
                 f"{f4(f['floor_l1'])} | {f4(f['floor_l1_validation'])} | {f4(f['real_as_generated_l1'])} | "
                 f"{'' if f['median_seconds_spanned_by_400_rows'] is None else round(f['median_seconds_spanned_by_400_rows'], 1)} |")
    if floor:
        L += ["", f"Mean of the floor's mean L1 over the stocks: {res['floor_mean_l1_over_stocks']:.4f} this day, "
                  f"{res['floor_mean_l1_over_stocks_validation']:.4f} on the validation day (same stocks)."]
    L += ["", "## 2. Every registered model", "",
          "| model | validation, as trained | this day, as trained (seeds) | seed gap | validation, repaired | this day, repaired (seeds) | seed gap | tilt | INTC bits per message: validation, this day |",
          "|---|---:|---|---:|---:|---|---:|---:|---|"]
    for run, m in models.items():
        x, y = m["as_trained"], m["repaired"]
        if "score" not in x and "score" not in y and m["conditional"]:
            L.append(f"| `{run}` (conditional) | {f3(x.get('validation_score'))} | not evaluated | | {f3(y.get('validation_score'))} | not evaluated | | | |")
            continue
        tilt = sorted({t for r in y["rollouts"] for t in r["time_tilt"]})
        cell = lambda e: ((f"{e['score']:.3f} ({e['seeds_over_the_common_stocks'][0]:.3f}, {e['seeds_over_the_common_stocks'][1]:.3f})"
                           + (f" over {e['stocks_in_the_score']} stocks, without {', '.join(e['stocks_left_out'])}; validation over the same "
                              f"{e.get('validation_score_over_the_same_stocks', float('nan')):.3f}" if e["stocks_left_out"] else ""))
                          if "score" in e else "missing: " + str(e["seeds"]))
        b = m.get("bits_intc")
        L.append(f"| `{run}`{' (conditional)' if m['conditional'] else ''} | {f3(x.get('validation_score'))} | {cell(x)} | {f3(x.get('seed_gap'))} | "
                 f"{f3(y.get('validation_score'))} | {cell(y)} | {f3(y.get('seed_gap'))} | {', '.join(str(t) for t in tilt)} | "
                 + ("" if b is None else f"{b['validation_bpm_stored_in_the_checkpoint']}, {b['bpm']}") + " |")
    L += ["", "Validation scores are the existing ones (`data/sim12`), by the same formula over the same stocks.", "",
          "## 3. The registered questions, by the registered rule", ""]
    q = res["questions"]
    for kind in SUFFIX:
        c = q["a_flat_across_sizes_from_31M"][kind]
        if c is None:
            L.append(f"- (a) {kind}: not all four sizes are scored.")
        else:
            L.append(f"- (a) {kind.replace('_', ' ')}: L {c['scores']['ladder_L_5d_2p']:.3f}, XL {c['scores']['ladder_XL_5d_2p']:.3f}, XXL {c['scores']['ladder_XXL_5d_2p']:.3f}, "
                     f"H {c['scores']['ladder_H_5d_2p']:.3f}" + (f" (over {c['stocks']} stocks, without {', '.join(c['stocks_left_out'])})" if c["stocks_left_out"] else "")
                     + f"; range {c['range']:.3f}; thresholds {c['smallest_threshold']:.3f} to {c['largest_threshold']:.3f}; "
                     + ("no pair differs by the rule: FLAT." if c["flat"] else "pairs that differ by the rule: "
                        + "; ".join(f"{p['first']} minus {p['second']} = {p['difference']:+.3f} (threshold {p['threshold']:.3f})" for p in c["pairs_that_differ"]) + ": NOT flat."))

    def line(tag, c, kind):
        if c is None:
            return f"- {tag} {kind.replace('_', ' ')}: not scored."
        verdict = ("no difference by the rule" if not c["differ"] else f"`{c['first'] if c['first_is_better'] else c['second']}` is better by the rule")
        return (f"- {tag} {kind.replace('_', ' ')}" + (f" (over {c['stocks']} stocks, without {', '.join(c['stocks_left_out'])})" if c["stocks_left_out"] else "")
                + f": `{c['first']}` {c['first_score']:.3f} against `{c['second']}` {c['second_score']:.3f}; "
                f"difference {c['difference']:+.3f}, threshold {c['threshold']:.3f}: {verdict}.")
    for tag, key in (("(b) 7.6 M,", "7.6M"), ("(b) 31 M,", "31M")):
        for kind in SUFFIX:
            L.append(line(tag, q["b_window_2048_against_128"][key][kind], kind))
    for tag, key in (("(c)", "c_whole_market_against_24_stocks_31M"), ("(d)", "d_december_days_against_older_days")):
        for kind in SUFFIX:
            L.append(line(tag, q[key][kind], kind))
    e = q["e_clock_repair"]
    if e["models"]:
        L.append(f"- (e) main list, {e.get('main_list_models', 0)} models: the repair improves the score by the rule in {e.get('improve_by_the_rule')}; the repaired score is lower in "
                 f"{e.get('repaired_is_lower')}; mean of (as trained minus repaired) {e.get('mean_as_trained_minus_repaired', float('nan')):+.3f} floors. Per model: "
                 + "; ".join(f"`{r}` {v['as_trained_minus_repaired']:+.3f} (threshold {v['threshold']:.3f}{', passes' if v['improves_by_the_rule'] else ''}"
                             + (f"; over {v['stocks']} stocks, without {', '.join(v['stocks_left_out'])}" if v["stocks_left_out"] else "") + ")"
                             for r, v in e["models"].items()) + ".")
    L += ["", "## 4. What the rollouts recorded", ""]
    notes = []
    for run, m in models.items():
        for kind in SUFFIX:
            for r in m[kind]["rollouts"]:
                want = reg["runs"][run].get("ckpt_sha256_12")
                bad = []
                if want and any(not (c or "").startswith(want) for c in r["checkpoint_sha256"]):
                    bad.append(f"checkpoint {r['checkpoint_sha256']} is not the registered {want}")
                if isinstance(reg["runs"][run]["tilt"], float) and r["time_tilt"] != [reg["runs"][run]["tilt"] if kind == "repaired" else 0.0]:
                    bad.append(f"time_tilt {r['time_tilt']}")
                if r["date"] != [prep["date"]]:
                    bad.append(f"date {r['date']}")
                if r["windows_with_a_shortened_start"]:
                    bad.append(f"windows started with less history: {r['windows_with_a_shortened_start']}")
                if r["forced_adds"]:
                    bad.append(f"forced adds {r['forced_adds']}")
                if r["stocks_failed_in_scoring"]:
                    bad.append(f"stocks that failed in scoring {r['stocks_failed_in_scoring']}")
                if bad:
                    notes.append(f"- `{r['label']}`: " + "; ".join(bad))
    n_roll = sum(len(m[k]["rollouts"]) for m in models.values() for k in SUFFIX)
    L.append(f"{n_roll} model labels scored. " + ("Every one records the registered checkpoint, the registered tilt (0 as trained), the day, "
             "no window with a shortened start, no forced add and no stock that failed in scoring." if not notes else "Notes:"))
    L += notes
    res["notes"] = notes
    out_json.write_text(json.dumps(res, indent=1))
    (HERE / {"test": "RESULTS.md", "val": "RESULTS_val.md", "selftest": "RESULTS_selftest.md"}[a.day]).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
