"""CPU: turn the per-message arrays of the scored runs into the tables, the decision rules and results.json.

    analyze.py

Reads data/tok09/codelengths/RUN/SYMBOL.npy for every run that has all 24 symbols, the v1 token caches
(for the message classes, which are the same for every arm), and for reference the stored arrays of
earlier experiments on exactly the same messages (`nn_frozen`: the 4x S model of experiment 03;
`nn_dyneval`; `cm_cold`: the context-mixing codec; `ladder4`: the counting model).

Units: bits per message of the set of messages named (the panel sample of 4,787,911 messages, or one
symbol's whole validation day). A class figure is the bits of one field on the messages of the class
divided by ALL messages of the set. Writes results.json and runs/tables.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARM_TEXT, ARMS, BIG, CODELEN, HERE, LEDGER, PANEL_SAMPLE_ROWS, RUNS, VAL, WHOLE_DAY, sample_mask,
                    write_json)
from lobzip import data
from lobzip.nn import prep, tokens as T
from s2_order0 import classes

GROUPS = T.GROUPS[:7]
CLASS_FIELDS = (("price_on_replace", "replace", T.G_PRICE), ("price_on_far_add", "far_add", T.G_PRICE),
                ("ref_on_deep_ref", "deep_ref", T.G_REF))
REFERENCES = ("nn_frozen", "nn_dyneval", "cm_cold", "ladder4")
REF_TEXT = {"nn_frozen": "experiment 03's 4x S model, v1 tokens (stored array)", "nn_dyneval": "the same with dynamic evaluation (stored array)",
            "cm_cold": "context-mixing codec of experiment 02 (stored array)", "ladder4": "counting model (stored array)"}
METRICS = ("total",) + GROUPS + tuple(c for c, _, _ in CLASS_FIELDS)


def masks():
    """Per symbol: the sample rows and the three classes (from the v1 tokens)."""
    out = {}
    for s in data.PANEL:
        tok = prep.load_tokens(s, VAL)["tok"]
        out[s] = {"sample": sample_mask(len(tok)), **classes(tok)}
    return out


def measure(load, M, symbols, rows):
    """Sums over `rows` ("sample" or "day") of the symbols -> {"n", "total", groups..., class fields...}
    in bits per message of those rows. load(symbol) -> float (n, 8) array."""
    n, g, c = 0, np.zeros(8), {k: 0.0 for k, _, _ in CLASS_FIELDS}
    for s in symbols:
        b = load(s)
        m = M[s]["sample"] if rows == "sample" else np.ones(len(b), bool)
        assert not np.isnan(b[m, 0]).any(), (s, rows)
        n += int(m.sum())
        g += b[m].sum(0, dtype=np.float64)
        for k, cls, col in CLASS_FIELDS:
            c[k] += float(b[m & M[s][cls], col].sum(dtype=np.float64))
    out = {"n": n, "total": float(g.sum() / n)}
    out.update({name: float(g[j] / n) for j, name in enumerate(GROUPS)})
    out.update({k: v / n for k, v in c.items()})
    return out


def run_loader(tag):
    return lambda s: np.load(BIG / "codelengths" / tag / f"{s}.npy", mmap_mode="r")


def ref_loader(name):
    return lambda s: np.load(CODELEN / name / s / f"{VAL}.npy", mmap_mode="r")


def complete_runs():
    d = BIG / "codelengths"
    runs = []
    for p in sorted(d.iterdir()) if d.exists() else []:
        if p.name.endswith("_f32") or "_s" not in p.name:
            continue
        if all((p / f"{s}.npy").exists() for s in data.PANEL):
            runs.append(p.name)
    return runs


def stats(values):
    v = np.array(values, np.float64)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "spread": float(v.max() - v.min()), "n": len(v)}


def paired(per_run, arm_a, arm_b, metric, where):
    """arm_b minus arm_a on the seeds both have. `real` by the rule fixed in the README."""
    seeds = sorted(set(per_run[arm_a]) & set(per_run[arm_b]))
    if not seeds:
        return None
    a = [per_run[arm_a][s][where][metric] for s in seeds]
    b = [per_run[arm_b][s][where][metric] for s in seeds]
    d = [y - x for x, y in zip(a, b)]
    spread = max(stats(a)["spread"], stats(b)["spread"])
    same_sign = all(x < 0 for x in d) or all(x > 0 for x in d)
    return {"seeds": seeds, "differences": d, "mean": float(np.mean(d)), "min": float(min(d)), "max": float(max(d)),
            "seed_spread_of_either_arm": spread,
            "real": bool(len(seeds) >= 2 and same_sign and abs(np.mean(d)) > spread),
            "basis": "one run against one run" if len(seeds) == 1 else f"{len(seeds)} seed-paired differences"}


def main():
    M = masks()
    assert sum(int(m["sample"].sum()) for m in M.values()) == PANEL_SAMPLE_ROWS
    runs = complete_runs()
    per_run = {}                                   # arm -> seed -> {"panel": ..., symbol: ..., "by_symbol": ...}
    for run in runs:
        arm, seed = run.split("_s")
        load = run_loader(run)
        r = {"panel": measure(load, M, data.PANEL, "sample")}
        for s in WHOLE_DAY:
            r[s] = measure(load, M, [s], "day")
        r["sample_by_symbol"] = {s: measure(load, M, [s], "sample")["total"] for s in data.PANEL}
        sc = json.loads((RUNS / f"score_{run}.json").read_text())
        slot = np.sum([v["slot_bits_sample"] for v in sc["per_symbol"].values()], 0) / PANEL_SAMPLE_ROWS
        from lobzip.nn import schema
        r["slot_bpm_panel"] = dict(zip(schema.of_width(len(slot)).slot_names, slot.tolist()))
        r["raw_bpm_panel"] = dict(zip(T.GROUPS, (np.sum([v["raw_bits_sample"] for v in sc["per_symbol"].values()], 0) / PANEL_SAMPLE_ROWS).tolist()))
        per_run.setdefault(arm, {})[int(seed)] = r
        print(run, f"panel {r['panel']['total']:.4f}", {s: round(r[s]["total"], 4) for s in WHOLE_DAY}, flush=True)
    refs = {}
    for name in REFERENCES:
        load = ref_loader(name)
        refs[name] = {"panel": measure(load, M, data.PANEL, "sample"), **{s: measure(load, M, [s], "day") for s in WHOLE_DAY},
                      "sample_by_symbol": {s: measure(load, M, [s], "sample")["total"] for s in data.PANEL}}
    arms = [a for a in ARMS if a in per_run]
    where_all = ("panel",) + WHOLE_DAY
    by_arm = {a: {w: {m: stats([per_run[a][s][w][m] for s in per_run[a]]) for m in METRICS} for w in where_all} for a in arms}
    for a in arms:
        by_arm[a]["seeds"] = sorted(per_run[a])
        by_arm[a]["sample_by_symbol"] = {s: float(np.mean([per_run[a][k]["sample_by_symbol"][s] for k in per_run[a]])) for s in data.PANEL}
        slots = list(per_run[a][by_arm[a]["seeds"][0]]["slot_bpm_panel"])
        by_arm[a]["slot_bpm_panel"] = {k: float(np.mean([per_run[a][s]["slot_bpm_panel"][k] for s in per_run[a]])) for k in slots}
        by_arm[a]["raw_bpm_panel"] = {k: float(np.mean([per_run[a][s]["raw_bpm_panel"][k] for s in per_run[a]])) for k in T.GROUPS}

    # ---- seed-paired differences between consecutive arms, every metric, panel and whole-day symbols
    steps = [("V0", "V1"), ("V1", "V2"), ("V2", "V3"), ("V3", "V4"), ("V4", "V5t"), ("V4", "V5v"), ("V4", "V5c"),
             ("V5c", "V5t"), ("V0", "V2"), ("V2", "V4"), ("V2", "V5t")]
    diffs = {}
    for a, b in steps:
        if a in per_run and b in per_run:
            diffs[f"{b}-{a}"] = {w: {m: paired(per_run, a, b, m, w) for m in METRICS} for w in where_all}

    # ---- the decision rules, exactly as fixed in advance
    def rule(key, metric, need, kind):
        d = diffs.get(key, {}).get("panel", {}).get(metric)
        if d is None:
            return None
        fall = -d["mean"]
        ok = fall >= need if kind == "fall" else abs(d["mean"]) >= need
        return {"arms": key, "metric": metric, "mean_change": d["mean"], "threshold": need, "kind": kind,
                "passes_threshold": bool(ok), "real_by_the_seed_rule": d["real"], "basis": d["basis"], "differences": d["differences"],
                "seed_spread_of_either_arm": d["seed_spread_of_either_arm"]}
    rules = {}
    a, b = rule("V1-V0", "price_on_replace", 0.10, "fall"), rule("V1-V0", "total", 0.03, "fall")
    if a and b:
        rules["test 1 (pmove)"] = {"parts": [a, b], "negative": not (a["passes_threshold"] and b["passes_threshold"])}
    for name, key, metric, need, kind in (("test 2 (pcache)", "V2-V1", "price_on_far_add", 0.05, "fall"),
                                           ("test 3 (lcache)", "V2-V1", "ref_on_deep_ref", 0.04, "fall"),
                                           ("test 4 (exact reference inputs)", "V3-V2", "size", 0.03, "move"),
                                           ("test 5a (clock features)", "V4-V3", "total", 0.03, "move"),
                                           ("test 5b (positions by time)", "V5t-V4", "total", 0.03, "move"),
                                           ("test 5b (positions by volume)", "V5v-V4", "total", 0.03, "move")):
        r = rule(key, metric, need, kind)
        if r:
            rules[name] = {"parts": [r], "negative": not r["passes_threshold"]}
    if "V2" in per_run:                             # the survey's extra clause for test 2, reported only
        n_amzn = per_run["V2"][min(per_run["V2"])]["AMZN"]["n"]
        rules.setdefault("test 2 (pcache)", {})["amzn_price_bits_on_far_adds_per_amzn_message"] = {
            a: by_arm[a]["AMZN"]["price_on_far_add"]["mean"] for a in arms}

    # ---- what got worse: fields where the later arm is above the earlier one
    worse = []
    for key, dd in diffs.items():
        for w in where_all:
            for m in GROUPS + ("total",):
                d = dd[w][m]
                if d and d["mean"] > 0:
                    worse.append({"arms": key, "where": w, "field": m, "mean_change": d["mean"], "real": d["real"],
                                  "differences": d["differences"], "seed_spread_of_either_arm": d["seed_spread_of_either_arm"]})

    ledger = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()] if LEDGER.exists() else []
    gpu = {"jobs": len(ledger), "seconds": round(sum(r["sec"] for r in ledger), 1),
           "seconds_stage_A": round(sum(r["sec"] for r in ledger if r.get("stage") == "A"), 1),
           "seconds_stage_B": round(sum(r["sec"] for r in ledger if r.get("stage") == "B"), 1),
           "max_peak_reserved_gb": max([r["peak_reserved_gb"] for r in ledger], default=0.0)}
    train = {p.stem[6:]: json.loads(p.read_text()) for p in sorted(RUNS.glob("train_*.json"))}
    res = {"date": VAL, "panel_sample_messages": PANEL_SAMPLE_ROWS,
           "accounting": "ideal codelength, Track B, frozen weights, validation day; bf16 autocast scoring; bits per message",
           "arms": {a: ARM_TEXT[a] for a in arms}, "runs": runs, "by_arm": by_arm, "per_run": per_run, "references": refs,
           "paired_differences": diffs, "decision_rules": rules, "worse": worse, "gpu": gpu, "training": train}
    for name in ("s0_sizing_2019-12-30", "s0_sizing_2019-10-30", "order0_gate", "lossless_dev96", "lossless_val8", "clock_thresholds"):
        p = RUNS / f"{name}.json"
        if p.exists():
            j = json.loads(p.read_text())
            res[name] = {k: v for k, v in j.items() if k not in ("rows", "per_symbol", "per_symbol_sums")}
    res["perturb"] = {p.stem[8:]: json.loads(p.read_text()) for p in sorted(RUNS.glob("perturb_*.json"))}
    # what the cheaper scoring arithmetic changes: the same run scored in float32 on some symbols
    f32 = {}
    for d in sorted((BIG / "codelengths").glob("*_f32")):
        for f in sorted(d.glob("*.npy")):
            x, y = np.load(f), np.load(BIG / "codelengths" / d.name[:-4] / f.name)
            ok = ~np.isnan(x[:, 0]) & ~np.isnan(y[:, 0])
            f32[f"{d.name[:-4]} {f.stem}"] = {"messages": int(ok.sum()), "bf16_bpm": float(y[ok].sum(dtype=np.float64) / ok.sum()),
                                             "float32_bpm": float(x[ok].sum(dtype=np.float64) / ok.sum()),
                                             "bf16_minus_float32_bpm": float((y[ok].astype(np.float64) - x[ok]).sum() / ok.sum()),
                                             "largest_abs_difference_in_one_message_group_bits": float(np.abs(y[ok] - x[ok]).max())}
    res["scoring_arithmetic_check"] = f32
    res["dyneval"] = {p.stem[8:]: json.loads(p.read_text()) for p in sorted(RUNS.glob("dyneval_*.json"))}
    for name in ("readout", "bar_thresholds", "v2_by_symbol"):          # stage B read-outs; side tables
        if (RUNS / f"{name}.json").exists():
            res[name] = json.loads((RUNS / f"{name}.json").read_text())
    write_json(HERE / "results.json", res)
    (RUNS / "tables.md").write_text(tables(res))
    print(tables(res))


# ----------------------------------------------------------------------------- markdown

def f3(x):
    return f"{x:.3f}"


def tables(res):
    by_arm, refs, arms = res["by_arm"], res["references"], list(res["arms"])
    L = []
    cols = ("total",) + GROUPS[:6] + tuple(c for c, _, _ in CLASS_FIELDS)
    head = "| arm | seeds | " + " | ".join(cols) + " |"
    L.append("**Panel sample (4,787,911 messages): mean over seeds, bpm**\n")
    L += [head, "|---|---:|" + "---:|" * len(cols)]
    for a in arms:
        L.append(f"| {a} | {len(by_arm[a]['seeds'])} | " + " | ".join(f3(by_arm[a]["panel"][c]["mean"]) for c in cols) + " |")
    for r in REFERENCES:
        L.append(f"| *{r}* | stored | " + " | ".join(f3(refs[r]["panel"][c]) for c in cols) + " |")
    L.append("\n**Seed spread (largest minus smallest over seeds), panel sample, bpm**\n")
    L += [head, "|---|---:|" + "---:|" * len(cols)]
    for a in arms:
        L.append(f"| {a} | {len(by_arm[a]['seeds'])} | " + " | ".join(f3(by_arm[a]["panel"][c]["spread"]) for c in cols) + " |")
    L.append("\n**Each run, panel sample total and the four whole-day symbols, bpm**\n")
    L += ["| run | panel sample | " + " | ".join(WHOLE_DAY) + " |", "|---|---:|" + "---:|" * len(WHOLE_DAY)]
    for a in arms:
        for s in by_arm[a]["seeds"]:
            r = res["per_run"][a][s]
            L.append(f"| {a} seed {s} | {r['panel']['total']:.4f} | " + " | ".join(f"{r[w]['total']:.4f}" for w in WHOLE_DAY) + " |")
    for w in WHOLE_DAY:
        L.append(f"\n**{w}, whole validation day ({res['per_run'][arms[0]][by_arm[arms[0]]['seeds'][0]][w]['n']:,} messages): mean over seeds, bpm of {w}**\n")
        L += [head, "|---|---:|" + "---:|" * len(cols)]
        for a in arms:
            L.append(f"| {a} | {len(by_arm[a]['seeds'])} | " + " | ".join(f3(by_arm[a][w][c]["mean"]) for c in cols) + " |")
        for r in REFERENCES:
            L.append(f"| *{r}* | stored | " + " | ".join(f3(refs[r][w][c]) for c in cols) + " |")
    L.append("\n**Seed-paired differences (later arm minus earlier arm), panel sample, bpm: mean [smallest, largest]; R = real by the seed rule**\n")
    L += ["| step | basis | " + " | ".join(cols) + " |", "|---|---|" + "---:|" * len(cols)]
    for key, dd in res["paired_differences"].items():
        cells = []
        for c in cols:
            d = dd["panel"][c]
            cells.append(f"{d['mean']:+.3f} [{d['min']:+.3f}, {d['max']:+.3f}]" + (" R" if d["real"] else ""))
        L.append(f"| {key} | {dd['panel']['total']['basis']} | " + " | ".join(cells) + " |")
    L.append("\n**Decision rules**\n")
    L += ["| test | quantity (panel sample) | change | threshold | passes the threshold | real by the seed rule | basis | verdict |", "|---|---|---:|---:|---|---|---|---|"]
    for name, r in res["decision_rules"].items():
        for p in r.get("parts", []):
            need = (f"fall of {p['threshold']:.2f}" if p["kind"] == "fall" else f"move of {p['threshold']:.2f}")
            L.append(f"| {name} | {p['metric']}, {p['arms']} | {p['mean_change']:+.4f} | {need} | {'yes' if p['passes_threshold'] else 'no'} | "
                     f"{'yes' if p['real_by_the_seed_rule'] else 'no'} | {p['basis']} | {'NEGATIVE' if r['negative'] else 'not negative'} |")
    L.append("\n**Sample total by symbol, mean over seeds, bpm of the symbol's sample rows**\n")
    L += ["| symbol | " + " | ".join(arms) + " | nn_frozen | cm_cold |", "|---|" + "---:|" * (len(arms) + 2)]
    for s in data.PANEL:
        L.append(f"| {s} | " + " | ".join(f3(by_arm[a]["sample_by_symbol"][s]) for a in arms)
                 + f" | {refs['nn_frozen']['sample_by_symbol'][s]:.3f} | {refs['cm_cold']['sample_by_symbol'][s]:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
