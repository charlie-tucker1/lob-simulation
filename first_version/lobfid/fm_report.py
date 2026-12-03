# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""EXPLORATORY, added 2026-12-01 after the registered analysis; enters no registered correlation.

Reads the score and failure files of the flow-matching test (results/fm-*/, written by lobfid.fm_rollout) for one
day and writes one table: per configuration the LOB-Bench aggregates of each sampler seed, their mean and the gap
between the seeds; and, against the autoregressive reference on the same day and windows, the difference of the
seed means next to the noise figure. The wording rule is that of rulers/PREREG.md ("Seed noise"): the noise figure
of a comparison is the largest gap between two seeds of either side, and a difference smaller than twice that
figure is not called a difference.

  python -m lobfid.fm_report --date 2019-12-30
writes results/fm-summary/<date>.{json,md} and results/fm-summary/manifest.json. Reads only; changes no score file."""
from __future__ import annotations

import argparse
import json
import re
import sys

from lobfid.pipeline import ROOT, now_pair, sha256_file, write_manifest

LABEL = "EXPLORATORY: added 2026-12-01 after the registered analysis; enters no registered correlation"
SEED_RE = re.compile(r"-seed\d+$")
AGG = ("l1_mean", "w1_mean", "l1_median", "w1_median")
IAT = "log_inter_arrival_time"
WO_IAT = "l1_mean_without_inter_arrival"    # derived here: the mean L1 over the other 22 statistics (the reference decodes gaps to 16 bin medians)


def _mean_without(scores, name):
    vals = [v["l1"] for k, v in scores.items() if k != name and v["l1"] is not None]
    return sum(vals) / len(vals) if vals else None


def _stats(g):
    """Mean and gap (largest minus smallest) over the runs of a group, for every aggregate and statistic."""
    runs = list(g["runs"].values())
    g["n_seeds"] = len(runs)
    g["sim"] = runs[0]["sim"]
    for kind, keys in (("aggregate", AGG + (WO_IAT,)), ("l1", list(runs[0]["l1"])), ("w1", list(runs[0]["w1"]))):
        g[kind] = {}
        for k in keys:
            vals = [r[kind][k] for r in runs if r[kind][k] is not None]
            g[kind][k] = {"mean": sum(vals) / len(vals) if vals else None, "seed_gap": (max(vals) - min(vals)) if len(vals) > 1 else None, "values": vals}
    for k in ("invalid_rate", "ms_per_message"):
        g[k] = sum(r[k] for r in runs) / len(runs)
    return g


def pool(groups, name, members):
    """A pooled group: the runs of several configurations together (say two training seeds x two sampler seeds). Its gap
    is then the range over all of them, which is the noise figure a comparison between model families should use."""
    runs = {}
    for m in members:
        runs.update(groups[m]["runs"])
    groups[name] = _stats({"runs": runs, "pooled_from": list(members)})
    return groups[name]


def collect(date, results=ROOT / "results"):
    """{configuration: {"runs": {name: {...}}}} for every scored fm-* directory of that day."""
    groups = {}
    for mp in sorted(results.glob("fm-*/manifest.json")):
        man = json.loads(mp.read_text())
        if man.get("date") != date or not man.get("scored"):
            continue
        sc = json.loads((mp.parent / "scores.json").read_text())
        fl = json.loads((mp.parent / "failures.json").read_text())
        c = fl["counters"]
        run = {"scores_path": f"results/{mp.parent.name}/scores.json", "failures_path": f"results/{mp.parent.name}/failures.json", "seed": man["seeds"]["sampler"],
               "sim": man["simulator"]["sim"], "aggregate": {**{k: sc["aggregate"][k] for k in AGG}, WO_IAT: _mean_without(sc["scores"], IAT)},
               "l1": {k: v["l1"] for k, v in sc["scores"].items()}, "w1": {k: v["w1"] for k, v in sc["scores"].items()},
               "invalid_rate": fl["invalid_rate"], "invalid_by_reason": fl["invalid_rate_by_reason"], "skipped_steps": fl["skipped_steps"], "short_rollouts": fl.get("short_rollouts"),
               "cancel_clipped": c["cancel_clipped"], "market_exhausted": c["market_exhausted"], "empty_touch_steps": c["empty_touch_steps"],
               "snapped_cancels": c.get("snapped_cancels"), "value_snaps": fl.get("value_snaps"), "messages": c["messages_written"], "samples": c["samples"],
               "ms_per_message": fl["latency"]["ms_per_message"], "device": fl["latency"]["device"], "network_calls_per_message": fl.get("network_calls_per_message"),
               "drift_ticks": {h: v["mean_abs_ticks"] for h, v in fl["drift_ticks_by_message_horizon"].items()}}
        groups.setdefault(SEED_RE.sub("", mp.parent.name), {"runs": {}})["runs"][mp.parent.name] = run
    for g in groups.values():
        _stats(g)
    return groups


def compare(a, b):
    """a minus b on every aggregate and statistic, with the noise figure (the larger seed gap of the two) and whether the
    difference is outside twice that figure. None where a side has one seed only: then nothing can be called."""
    out = {}
    for kind in ("aggregate", "l1", "w1"):
        out[kind] = {}
        for k, va in a[kind].items():
            vb = b[kind].get(k)
            if vb is None or va["mean"] is None or vb["mean"] is None:
                continue
            noise = max(va["seed_gap"], vb["seed_gap"]) if va["seed_gap"] is not None and vb["seed_gap"] is not None else None
            diff = va["mean"] - vb["mean"]
            out[kind][k] = {"difference": diff, "noise_figure": noise, "outside_twice_noise": (abs(diff) > 2 * noise) if noise is not None else None}
    return out


def _f(x, n=4):
    return "n/a" if x is None else f"{x:.{n}f}"


def markdown(date, groups, comparisons, ref):
    lines = [f"# Flow-matching test: LOB-Bench on {date} (EXPLORATORY, 2026-12-01)", "",
             f"Made by `lobfid/fm_report.py` from `results/fm-*/scores.json` and `failures.json`. Smaller distance = closer to the real day. "
             f"`gap` is the absolute difference between the two sampler seeds (for a pooled group: the range over all its runs). A difference from the reference (`{ref}`) is called only when it is "
             "larger than twice the noise figure (the larger of the two seed gaps), the rule of `rulers/PREREG.md`.", "",
             "`mean L1 w/o gaps` leaves out `log_inter_arrival_time` (22 statistics): the reference writes every time gap as one of 16 bin medians, which that statistic punishes.", "",
             "| configuration | seeds | mean L1 (each seed) | mean L1 | gap | mean L1 w/o gaps | gap | mean W1 (each seed) | mean W1 | gap | invalid rate | ms per message |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, g in groups.items():
        a = g["aggregate"]
        lines.append(f"| `{name}` | {g['n_seeds']} | {', '.join(_f(v) for v in a['l1_mean']['values'])} | {_f(a['l1_mean']['mean'])} | {_f(a['l1_mean']['seed_gap'])} | "
                     f"{_f(a[WO_IAT]['mean'])} | {_f(a[WO_IAT]['seed_gap'])} | {', '.join(_f(v) for v in a['w1_mean']['values'])} | {_f(a['w1_mean']['mean'])} | {_f(a['w1_mean']['seed_gap'])} | {_f(g['invalid_rate'])} | {_f(g['ms_per_message'], 3)} |")
    for name, cmp in comparisons.items():
        lines += ["", f"## `{name}` minus `{ref}`", "", "| quantity | difference | noise figure | outside twice the noise |", "|---|---|---|---|"]
        for k in ("l1_mean", WO_IAT, "w1_mean"):
            c = cmp["aggregate"][k]
            lines.append(f"| {k} | {c['difference']:+.4f} | {_f(c['noise_figure'])} | {c['outside_twice_noise']} |")
        ranked = sorted(cmp["l1"].items(), key=lambda kv: -abs(kv[1]["difference"]))
        lines += ["", "Per statistic (L1), largest absolute difference first; negative = the configuration is closer to the real day than the reference:", "",
                  "| statistic | configuration | reference | difference | noise figure | outside twice the noise |", "|---|---|---|---|---|---|"]
        for k, c in ranked:
            lines.append(f"| {k} | {_f(groups[name]['l1'][k]['mean'])} | {_f(groups[ref]['l1'][k]['mean'])} | {c['difference']:+.4f} | {_f(c['noise_figure'])} | {c['outside_twice_noise']} |")
    return "\n".join(lines) + "\n"


def status_lines(results=ROOT / "results"):
    """One line per finished job in the format of the job log of docs/STATUS.md; the caller appends the new ones with >>."""
    import datetime as dt
    tag = "FM exploratory (added after the registered analysis)"
    lines = []
    for mp in sorted((results / "train").glob("fm*/manifest.json")):
        man = json.loads(mp.read_text())
        if "ended" not in man or not man.get("checkpoints"):
            continue
        last = man["checkpoints"][str(man["steps_done"])]["val"]
        lines.append((man["ended"][:16], f"- {man['ended'][:16]} EST · {tag} train {man['run']}: steps {man['steps_done']} wall_s {man['wall_s']} classes {man['n_classes']} "
                      f"val type_side_nll_nats {last['type_side_nll_nats']:.4f} val flow_loss {last['flow_loss']:.4f} · results/train/{mp.parent.name}/manifest.json"))
    for mp in sorted(results.glob("fm-*/manifest.json")):
        man = json.loads(mp.read_text())
        if not man.get("scored"):
            continue
        when = dt.datetime.strptime(man["written"], "%a %b %d %H:%M:%S %Z %Y").strftime("%Y-%m-%d %H:%M")
        fl = json.loads((mp.parent / "failures.json").read_text())
        lines.append((when, f"- {when} EST · {tag} {man['simulator']['sim']} {mp.parent.name}: day {man['date']} rollouts {man['n_rollouts']} messages {man['messages']} "
                      f"rollout wall_s {man['wall_s']} invalid_rate {fl['invalid_rate']:.4f} l1_mean {man['aggregate']['l1_mean']:.4f} w1_mean {man['aggregate']['w1_mean']:.4f} "
                      f"· results/{mp.parent.name}/scores.json"))
    return [line for _, line in sorted(lines)]


def test_day(name, results=ROOT / "results"):
    """The single test-day run next to the registered simulators: read-only on every file it did not write. The reference
    files are the stored test-day scores (results/<variant>/scores.json, `returns` as repaired on 2026-12-01)."""
    import csv
    sc = json.loads((results / name / "scores.json").read_text())
    man = json.loads((results / name / "manifest.json").read_text())
    fl = json.loads((results / name / "failures.json").read_text())
    side = {}
    for v in ("tf-s4000-T1.0-C100", "tf-seed2-s4000-T1.0-C100", "zi"):
        o = json.loads((results / v / "scores.json").read_text())
        side[v] = {"path": f"results/{v}/scores.json", "period": o["period"], "l1_mean": o["aggregate"]["l1_mean"], "w1_mean": o["aggregate"]["w1_mean"],
                   WO_IAT: _mean_without(o["scores"], IAT), "l1": {k: x["l1"] for k, x in o["scores"].items()}}
    with open(ROOT / "rulers" / "runs" / "points.csv") as f:
        pop = sorted((float(r["l1_mean"]), r["variant"]) for r in csv.DictReader(f) if r["l1_mean"] not in ("", "None"))
    mine = sc["aggregate"]["l1_mean"]
    out = {"exploratory": LABEL, "name": name, "date": man["date"], "seed": man["seeds"]["sampler"], "scores_path": f"results/{name}/scores.json",
           "l1_mean": mine, "w1_mean": sc["aggregate"]["w1_mean"], WO_IAT: _mean_without(sc["scores"], IAT), "l1": {k: x["l1"] for k, x in sc["scores"].items()},
           "invalid_rate": fl["invalid_rate"], "invalid_by_reason": fl["invalid_rate_by_reason"], "skipped_steps": fl["skipped_steps"], "short_rollouts": fl["short_rollouts"],
           "value_snaps": fl.get("value_snaps"), "network_calls_per_message": fl.get("network_calls_per_message"), "ms_per_message": fl["latency"]["ms_per_message"],
           "drift_ticks": {h: v["mean_abs_ticks"] for h, v in fl["drift_ticks_by_message_horizon"].items()},
           "registered": side, "population": {"source": "rulers/runs/points.csv, column l1_mean (read only; this run is not in it)", "n_with_distance": len(pop),
                                              "n_lower_than_this_run": sum(v < mine for v, _ in pop), "lowest": pop[0], "highest": pop[-1]},
           "seed_noise_note": "one sampler seed and one training run: by rulers/PREREG.md nothing here is called better or worse inside twice the seed noise; "
                              "rulers/runs/summary.md gives the largest difference between two training seeds of the reference on this day"}
    lines = [f"# Flow-matching test: the single test-day run, {man['date']} (EXPLORATORY, 2026-12-01)", "",
             f"`{name}`: one run, sampler seed {out['seed']}. The other columns are the stored test-day scores of registered simulators, read and not changed. One run of one "
             "training seed: no difference in this table is called better or worse (rule of `rulers/PREREG.md`).", "",
             "| simulator | mean L1 | mean L1 without `log_inter_arrival_time` | mean W1 | file |", "|---|---|---|---|---|",
             f"| `{name}` | {mine:.4f} | {out[WO_IAT]:.4f} | {out['w1_mean']:.4f} | `{out['scores_path']}` |"]
    for v, o in side.items():
        lines.append(f"| `{v}` | {o['l1_mean']:.4f} | {o[WO_IAT]:.4f} | {o['w1_mean']:.4f} | `{o['path']}` |")
    lines += ["", f"Of the {len(pop)} registered simulators with a LOB-Bench distance (`rulers/runs/points.csv`), {out['population']['n_lower_than_this_run']} have a lower mean L1 than this run; "
              f"their range is {pop[0][0]:.4f} (`{pop[0][1]}`) to {pop[-1][0]:.4f} (`{pop[-1][1]}`).", "",
              "| statistic (L1) | this run | `tf-s4000-T1.0-C100` | difference |", "|---|---|---|---|"]
    ref = side["tf-s4000-T1.0-C100"]["l1"]
    for k in sorted(out["l1"], key=lambda k: -abs(out["l1"][k] - ref[k])):
        lines.append(f"| {k} | {out['l1'][k]:.4f} | {ref[k]:.4f} | {out['l1'][k] - ref[k]:+.4f} |")
    d = results / "fm-summary"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"test-{man['date']}"
    (d / f"{stem}.json").write_text(json.dumps(out, indent=1) + "\n")
    (d / f"{stem}.md").write_text("\n".join(lines) + "\n")
    man_path = d / "manifest.json"
    m = json.loads(man_path.read_text()) if man_path.exists() else {"exploratory": LABEL, "files": {}}
    m["files"].update({f"{stem}.json": sha256_file(d / f"{stem}.json"), f"{stem}.md": sha256_file(d / f"{stem}.md")})
    m.update(now_pair())
    write_manifest(man_path, m)
    print("\n".join(lines))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="exploratory: the table of the flow-matching test for one day")
    ap.add_argument("--date", default="2019-12-30")
    ap.add_argument("--ref", default="fm-val-ref", help="the configuration every other one is compared with")
    ap.add_argument("--pool", nargs="*", default=[], help="NAME=config1,config2: add a pooled group (training seeds together); skipped while a member is missing")
    ap.add_argument("--out-name", default=None, help="file stem under results/fm-summary/ (default: the date)")
    ap.add_argument("--test-run", default=None, help="the one test-day run: write results/fm-summary/test-<date>.{json,md} next to the registered scores and stop")
    ap.add_argument("--status-lines", action="store_true", help="print one docs/STATUS.md job line per finished job and stop")
    a = ap.parse_args(argv)
    if a.test_run:
        test_day(a.test_run); return 0
    if a.status_lines:
        print("\n".join(status_lines())); return 0
    groups = collect(a.date)
    if not groups:
        print("no scored fm-* run for", a.date); return 1
    for spec in a.pool:
        name, members = spec.split("=")
        if all(m in groups for m in members.split(",")):
            pool(groups, name, members.split(","))
    comparisons = {n: compare(g, groups[a.ref]) for n, g in groups.items() if a.ref in groups and n != a.ref}
    out = ROOT / "results" / "fm-summary"
    out.mkdir(parents=True, exist_ok=True)
    stem = a.out_name or a.date
    (out / f"{stem}.json").write_text(json.dumps({"exploratory": LABEL, "date": a.date, "reference": a.ref, "groups": groups, "comparisons": comparisons}, indent=1) + "\n")
    (out / f"{stem}.md").write_text(markdown(a.date, groups, comparisons, a.ref))
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"exploratory": LABEL, "files": {}}
    man["files"].update({f"{stem}.json": sha256_file(out / f"{stem}.json"), f"{stem}.md": sha256_file(out / f"{stem}.md")})
    man.update(now_pair())
    write_manifest(man_path, man)
    print((out / f"{stem}.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
