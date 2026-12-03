"""Collect everything into results.json and tables.md.

    .venv/bin/python experiments/01_where_the_bits_go/report.py

Reads baselines_{dev,test}.jsonl, ladder_{dev,test}.json, analysis_dev.json,
time_extra_dev.json and data/budget/analysis_tables.npz (whatever exists), and the toy codec
sizes of experiments/00_foundation/results.json. bpm = bits per message, always
message-weighted when several symbol-days are pooled: 8 * sum(bytes) / sum(messages).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from lobzip import data  # noqa: E402
from lobzip.budget import CLASSES, GROUPS, columns  # noqa: E402
from lobzip.budget.analysis import entropy_deficit  # noqa: E402

COMPRESSORS = ("gzip-9", "bzip2-9", "zstd-19", "zstd-22-long31", "xz-9e", "7z-ppmd-o32-2g")
RAW_GROUPS = ("time", "type", "side", "price", "size", "ref+id", "misc")
LN2 = float(np.log(2))
R = {}                    # results.json
MD = []                   # tables.md: one (title, lines) entry per table
ORDER = ("T0.", "T1.", "T2.", "T2b.", "T2c.", "T2d.", "T3.", "T3b.", "T4a.", "T4b.", "T4c.", "T4d.", "T4e.", "T4e2.", "T4f.", "T4g.",
         "T4h.", "T4i.", "T4j.", "T5.", "T6.", "T7a.", "T7b.", "T7c.")     # the order of the tables in tables.md


def table(title, header, rows, note=""):
    lines = [f"\n### {title}\n", "| " + " | ".join(header) + " |",
             "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(f"{x:,.3f}" if isinstance(x, float) else (f"{x:,}" if isinstance(x, int) else str(x)) for x in r) + " |")
    if note:
        lines.append("\n" + note)
    MD.append((title, lines))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ----------------------------------------------------------------------------- items 1, 2

def baselines():
    rows = load_jsonl(HERE / "baselines_dev.jsonl") + load_jsonl(HERE / "baselines_test.jsonl")
    refs = {(r["symbol"], r["date"]): r for r in rows if r["rep"] == "reference"}
    jobs = [r for r in rows if "compressor" in r]
    R["baseline_runs"] = [r for r in rows if r["rep"] == "run"]
    size = {(r["symbol"], r["date"], r["rep"], r["column"], r["compressor"]): r["bytes"] for r in jobs}
    scopes = {f"INTC {d}": [("INTC", d)] for d in data.DATES}
    scopes["panel 2019-12-30 (validation)"] = [(s, data.VAL_DATE) for s in data.PANEL]
    scopes["panel 2020-01-30 (test)"] = [(s, data.TEST_DATE) for s in data.PANEL]
    scopes = {k: v for k, v in scopes.items() if all(sd in refs for sd in v)}
    out = {"reference": {}, "compressed_bpm": {}, "best_tool": {}, "tools_run": {}, "per_group_bpm": {}, "checks": {}}

    ref_rows = []
    for name, sds in scopes.items():
        n = sum(refs[sd]["n"] for sd in sds)
        tot = {k: sum(refs[sd][k] for sd in sds) for k in ("native_bytes", "coded_field_bytes", "packed_bytes", "csv_bytes", "canonB_bytes", "canonA_bytes")}
        out["reference"][name] = {"messages": n, **tot, **{k.replace("bytes", "bpm"): 8 * v / n for k, v in tot.items()}}
        ref_rows.append([name, n] + [x for k in ("native_bytes", "coded_field_bytes", "packed_bytes", "csv_bytes") for x in (tot[k], 8 * tot[k] / n)]
                        + [8 * tot["canonB_bytes"] / n, 8 * tot["canonA_bytes"] / n])
    table("T1. Reference sizes (measured; nothing is compressed here)", ["scope", "messages", "native ITCH bytes", "bpm", "coded-field bytes", "bpm", "packed bytes", "bpm", "CSV bytes", "bpm", "canonical columns B, bpm", "canonical columns A, bpm"], ref_rows,
          "native = ITCH 5.0 message bodies; coded fields = native minus stock locate, tracking number, stock symbol and match number; packed = 43-byte records; CSV = lobzip.data.csv_bytes; "
          "canonical columns = representation (e), the book-relative fields as dense columns of the narrowest integer width, before any compressor (B without ids, A with).")

    def total(sds, rep, comp, how):
        """bytes over the symbol-days, columns together ('*') or the sum of separate columns"""
        if how == "together":
            return sum(size[(s, d, rep, "*", comp)] for s, d in sds)
        if rep == "canonA":      # Track A separately = the Track B columns + the id column
            return total(sds, "canonB", comp, "separate") + sum(size[(s, d, "canonA", "new_id", comp)] for s, d in sds)
        names = [n for n, _ in columns.RAW_COLUMNS] if rep in ("columns", "delta") else [c for c in columns.CANON_GROUP if c != "new_id"]
        return sum(size[(s, d, rep, c, comp)] for s, d in sds for c in names)

    variants = [("csv", "together"), ("packed", "together"), ("columns", "together"), ("columns", "separate"),
                ("delta", "together"), ("delta", "separate"), ("canonB", "together"), ("canonB", "separate"),
                ("canonA", "together"), ("canonA", "separate")]
    label = {"csv": "(a) CSV", "packed": "(b) packed rows", "columns": "(c) columns", "delta": "(d) delta columns",
             "canonB": "(e) canonical, Track B", "canonA": "(e) canonical + ids, Track A"}
    for name, sds in scopes.items():
        n = sum(refs[sd]["n"] for sd in sds)
        def complete(comp, rep, how):
            """Has this tool been run on this representation of every symbol-day of the scope?"""
            try:
                total(sds, rep, comp, how)
            except KeyError:
                return False
            return True

        # a cell exists only where the tool finished all symbol-days of the scope
        grid = {}
        for rep, how in variants:
            cells = {c: 8 * total(sds, rep, c, how) / n for c in COMPRESSORS if complete(c, rep, how)}
            if cells:
                grid[f"{rep}/{how}"] = cells
        if not grid:
            continue                                      # nothing finished for this scope yet
        out["tools_run"][name] = {v: list(g) for v, g in grid.items()}
        out["compressed_bpm"][name] = grid
        out["best_tool"][name] = {v: min(grid[v], key=grid[v].get) for v in grid}
        full = all(len(grid.get(f"{rep}/{how}", {})) == len(COMPRESSORS) for rep, how in variants)
        table(f"T2. General-purpose compressors, bpm: {name}", ["representation"] + list(COMPRESSORS) + ["best"],
              [[f"{label[rep]}, {how}"] + [grid.get(f"{rep}/{how}", {}).get(c, "not run") for c in COMPRESSORS]
               + [min(grid[f"{rep}/{how}"].values()) if f"{rep}/{how}" in grid else "not run"] for rep, how in variants],
              "Real compressed bytes of the command-line tools, single-threaded; 'separate' = each column its own file, sizes added."
              + ("" if full else " 'not run' = not run (or not finished) on all symbol-days of this scope, see the README; the best is over the tools that were."))
        # per field group, from the separately compressed columns
        pg = {}
        for rep, group_of, groups in (("columns", columns.RAW_GROUP, RAW_GROUPS), ("delta", columns.RAW_GROUP, RAW_GROUPS),
                                      ("canonB", columns.CANON_GROUP, GROUPS[:-1])):
            pg[rep] = {}
            for comp in grid.get(f"{rep}/separate", {}):
                acc = defaultdict(float)
                for col, g in group_of.items():
                    if col != "new_id":
                        acc[g] += sum(size[(s, d, rep, col, comp)] for s, d in sds)
                pg[rep][comp] = {g: 8 * acc[g] / n for g in groups}
        pg["canonA_id"] = {comp: 8 * sum(size[(s, d, "canonA", "new_id", comp)] for s, d in sds) / n for comp in grid.get("canonA/separate", {})}
        out["per_group_bpm"][name] = pg
        if name.startswith("panel") or name.endswith(data.VAL_DATE):
            both = [c for c in COMPRESSORS if c in pg["canonB"] and c in pg["canonA_id"]]
            if both:
                table(f"T2b. Per field group under each compressor, bpm, canonical columns compressed separately: {name}",
                      ["compressor"] + list(GROUPS) + ["total A"],
                      [[c] + [pg["canonB"][c][g] for g in GROUPS[:-1]] + [pg["canonA_id"][c], sum(pg["canonB"][c].values()) + pg["canonA_id"][c]] for c in both])
            for rep in ("columns", "delta"):
                if pg[rep]:
                    table(f"T2c. Per column group under each compressor, bpm, ({'c' if rep == 'columns' else 'd'}) {rep} compressed separately: {name}",
                          ["compressor"] + list(RAW_GROUPS) + ["total"],
                          [[c] + [pg[rep][c][g] for g in RAW_GROUPS] + [sum(pg[rep][c].values())] for c in COMPRESSORS if c in pg[rep]])
    best_rows = []
    for name in scopes:
        if name in out["compressed_bpm"]:
            g = out["compressed_bpm"][name]
            best_rows.append([name] + [min(g[f"{rep}/{how}"].values()) if f"{rep}/{how}" in g else "not run" for rep, how in variants])
    table("T2d. Best general-purpose compressor per representation, bpm (the minimum over the six tools)",
          ["scope"] + [f"{rep} {how[:3]}" for rep, how in variants], best_rows)
    out["checks"] = {"jobs": len(jobs), "roundtrip_failed": sum(1 for r in jobs if r["verified"] is False),
                     "roundtrip_verified": sum(1 for r in jobs if r["verified"] is True),
                     "not_verified_7z": sum(1 for r in jobs if r["verified"] is None),
                     "verified_7z": sum(1 for r in jobs if r["verified"] is True and r["compressor"].startswith("7z")),
                     "canon_columns_rebuild_stream": all(r["canon_roundtrip_A"] and r["canon_roundtrip_B"] and r["delta_roundtrip"] for r in refs.values()),
                     "cpu_seconds": {c: round(sum(r["seconds"] for r in jobs if r["compressor"] == c)) for c in COMPRESSORS}}
    checks = [r for scope in ("dev", "test") for r in load_jsonl(HERE / f"baselines_7z_check_{scope}.jsonl")]
    by_rep = defaultdict(lambda: [0, 0, 0])
    for r in checks:
        by_rep[r["rep"]][0] += 1
        by_rep[r["rep"]][1] += bool(r["extracted_equal"])
        by_rep[r["rep"]][2] += r["bytes"] == r["recorded_bytes"]
    n7 = defaultdict(int)
    for r in jobs:
        if r["compressor"].startswith("7z"):
            n7[r["rep"]] += 1
    out["checks"]["second_pass_7z_total"] = {"rebuilt_and_extracted": len(checks), "extracted_equal_to_input": sum(bool(r["extracted_equal"]) for r in checks),
                                             "same_size_as_recorded": sum(r["bytes"] == r["recorded_bytes"] for r in checks)}
    out["checks"]["second_pass_7z"] = {rep: {"archives_in_baselines": n7[rep], "rebuilt_and_extracted": by_rep[rep][0], "extracted_equal_to_input": by_rep[rep][1],
                                             "same_size_as_recorded": by_rep[rep][2]} for rep in n7}
    tiny = {}
    for r in jobs:                                       # the smallest non-empty input each tool was given
        if r["raw_bytes"] > 0 and (r["compressor"] not in tiny or r["raw_bytes"] < tiny[r["compressor"]]["input_bytes"]):
            tiny[r["compressor"]] = {"input_bytes": r["raw_bytes"], "output_bytes": r["bytes"]}
    out["smallest_input_and_its_output"] = tiny
    gaps7, gapz, gapgz = [], [], []
    for name, grid in out["compressed_bpm"].items():
        if data.TEST_DATE in name:                       # these three statistics describe the development days
            continue
        for v, g in grid.items():
            if len(g) == len(COMPRESSORS):               # cells where all six tools ran: how far are gzip and zstd from the best
                gapgz.append(min(g["gzip-9"], g["zstd-19"], g["zstd-22-long31"]) - min(g.values()))
            if v.split("/")[0] in ("csv", "packed", "columns") and "7z-ppmd-o32-2g" in g:
                gaps7.append(g["7z-ppmd-o32-2g"] - min(g.values()))
            if "zstd-19" in g and "zstd-22-long31" in g:
                gapz.append(g["zstd-19"] - g["zstd-22-long31"])
    if gaps7:
        out["ppmd_behind_best_on_csv_packed_raw_columns_bpm"] = {"min": min(gaps7), "max": max(gaps7)}
        out["zstd22_long31_gain_over_zstd19_bpm"] = {"min": min(gapz), "max": max(gapz), "median": float(np.median(gapz))}
        out["best_of_gzip_and_zstd_behind_best_tool_bpm"] = {"min": min(gapgz), "max": max(gapgz), "cells": len(gapgz),
                                                             "best_tools_seen": sorted({t for name in out["best_tool"] if data.TEST_DATE not in name
                                                                                        for t in out["best_tool"][name].values()})}
    R["baselines"] = out


# ----------------------------------------------------------------------------- items 3, 7

def pool(rows, cfg, rung, mask="all"):
    """(bits per group summed, message count) over symbol-days."""
    bits = np.sum([r["ladder"][cfg][str(rung)][mask] for r in rows], axis=0)
    return bits, sum(r["counts"][mask] for r in rows)


def ladder():
    dev = json.loads((HERE / "ladder_dev.json").read_text())
    rows = dev["rows"]
    test_path = HERE / "ladder_test.json"
    test_rows = json.loads(test_path.read_text())["rows"] if test_path.exists() else []
    scopes = {f"INTC {d}": [r for r in rows + test_rows if r["symbol"] == "INTC" and r["date"] == d] for d in data.DATES}
    scopes["panel 2019-12-30 (validation)"] = [r for r in rows if r["date"] == data.VAL_DATE]
    scopes["panel 2020-01-30 (test)"] = test_rows
    scopes = {k: v for k, v in scopes.items() if v}
    out = {"configs": dev["configs"], "scopes": {}}
    for name, rr in scopes.items():
        sc = {"messages": sum(r["n"] for r in rr), "rungs": {}, "plugin": {}, "time_parts": {}}
        for cfg in ("kt", "fast"):
            sc["rungs"][cfg] = {}
            for rung in range(5):
                bits, n = pool(rr, cfg, rung)
                rb, rn = pool(rr, cfg, rung, "rth")
                sc["rungs"][cfg][rung] = {"bpm": dict(zip(GROUPS, (bits / n).tolist())), "total": float(bits.sum() / n),
                                          "rth_total": float(rb.sum() / rn), "rth_bpm": dict(zip(GROUPS, (rb / rn).tolist()))}
                tp = {k: sum(r["ladder"][cfg][str(rung)]["time_parts"][k] for r in rr) / n for k in ("octave", "mantissa_adaptive", "mantissa_raw")}
                sc["time_parts"][f"{cfg}{rung}"] = tp
                if cfg == "kt":
                    pb = np.sum([r["ladder"]["kt"][str(rung)]["plugin"] for r in rr], axis=0) / n
                    sc["plugin"][rung] = {"bpm": dict(zip(GROUPS, pb.tolist())), "total": float(pb.sum())}
        # what each rung adds: bits gained per field group, total and regular session
        sc["gains"] = {cfg: {f"{k - 1} to {k}": {"total": sc["rungs"][cfg][k - 1]["total"] - sc["rungs"][cfg][k]["total"],
                                                 "rth_total": sc["rungs"][cfg][k - 1]["rth_total"] - sc["rungs"][cfg][k]["rth_total"],
                                                 "bpm": {g: sc["rungs"][cfg][k - 1]["bpm"][g] - sc["rungs"][cfg][k]["bpm"][g] for g in GROUPS}}
                             for k in range(1, 5)} for cfg in ("kt", "fast")}
        sc["plugin_gains"] = {f"{k - 1} to {k}": sc["plugin"][k - 1]["total"] - sc["plugin"][k]["total"] for k in range(1, 5)}
        # the best rung in detail
        b = {"real_bytes_B": sum(r["ladder4"]["B"]["bytes"] for r in rr), "real_bytes_A": sum(r["ladder4"]["A"]["bytes"] for r in rr),
             "ideal_bytes_B": sum(r["ladder4"]["B"]["ideal_bytes"] for r in rr),
             "all_decoded_exactly": all(r["ladder4"][t]["decoded_exactly"] for r in rr for t in "AB"),
             "cost_pass_identical": all(r["ladder4"]["B"]["same_as_cost_pass"] for r in rr)}
        n = sc["messages"]
        b["bpm_B"], b["bpm_A"] = 8 * b["real_bytes_B"] / n, 8 * b["real_bytes_A"] / n
        b["id_bpm"] = sum(r["ladder4"]["A"]["group_bits"][7] for r in rr) / n
        allb, _ = pool(rr, "fast", 4)
        b["by_class"] = {}
        for k in CLASSES:
            cb, cn = pool(rr, "fast", 4, f"class_{k}")
            b["by_class"][k] = {"messages": cn, "share_of_messages": cn / n, "bits_per_message_of_class": dict(zip(GROUPS, (cb / cn).tolist())),
                                "total": float(cb.sum() / cn), "share_of_bits": float(cb.sum() / allb.sum())}
        for mask in ("touch", "rth", "touch_rth"):
            mb, mn = pool(rr, "fast", 4, mask)
            b[mask] = {"messages": mn, "share_of_messages": mn / n, "bits_per_message": dict(zip(GROUPS, (mb / mn).tolist())),
                       "total": float(mb.sum() / mn), "share_of_bits": float(mb.sum() / allb.sum())}
        b["lossy"] = {lab: {"total": sum(sum(r["lossy"][lab]["all"]) for r in rr) / n,
                            "time": sum(r["lossy"][lab]["all"][0] for r in rr) / n,
                            "rth_total": sum(sum(r["lossy"][lab]["rth"]) for r in rr) / sum(r["counts"]["rth"] for r in rr)} for lab in ("1us", "1ms")}
        sc["ladder4"] = b
        out["scopes"][name] = sc
    out["per_symbol"] = {f"{r['symbol']} {r['date']}": {
        "messages": r["n"], "bpm_B": 8 * r["ladder4"]["B"]["bytes"] / r["n"], "bpm_A": 8 * r["ladder4"]["A"]["bytes"] / r["n"],
        "bytes_B": r["ladder4"]["B"]["bytes"], "bytes_A": r["ladder4"]["A"]["bytes"],
        "rung_totals_kt": [sum(r["ladder"]["kt"][str(k)]["all"]) / r["n"] for k in range(5)],
        "rung_totals_fast": [sum(r["ladder"]["fast"][str(k)]["all"]) / r["n"] for k in range(5)],
        "group_bpm": dict(zip(GROUPS, (np.array(r["ladder"]["fast"]["4"]["all"]) / r["n"]).tolist())),
        "rth_bpm": sum(r["ladder"]["fast"]["4"]["rth"]) / r["counts"]["rth"],
        "decoded_exactly": r["ladder4"]["B"]["decoded_exactly"] and r["ladder4"]["A"]["decoded_exactly"]} for r in rows + test_rows}
    over = [r["ladder4"][t]["bytes"] - 9 - r["ladder4"][t]["ideal_bytes"] for r in rows + test_rows for t in "AB"]
    out["ladder4_files"] = {"files": len(over), "header_bytes": 9, "file_minus_header_minus_ideal_bytes_min": min(over),
                            "file_minus_header_minus_ideal_bytes_max": max(over),
                            "all_decoded_exactly": all(r["ladder4"][t]["decoded_exactly"] for r in rows + test_rows for t in "AB")}
    rt_path = HERE / "rung_roundtrip_dev.json"
    if rt_path.exists():
        out["rung_roundtrip_dev"] = json.loads(rt_path.read_text())
    R["ladder"] = out

    for name in ("panel 2019-12-30 (validation)", "INTC 2019-12-30", "panel 2020-01-30 (test)", "INTC 2020-01-30"):
        if name not in out["scopes"]:
            continue
        sc = out["scopes"][name]
        for cfg, what in (("kt", "counts never forget (limit 0)"), ("fast", "counts halved above 64 observations (256 for type and time)")):
            rws = [[f"rung {k}", sc["rungs"][cfg][k]["total"]] + [sc["rungs"][cfg][k]["bpm"][g] for g in GROUPS[:-1]] + [sc["rungs"][cfg][k]["rth_total"]] for k in range(5)]
            rws += [[f"gain {k - 1} to {k}", sc["rungs"][cfg][k - 1]["total"] - sc["rungs"][cfg][k]["total"]]
                    + [sc["rungs"][cfg][k - 1]["bpm"][g] - sc["rungs"][cfg][k]["bpm"][g] for g in GROUPS[:-1]] + [sc["rungs"][cfg][k - 1]["rth_total"] - sc["rungs"][cfg][k]["rth_total"]] for k in range(1, 5)]
            if cfg == "kt":
                rws += [[f"plug-in entropy, rung {k} (NOT a codelength)", sc["plugin"][k]["total"]] + [sc["plugin"][k]["bpm"][g] for g in GROUPS[:-1]] + [""] for k in range(5)]
            table(f"T3. Entropy ladder, Track B, ideal codelength, cold, bpm: {name}; {what}", ["rung", "total"] + list(GROUPS[:-1]) + ["09:30-16:00 total"], rws)
    rws = []
    for name, sc in out["scopes"].items():
        b = sc["ladder4"]
        rws.append([name, sc["messages"], b["real_bytes_B"], b["bpm_B"], b["rth"]["total"], b["real_bytes_A"], b["bpm_A"], b["id_bpm"],
                    100 * b["rth"]["share_of_bits"], 100 * b["touch"]["share_of_messages"], 100 * b["touch"]["share_of_bits"], "yes" if b["all_decoded_exactly"] else "NO"])
    table("T7a. ladder4 (rung 4, fast counts): real compressed bytes, decoded exactly; cold", ["scope", "messages", "Track B bytes", "Track B bpm", "09:30-16:00 bpm (ideal)", "Track A bytes", "Track A bpm", "id bpm", "% of bits in 09:30-16:00", "% of messages moving the touch", "% of bits on them", "decoded exactly"], rws)
    for name, sc in out["scopes"].items():
        b = sc["ladder4"]
        rws = [["all", 100.0, sc["rungs"]["fast"][4]["total"]] + [sc["rungs"]["fast"][4]["bpm"][g] for g in GROUPS[:-1]] + [100.0]]
        rws += [[k, 100 * b["by_class"][k]["share_of_messages"], b["by_class"][k]["total"]] + [b["by_class"][k]["bits_per_message_of_class"][g] for g in GROUPS[:-1]] + [100 * b["by_class"][k]["share_of_bits"]] for k in CLASSES]
        rws += [[lab, 100 * b[m]["share_of_messages"], b[m]["total"]] + [b[m]["bits_per_message"][g] for g in GROUPS[:-1]] + [100 * b[m]["share_of_bits"]]
                for lab, m in (("moves the best bid or ask", "touch"), ("09:30-16:00", "rth"))]
        table(f"T7b. ladder4 by event class, bits per message OF THAT CLASS, Track B: {name}", ["messages", "% of messages", "total"] + list(GROUPS[:-1]) + ["% of all bits"], rws)
    table("T4h. LOSSY: the same model (rung 4, fast counts) on timestamps truncated to 1 microsecond and 1 millisecond; ideal codelength, cold, bpm",
          ["scope", "total at 1 ns (lossless)", "time", "total at 1 us", "time", "total at 1 ms", "time", "09:30-16:00 total at 1 us", "at 1 ms"],
          [[name, sc["rungs"]["fast"][4]["total"], sc["rungs"]["fast"][4]["bpm"]["time"], sc["ladder4"]["lossy"]["1us"]["total"], sc["ladder4"]["lossy"]["1us"]["time"],
            sc["ladder4"]["lossy"]["1ms"]["total"], sc["ladder4"]["lossy"]["1ms"]["time"], sc["ladder4"]["lossy"]["1us"]["rth_total"], sc["ladder4"]["lossy"]["1ms"]["rth_total"]]
           for name, sc in out["scopes"].items()],
          "NOT lossless: the decoder would get every timestamp rounded down to the unit; everything else (and the order of the messages) is exact. No file was written for these rows.")
    for date in (data.VAL_DATE, data.TEST_DATE):
        ps = [(k.split()[0], v) for k, v in out["per_symbol"].items() if k.endswith(date)]
        if len(ps) == 24:
            table(f"T7c. ladder4 per symbol, {date}", ["symbol", "messages", "Track B bpm", "Track A bpm", "09:30-16:00 bpm"] + list(GROUPS[:-1]) + ["rung 0 (fast)"],
                  [[s, v["messages"], v["bpm_B"], v["bpm_A"], v["rth_bpm"]] + [v["group_bpm"][g] for g in GROUPS[:-1]] + [v["rung_totals_fast"][0]] for s, v in ps])


def tuning():
    """The sweep of the forgetting limits on train days (tune_limits.py)."""
    t_path = HERE / "tuning_train.json"
    if not t_path.exists():
        return
    T = json.loads(t_path.read_text())
    R["tuning"] = {"limit_sweep_train": T}
    table(f"T3b. Choosing the forgetting limits: rung 4, Track B, ideal codelength, cold, pooled over six TRAIN symbol-days ({T['messages']:,} messages)",
          ["limit (side, price, size, ref, misc)", "limit (type, time)", "total"] + list(GROUPS[:-1]),
          [[v["limit"], v["limit_type_and_time"], v["total"]] + [v["bpm"][g] for g in GROUPS[:-1]] for v in T["pooled"].values()],
          "0 = never forget. Symbol-days: " + ", ".join(f"{s} {d}" for s, d in T["symbol_days"]) + ". The ladder uses (64, 256).")


# ----------------------------------------------------------------------------- the reference rows

def summary():
    """One table per scope: every reference row of this experiment, largest first."""
    B, L = R["baselines"], R["ladder"]["scopes"]
    toy = {}
    f_path = ROOT / "experiments/00_foundation/results.json"
    if f_path.exists():
        toy = {(r["symbol"], r["date"]): r["toy"]["bytes"] for r in json.loads(f_path.read_text())["symbol_days"] if r.get("toy")}
    label = {"csv/together": "CSV", "packed/together": "packed rows", "columns/together": "raw columns, one file",
             "columns/separate": "raw columns, a file each", "delta/together": "delta columns, one file",
             "delta/separate": "delta columns, a file each", "canonB/together": "canonical columns, one file",
             "canonB/separate": "canonical columns, a file each"}
    out = {}
    for name, sc in L.items():
        if name not in B["reference"]:
            continue
        ref, n = B["reference"][name], sc["messages"]
        rows = [["native ITCH messages", "reference, uncompressed", "", ref["native_bpm"]],
                ["the fields the benchmark codes, native widths", "reference, uncompressed", "", ref["coded_field_bpm"]],
                ["packed 43-byte records", "reference, uncompressed", "", ref["packed_bpm"]], ["CSV", "reference, uncompressed", "", ref["csv_bpm"]],
                ["canonical columns in minimal-width integers", "reference, uncompressed", ref["canonB_bpm"], ref["canonA_bpm"]]]
        if name in B["compressed_bpm"]:
            g, tool = B["compressed_bpm"][name], B["best_tool"][name]
            for v in label:
                need = [v, v.replace("canonB", "canonA")] if v.startswith("canonB") else [v]
                if not all(x in g and "xz-9e" in g[x] and "7z-ppmd-o32-2g" in g[x] for x in need):
                    continue                              # xz or 7z PPMd has not finished every symbol-day of this scope
                if v.startswith("canonB"):
                    va = v.replace("canonB", "canonA")
                    rows.append([f"best general-purpose tool on {label[v]} ({tool[v]}; with ids {tool[va]})", "real bytes, tool round trip", g[v][tool[v]], g[va][tool[va]]])
                else:
                    rows.append([f"best general-purpose tool on {label[v]} ({tool[v]})", "real bytes, tool round trip", "", g[v][tool[v]]])
        sds = [(s, data.VAL_DATE) for s in data.PANEL] if name.startswith("panel 2019-12-30") else ([("INTC", data.VAL_DATE)] if name == f"INTC {data.VAL_DATE}" else [])
        if sds and all(sd in toy for sd in sds):
            rows.append(["toy codec of the foundation (lobzip/toycodec.py)", "real bytes, decoded exactly, cold", 8 * sum(toy[sd] for sd in sds) / n, ""])
        idb = sc["ladder4"]["id_bpm"]
        rows += [[f"ladder rung {k}, fast counts", "ideal codelength, cold", sc["rungs"]["fast"][k]["total"], sc["rungs"]["fast"][k]["total"] + idb] for k in range(4)]
        rows.append(["ladder rung 4, fast counts = ladder4", "real bytes, decoded exactly, cold", sc["ladder4"]["bpm_B"], sc["ladder4"]["bpm_A"]])
        out[name] = [{"row": r[0], "accounting": r[1], "track_B_bpm": r[2], "track_A_bpm": r[3]} for r in rows]
        table(f"T0. All reference rows, bits per message: {name}", ["what", "accounting", "Track B", "Track A"], rows,
              "A row that stores the real order ids (native, packed, CSV, raw and delta columns) is a Track A size and has no Track B entry. "
              "Track A of ladder rungs 0 to 3 = the rung plus the id bits of the rung-4 id model (the id model does not depend on the rung). "
              "Tool round trip = the tool's own decompressor returned the input bytes (gzip, bzip2, zstd, xz), or 7z re-read its archive; "
              "for the canonical columns the bytes were also turned back into the stream.")
    R["summary"] = out


# ----------------------------------------------------------------------------- item 4

def time_field():
    A = json.loads((HERE / "analysis_dev.json").read_text())
    rows = [r for r in A["rows"] if r["date"] == data.VAL_DATE]
    N = sum(r["time"]["n"] for r in rows)
    T = np.load(ROOT / "data/budget/analysis_tables.npz")
    out = {"per_symbol": {}, "panel_val": {}}
    w = lambda key: sum(r["time"][key] * r["time"]["n"] for r in rows) / N
    L = R["ladder"]["scopes"]["panel 2019-12-30 (validation)"]
    pv = {k: w(k) for k in ("zero_gap_share", "mantissa_bits_per_msg", "bits_below_2p10_per_msg", "bits_below_2p20_per_msg",
                            "poisson_bits", "poisson_bits_minute_rate", "mean_octave_given_positive")}
    pv["poisson_bits_rth"] = sum(r["time"]["rth"]["poisson_bits"] * r["time"]["rth"]["n"] for r in rows) / sum(r["time"]["rth"]["n"] for r in rows)
    pv["ladder_time_bits_by_rung_kt"] = [L["rungs"]["kt"][k]["bpm"]["time"] for k in range(5)]
    pv["ladder_time_bits_by_rung_fast"] = [L["rungs"]["fast"][k]["bpm"]["time"] for k in range(5)]
    pv["time_parts"] = L["time_parts"]
    hist = np.sum([r["time"]["octave_hist"] for r in rows], axis=0)
    pv["octave_hist"] = hist.tolist()
    adaptive_bits = float(sum(hist[k + 1] * min(k, 8) for k in range(48)) / N)        # mantissa bits that get a cell
    pv["mantissa_bits_coded_adaptively_per_msg"] = adaptive_bits
    pv["mantissa_adaptive_saving_bpm"] = adaptive_bits - L["time_parts"]["fast4"]["mantissa_adaptive"]
    # mantissa bits lying more than m places below the leading bit (m = 8: the ones the ladder sends raw)
    pv["mantissa_bits_below_the_top_m"] = {str(m): float(sum(hist[k + 1] * max(k - m, 0) for k in range(48)) / N) for m in (0, 3, 8, 12, 16)}
    # the gap that follows a message which moved the touch, against every other gap, in bands
    gh = T["panel_val__gap_hist"].astype(np.float64)               # (other / after, quarter octaves; index 0 = zero gap)
    bands = (("zero", 0, 1), ("under 2^10 ns (1 us)", 1, 41), ("2^10 to 2^14 (16 us)", 41, 57), ("2^14 to 2^17 (131 us)", 57, 69),
             ("2^17 to 2^20 (1 ms)", 69, 81), ("2^20 to 2^24 (17 ms)", 81, 97), ("2^24 to 2^30 (1.07 s)", 97, 121), ("2^30 and more", 121, 200))
    pv["gap_bands_after_touch_change"] = {lab: {"share_after": float(gh[1, a:b].sum() / gh[1].sum()), "share_other": float(gh[0, a:b].sum() / gh[0].sum())} for lab, a, b in bands}
    x_path = HERE / "time_extra_dev.json"
    if x_path.exists():
        X = json.loads(x_path.read_text())
        xr = [r for r in X["rows"] if r["date"] == data.VAL_DATE]
        split = {}
        for c in xr[0]["split"]:
            split[c] = {"plugin_NOT_a_codelength": {"flag": sum(r["split"][c]["plugin_flag_bits"] for r in xr) / N, "octave": sum(r["split"][c]["plugin_octave_bits"] for r in xr) / N}}
            for cfg in ("kt", "fast"):
                split[c][cfg] = {k[:-5]: sum(r["split"][c][cfg][k] for r in xr) / N for k in ("flag_bits", "octave_bits", "joint_bits")}
        pv["flag_octave_split"] = split
        sh = [r["short"] for r in xr]
        fine = np.array(X["panel_val_fine_gap_hist_1ns"])
        gaps = sum(x["gaps"] for x in sh)
        pairs = np.sum([x["zero_gap_pairs"] for x in sh], axis=0).reshape(7, 7)
        digits = {k: np.sum([x[k] for x in sh], axis=0) for k in ("last_digit_below_1us", "last_digit_all_positive")}
        pv["short_gaps"] = {"gaps": gaps, "zero": sum(x["zero"] for x in sh), "positive_below_128ns": sum(x["below_128ns"] for x in sh),
                            "positive_below_1us": sum(x["below_1us"] for x in sh),
                            "min_positive_ns_by_symbol": {r["symbol"]: r["short"]["min_positive_ns"] for r in xr},
                            "hist_50ns_bins_to_2500": [int(fine[a:a + 50].sum()) for a in range(0, 2500, 50)],
                            "most_common_exact_gaps_ns": [[int(i), int(fine[i])] for i in np.argsort(-fine[1:])[:10] + 1],
                            "zero_gap_pairs_prev_type_by_type": pairs.tolist(),
                            "zero_gap_share_E_after_E": float(pairs[4, 4] / pairs.sum()), "zero_gap_share_add_after_add": float(pairs[:2, :2].sum() / pairs.sum()),
                            **{k: (v / v.sum()).tolist() for k, v in digits.items()},
                            **{k + "_deficit_bits": float(entropy_deficit(v)[1] / v.sum()) for k, v in digits.items()}}
    for name in ("kt", "fast"):
        pv[f"lifetime_{name}"] = {k: sum(r["time"]["lifetime"][name][k] for r in rows) / N for k in ("saved_bits_flag", "saved_bits_mixture", "saved_bits_if_choice_were_free")}
        pv[f"lifetime_{name}"]["share_of_refs_cheaper_by_lifetime"] = float(np.mean([r["time"]["lifetime"][name]["share_using_lifetime"] for r in rows]))
    at = [r["time"]["gap_after_touch_change"] for r in rows]
    na = sum(a["n_after"] for a in at)
    pv["after_touch_change"] = {"messages_after": na, "share": na / N,
                                "time_bits_after": sum(a["time_bits_after"] * a["n_after"] for a in at) / na,
                                "time_bits_other": sum(a["time_bits_other"] * (r["time"]["n"] - a["n_after"]) for a, r in zip(at, rows)) / (N - na),
                                "zero_share_after": sum(a["zero_share_after"] * a["n_after"] for a in at) / na,
                                "median_gap_ns_after_median_over_symbols": float(np.median([a["median_gap_ns_after"] for a in at])),
                                "median_gap_ns_other_median_over_symbols": float(np.median([a["median_gap_ns_other"] for a in at]))}
    for lab, d in L["ladder4"]["lossy"].items():
        pv[f"LOSSY_{lab}"] = d
    out["panel_val"] = pv

    # ---- is the mantissa uniform? (pooled over the 24 symbols of the validation day)
    def tests(label):
        bits, top6 = T[f"{label}__bits"], T[f"{label}__top6"]
        res = {"from_top": [], "absolute": [], "by_octave": []}
        for j in range(16):                                # j-th mantissa bit below the leading one
            cells = np.array([bits[:, k, k - 1 - j, :] for k in range(j + 1, 48)])       # (octave, type, 2)
            n_m, d_m = entropy_deficit(cells.sum(1))
            n_t, d_t = entropy_deficit(cells)
            row = {"bit": j, "n": float(n_m.sum()), "deficit_millibits": 1000 * d_m.sum() / n_m.sum(),
                   "p_value": float(chi2.sf(2 * LN2 * d_m.sum(), (n_m > 0).sum())),
                   "deficit_given_type_millibits": 1000 * d_t.sum() / n_m.sum(),
                   "p_value_given_type": float(chi2.sf(2 * LN2 * d_t.sum(), (n_t > 0).sum())),
                   "bits_per_message_saved_at_most": float(d_t.sum() / N)}
            if j < 6:                                      # given the higher mantissa bits, octaves with 6+ mantissa bits
                h = top6[:, 6:, :].sum(0)                  # (octave, 64)
                pref = h.reshape(h.shape[0], 1 << j, 2, 1 << (5 - j)).sum(-1)             # (octave, prefix, bit j)
                n_h, d_h = entropy_deficit(pref)
                row["deficit_given_higher_bits_millibits"] = 1000 * d_h.sum() / n_h.sum()
                row["p_value_given_higher_bits"] = float(chi2.sf(2 * LN2 * d_h.sum(), (n_h > 0).sum()))
            res["from_top"].append(row)
        for p in range(24):                                # the bit worth 2^p ns, where it is at least 12 bits below the leading one
            cells = bits[:, p + 13:, p, :].sum(0)
            n_m, d_m = entropy_deficit(cells)
            res["absolute"].append({"bit_value_ns": 2 ** p, "n": float(n_m.sum()), "deficit_millibits": 1000 * d_m.sum() / max(n_m.sum(), 1),
                                    "p_value": float(chi2.sf(2 * LN2 * d_m.sum(), (n_m > 0).sum()))})
        for k in range(4, 40):
            c = bits[:, k, :, :].sum(0)
            n_k = c[k - 1].sum() if k >= 1 else 0
            if n_k > 0:
                tops = [float(1000 * entropy_deficit(c[k - 1 - j])[1] / n_k) for j in range(min(k, 6))]
                res["by_octave"].append({"octave": k, "n": int(n_k), "share": float(n_k / N), "top_bit_deficits_millibits": tops})
        flat = [r["bit"] for r in res["from_top"] if r["p_value_given_type"] < 0.01]
        res["last_bit_distinguishable_from_fair_given_type"] = max(flat) if flat else -1
        res["upper_bound_saving_bits_per_message_plugin"] = float(sum(r["bits_per_message_saved_at_most"] for r in res["from_top"]))
        mods = {}
        for key in ("ns_in_us", "us_in_ms", "ms_in_s"):
            h = T[f"{label}__{key}"].astype(np.float64)
            n_h, d_h = entropy_deficit(h)
            mods[key] = {"n": float(n_h), "deficit_bits_per_timestamp": float(d_h / n_h), "p_value": float(chi2.sf(2 * LN2 * d_h, 999)),
                         "expected_deficit_if_uniform": 999 / (2 * LN2 * float(n_h)),
                         "max_bin_over_mean": float(h.max() / h.mean()), "argmax": int(h.argmax()), "min_bin_over_mean": float(h.min() / h.mean()),
                         "top_bins_and_ratio_to_mean": [[int(i), float(h[i] / h.mean())] for i in np.argsort(-h)[:8]],
                         "hundred_bin_blocks_ratio_to_mean": (h.reshape(10, 100).sum(1) / (100 * h.mean())).tolist(),
                         "last_decimal_digit_shares": (h.reshape(100, 10).sum(0) / h.sum()).tolist()}
        res["timestamp_remainders"] = mods
        return res

    # the histograms themselves (the npz they come from is under data/, which is not versioned)
    out["histograms_panel_val"] = {
        "timestamp_ns_within_the_microsecond": T["panel_val__ns_in_us"].tolist(), "timestamp_us_within_the_millisecond": T["panel_val__us_in_ms"].tolist(),
        "timestamp_ms_within_the_second": T["panel_val__ms_in_s"].tolist(),
        "gap_quarter_octaves_note": "index 0 = zero gap, index q = 1 + floor(4 log2(gap in ns)); row 0 = gaps after a message that did not move the touch, row 1 = after one that did",
        "gap_quarter_octaves": T["panel_val__gap_hist"].tolist(),
        "delete_lifetime_quarter_octaves": T["panel_val__life_hist"].tolist()}
    out["mantissa_tests_panel_val"] = tests("panel_val")
    out["mantissa_tests_INTC_val"] = tests("INTC_val")
    out["mantissa_tests_INTC_train"] = tests("INTC_train")
    for r in rows + [r for r in A["rows"] if r["date"] != data.VAL_DATE]:
        t = r["time"]
        ps = R["ladder"]["per_symbol"][f"{r['symbol']} {r['date']}"]
        out["per_symbol"][r["symbol"] if r["date"] == data.VAL_DATE else f"{r['symbol']} {r['date']}"] = {"mean_gap_ms": t["mean_gap_ns"] / 1e6, "poisson_bits": t["poisson_bits"],
                                          "poisson_bits_rth": t["rth"]["poisson_bits"], "poisson_bits_minute_rate": t["poisson_bits_minute_rate"],
                                          "ladder4_time_bits": ps["group_bpm"]["time"], "mantissa_bits": t["mantissa_bits_per_msg"],
                                          "bits_below_2p10": t["bits_below_2p10_per_msg"], "zero_gap_share": t["zero_gap_share"],
                                          "top_delete_lifetimes_us": t["lifetime"]["top_delete_lifetimes_us"][:5]}
    R["time"] = out

    mt = out["mantissa_tests_panel_val"]
    table("T4a. Is the mantissa of the gap uniform? Panel, validation day. Bit 0 is the first bit below the leading one",
          ["mantissa bit", "gaps that have it", "deficit, millibits", "p", "deficit given type", "p", "deficit given higher bits", "p"],
          [[r["bit"], int(r["n"]), r["deficit_millibits"], f"{r['p_value']:.2g}", r["deficit_given_type_millibits"], f"{r['p_value_given_type']:.2g}",
            r.get("deficit_given_higher_bits_millibits", ""), f"{r['p_value_given_higher_bits']:.2g}" if "p_value_given_higher_bits" in r else ""] for r in mt["from_top"]],
          "deficit = 1 - (plug-in entropy of the bit), pooled over octaves (and over types or prefixes where conditioned), in thousandths of a bit; p = G-test against a fair coin. Plug-in, in-sample: an upper bound on what a model with that context could save.")
    table("T4b. Low bits by absolute position: the bit worth 2^p ns, in gaps where it lies at least 12 bits below the leading bit; panel, validation day", ["bit value, ns", "gaps", "deficit, millibits", "p"],
          [[r["bit_value_ns"], int(r["n"]), r["deficit_millibits"], f"{r['p_value']:.2g}"] for r in mt["absolute"]])
    tp, fo = pv["time_parts"], pv.get("flag_octave_split")
    table("T4e. Where the time bits are: panel, validation day, bpm (ideal codelength, cold)",
          ["rung, counts", "time total", "octave symbol (0 = zero gap)", "mantissa bits with a cell", "raw mantissa bits (1 bit each)", "% octave", "% adaptive mantissa", "% raw"],
          [[f"rung {k}, {cfg}", sum(tp[f"{cfg}{k}"].values()), tp[f"{cfg}{k}"]["octave"], tp[f"{cfg}{k}"]["mantissa_adaptive"], tp[f"{cfg}{k}"]["mantissa_raw"]]
           + [100 * tp[f"{cfg}{k}"][x] / sum(tp[f"{cfg}{k}"].values()) for x in ("octave", "mantissa_adaptive", "mantissa_raw")] for cfg in ("kt", "fast") for k in range(5)],
          f"A gap has {pv['mantissa_bits_per_msg']:.3f} mantissa bits per message on average; {pv['mantissa_bits_coded_adaptively_per_msg']:.3f} of them (the top 8 of each gap) get an adaptive cell and cost "
          f"{tp['fast4']['mantissa_adaptive']:.3f}, a saving of {pv['mantissa_adaptive_saving_bpm']:.3f}; the other {tp['fast4']['mantissa_raw']:.3f} are sent raw.")
    if fo:
        table("T4e2. The zero-gap flag and the octave as two separate decisions: panel, validation day, bpm (prequential, run_time_extra.py)",
              ["context", "counts", "zero-gap flag", "octave of a positive gap", "sum", "one tree over both (the ladder's layout)"],
              [[c, cfg, fo[c][cfg]["flag"], fo[c][cfg]["octave"], fo[c][cfg]["flag"] + fo[c][cfg]["octave"], fo[c][cfg]["joint"]] for c in fo for cfg in ("kt", "fast")]
              + [[c, "plug-in entropy (NOT a codelength)", fo[c]["plugin_NOT_a_codelength"]["flag"], fo[c]["plugin_NOT_a_codelength"]["octave"],
                  fo[c]["plugin_NOT_a_codelength"]["flag"] + fo[c]["plugin_NOT_a_codelength"]["octave"], ""] for c in fo],
              "fast = counts halved above 256 observations, the ladder's setting for time. The gap is coded after the type.")
    table("T4f. The top mantissa bits octave by octave: deficit from a fair coin in millibits (plug-in, no context); panel, validation day",
          ["octave k (gap in [2^k, 2^(k+1)) ns)", "gaps", "% of messages", "bit 0", "bit 1", "bit 2", "bit 3", "bit 4", "bit 5"],
          [[r["octave"], r["n"], 100 * r["share"]] + r["top_bit_deficits_millibits"] + [""] * (6 - len(r["top_bit_deficits_millibits"])) for r in mt["by_octave"] if r["n"] >= 1000])
    gb = pv["gap_bands_after_touch_change"]
    atc = pv["after_touch_change"]
    table("T4g. The gap after a message that moved the best bid or ask, against all other gaps: panel, validation day", ["gap", "% of gaps after a touch change", "% of other gaps"],
          [[lab, 100 * v["share_after"], 100 * v["share_other"]] for lab, v in gb.items()],
          f"{atc['messages_after']:,} gaps follow a touch change ({100 * atc['share']:.2f} % of messages). ladder4 spends {atc['time_bits_after']:.3f} time bits on them and {atc['time_bits_other']:.3f} on the others. "
          f"Median gap (median over the 24 symbols): {atc['median_gap_ns_after_median_over_symbols'] / 1000:.1f} us after a touch change, {atc['median_gap_ns_other_median_over_symbols'] / 1000:.1f} us otherwise.")
    table("T4i. Coding the order's lifetime instead of the gap for D, X, E, C, U: bpm saved against ladder4's time bits; panel, validation day",
          ["counts", "flag picks the cheaper expert (causal)", "mixture of the two experts (causal)", "oracle choice with a free flag (NOT a codelength)", "% of references where the lifetime code is cheaper"],
          [[cfg, pv[f"lifetime_{cfg}"]["saved_bits_flag"], pv[f"lifetime_{cfg}"]["saved_bits_mixture"], pv[f"lifetime_{cfg}"]["saved_bits_if_choice_were_free"],
            100 * pv[f"lifetime_{cfg}"]["share_of_refs_cheaper_by_lifetime"]] for cfg in ("kt", "fast")],
          "Negative = costs more than it saves. The last column is the unweighted mean over the 24 symbols.")
    if "short_gaps" in pv:
        sg = pv["short_gaps"]
        table("T4j. The shortest gaps, counted at 1 ns: panel, validation day", ["gap, ns", "gaps"],
              [["0", sg["zero"]]] + [[f"{max(a, 1)} to {a + 49}", sg["hist_50ns_bins_to_2500"][a // 50] - (sg["zero"] if a == 0 else 0)] for a in range(0, 2500, 50)],
              f"{sg['gaps']:,} gaps. Positive gaps under 128 ns: {sg['positive_below_128ns']}; smallest positive gap per symbol {min(sg['min_positive_ns_by_symbol'].values())} to {max(sg['min_positive_ns_by_symbol'].values())} ns. "
              f"Zero gaps: {100 * sg['zero_gap_share_E_after_E']:.1f} % are an E after an E, {100 * sg['zero_gap_share_add_after_add']:.1f} % an add after an add. "
              f"Last decimal digit of a positive gap is 0 in {100 * sg['last_digit_all_positive'][0]:.2f} % of gaps ({100 * sg['last_digit_below_1us'][0]:.2f} % of those under 1 us): "
              f"worth {sg['last_digit_all_positive_deficit_bits']:.5f} bits per gap (plug-in).")
    table("T4c. Where inside the microsecond, millisecond and second do timestamps fall? 1000 bins each", ["scope", "remainder", "timestamps", "deficit, bits per timestamp", "expected if uniform", "p", "largest bin / mean", "which bin", "smallest bin / mean"],
          [[lab, key, int(m["n"]), f"{m['deficit_bits_per_timestamp']:.5f}", f"{m['expected_deficit_if_uniform']:.5f}", f"{m['p_value']:.2g}", m["max_bin_over_mean"], m["argmax"], m["min_bin_over_mean"]]
           for lab in ("panel_val", "INTC_val", "INTC_train") for key, m in out[f"mantissa_tests_{lab}"]["timestamp_remainders"].items()],
          "deficit = log2(1000) minus the plug-in entropy of the 1000-bin histogram: what a code fitted to the histogram would save per timestamp (in-sample, so an upper bound).")
    table("T4d. Time per symbol, validation day (and INTC on the three train days)", ["symbol", "mean gap, ms", "Poisson bits", "Poisson, 09:30-16:00", "Poisson, minute rates", "ladder4 time bits", "mantissa bits", "of which below 2^10 ns", "zero gaps %"],
          [[s, v["mean_gap_ms"], v["poisson_bits"], v["poisson_bits_rth"], v["poisson_bits_minute_rate"], v["ladder4_time_bits"], v["mantissa_bits"], v["bits_below_2p10"], 100 * v["zero_gap_share"]] for s, v in out["per_symbol"].items()],
          "Poisson bits = log2(e x mean gap / 1 ns), a formula, not a codelength. 'minute rates' uses each minute's own message count (in-sample).")


# ----------------------------------------------------------------------------- items 5, 6

def which_order_and_ids():
    A = json.loads((HERE / "analysis_dev.json").read_text())
    rows = [r for r in A["rows"] if r["date"] == data.VAL_DATE]
    N = sum(r["time"]["n"] for r in rows)
    nt = np.sum([r["which_order"]["n_by_type"] for r in rows], axis=0)
    out = {"refs": int(nt.sum()), "refs_by_type": dict(zip("DXECU", nt.tolist())), "refs_per_message": float(nt.sum() / N), "schemes": {}}
    for k in ("share_alone_in_queue", "share_last", "share_first", "share_newest_on_side", "share_newest_in_book"):
        out[k] = sum(r["which_order"][k] * r["which_order"]["n_refs"] for r in rows) / nt.sum()
    names = [s for s in rows[0]["which_order"]["schemes"]["kt"] if s not in ("parts", "two_ended_plus_context")]
    for cfg in ("kt", "fast"):
        sch = {}
        for s in names:
            v = np.sum([r["which_order"]["schemes"][cfg][s] for r in rows], axis=0)
            sch[s] = {"bits_per_ref": float(v.sum() / nt.sum()), "by_type": dict(zip("DXECU", (v / nt).tolist())), "bpm": float(v.sum() / N)}
        best = np.min([[sch[s]["by_type"][t] for t in "DXECU"] for s in names], axis=0)
        which = [names[int(np.argmin([sch[s]["by_type"][t] for s in names]))] for t in "DXECU"]
        sch["best_per_type"] = {"bits_per_ref": float((best * nt).sum() / nt.sum()), "by_type": dict(zip("DXECU", best.tolist())), "scheme": dict(zip("DXECU", which)),
                                "bpm": float((best * nt).sum() / N)}
        ctx = {}
        for cname in rows[0]["which_order"]["schemes"][cfg]["two_ended_plus_context"]:
            v = np.sum([r["which_order"]["schemes"][cfg]["two_ended_plus_context"][cname] for r in rows], axis=0)
            ctx[cname] = {"bits_per_ref": float(v.sum() / nt.sum()), "by_type": dict(zip("DXECU", (v / nt).tolist()))}
        parts = {p: float(np.sum([r["which_order"]["schemes"][cfg]["parts"][p] for r in rows]) / nt.sum()) for p in ("side", "level")}
        out["schemes"][cfg] = {"schemes": sch, "two_ended_plus_context": ctx, "parts_bits_per_ref": parts}
    out["plugin_bits_per_ref"] = {k: sum(r["which_order"]["plugin"][k] for r in rows) / nt.sum() for k in rows[0]["which_order"]["plugin"]}
    out["ladder4_ref_bits_per_ref"] = sum(r["ladder4_ref_bits"] for r in rows) / nt.sum()
    L = R["ladder"]["scopes"]["panel 2019-12-30 (validation)"]
    out["ladder_ref_bits_per_ref_by_rung"] = {cfg: [L["rungs"][cfg][k]["bpm"]["ref"] / out["refs_per_message"] for k in range(5)] for cfg in ("kt", "fast")}
    R["which_order"] = out
    for cfg in ("kt", "fast"):
        sch = out["schemes"][cfg]["schemes"]
        rws = [[s, sch[s]["bits_per_ref"]] + [sch[s]["by_type"][t] for t in "DXECU"] + [sch[s]["bpm"]] for s in sch]
        rws += [[f"two-ended + {c}", v["bits_per_ref"]] + [v["by_type"][t] for t in "DXECU"] + [""] for c, v in out["schemes"][cfg]["two_ended_plus_context"].items() if c != "none"]
        rws += [[f"ladder rung {k} (ref group)", out["ladder_ref_bits_per_ref_by_rung"][cfg][k]] + [""] * 6 for k in range(5)]
        table(f"T5. Ways to say WHICH order: bits per reference message, panel, validation day, {cfg} counts", ["scheme", "all", "D", "X", "E", "C", "U", "bpm"], rws,
              "Every scheme includes the side unless it says otherwise (age_rank_all needs none). Context of the plain schemes: the message type (and the level bucket for ranks).")

    ids = {"per_symbol": {}, "panel_val": {}}
    nn = sum(r["ids"]["n_new"] for r in rows)
    for cfg in ("kt", "fast"):
        ids["panel_val"][cfg] = {m: {"bits_per_new_id": sum(r["ids"]["models"][cfg][m] for r in rows) / nn, "bpm": sum(r["ids"]["models"][cfg][m] for r in rows) / N}
                                 for m in rows[0]["ids"]["models"][cfg]}
    ids["panel_val"].update({"new_ids": nn, "new_ids_per_message": nn / N, "late_share": sum(r["ids"]["late"] for r in rows) / nn,
                             "late": sum(r["ids"]["late"] for r in rows), "irregular": sum(r["ids"]["other"] for r in rows),
                             "bits_per_late_id_fast": sum(r["ids"]["models"]["fast"]["late_ids_bits"] for r in rows) / max(1, sum(r["ids"]["late"] for r in rows))})
    for r in rows:
        i = r["ids"]
        ids["per_symbol"][r["symbol"]] = {"new_ids": i["n_new"], "late_share": i["late"] / i["n_new"], "step_is_4_share": i["step_is_4_share"], "max_id_bits": i["max_id_bits"],
                                          **{m: i["models"]["fast"][m] / i["n_new"] for m in i["models"]["fast"] if m != "late_ids_bits"},
                                          "bpm_step4_elapsed_time": i["models"]["fast"]["step4_elapsed_time"] / i["n_messages"]}
    R["ids"] = ids
    models = [m for m in rows[0]["ids"]["models"]["fast"] if m != "late_ids_bits"]
    table("T6. New order ids (Track A), bits per new id, fast counts, validation day", ["symbol", "new ids", "late %", "step = 4 %"] + models + ["bpm (elapsed-time model)"],
          [[s, v["new_ids"], 100 * v["late_share"], 100 * v["step_is_4_share"]] + [v[m] for m in models] + [v["bpm_step4_elapsed_time"]] for s, v in ids["per_symbol"].items()]
          + [["panel", nn, 100 * ids["panel_val"]["late_share"], ""] + [ids["panel_val"]["fast"][m]["bits_per_new_id"] for m in models] + [ids["panel_val"]["fast"]["step4_elapsed_time"]["bpm"]]]
          + [["panel, kt counts", nn, "", ""] + [ids["panel_val"]["kt"][m]["bits_per_new_id"] for m in models] + [ids["panel_val"]["kt"]["step4_elapsed_time"]["bpm"]]])


def derived():
    """Differences and shares the README quotes, so that every number in it is in results.json."""
    out = {}
    for name, sc in R["ladder"]["scopes"].items():
        f4, k4 = sc["rungs"]["fast"][4], sc["rungs"]["kt"][4]
        d = {"time_share_of_bits_pct": 100 * f4["bpm"]["time"] / f4["total"], "bits_outside_time": f4["total"] - f4["bpm"]["time"],
             "gain_of_forgetting_rung4": k4["total"] - f4["total"], "plugin_gap_rung4_kt": k4["total"] - sc["plugin"][4]["total"],
             "plugin_gap_rung0_kt": sc["rungs"]["kt"][0]["total"] - sc["plugin"][0]["total"],
             "rung0_to_rung4_fast": sc["rungs"]["fast"][0]["total"] - f4["total"], "rung0_to_rung4_kt": sc["rungs"]["kt"][0]["total"] - k4["total"],
             "rung0_to_rung4_fast_outside_time": (sc["rungs"]["fast"][0]["total"] - sc["rungs"]["fast"][0]["bpm"]["time"]) - (f4["total"] - f4["bpm"]["time"]),
             "lossy_1us_bits_dropped": f4["total"] - sc["ladder4"]["lossy"]["1us"]["total"], "lossy_1ms_bits_dropped": f4["total"] - sc["ladder4"]["lossy"]["1ms"]["total"],
             "file_minus_ideal_bytes_B": sc["ladder4"]["real_bytes_B"] - sc["ladder4"]["ideal_bytes_B"]}
        g = R["baselines"]["compressed_bpm"].get(name)
        winners = lambda v: g is not None and v in g and "xz-9e" in g[v] and "7z-ppmd-o32-2g" in g[v]
        if g and all(winners(v) for v in ("canonB/together", "canonB/separate", "canonA/together", "canonA/separate")):
            cb = min(min(g["canonB/together"].values()), min(g["canonB/separate"].values()))
            ca = min(min(g["canonA/together"].values()), min(g["canonA/separate"].values()))
            d.update({"best_tool_canonical_B": cb, "best_tool_canonical_A": ca, "dropping_the_ids": ca - cb,
                      "ladder4_below_best_tool_B": cb - sc["ladder4"]["bpm_B"], "ladder4_below_best_tool_A": ca - sc["ladder4"]["bpm_A"],
                      "rung0_below_best_tool_B": cb - sc["rungs"]["fast"][0]["total"]})
        xz = R["baselines"]["per_group_bpm"].get(name, {}).get("canonB", {}).get("xz-9e")
        if xz:                                            # where xz on the canonical columns loses to ladder4, group by group
            d["xz_minus_ladder4_by_group"] = {grp: xz[grp] - f4["bpm"][grp] for grp in GROUPS[:-1]}
        if g and len(g) == 10 and all(winners(v) for v in g):
            best = {v: min(g[v].values()) for v in g}
            ref = R["baselines"]["reference"][name]
            d.update({"best_tool_csv": best["csv/together"], "best_tool_packed": best["packed/together"],
                      "best_tool_raw_columns": min(best["columns/together"], best["columns/separate"]),
                      "best_tool_delta_columns": min(best["delta/together"], best["delta/separate"]),
                      "best_tool_canonical_B": min(best["canonB/together"], best["canonB/separate"]),
                      "best_tool_canonical_A": min(best["canonA/together"], best["canonA/separate"])})
            d["columns_instead_of_rows"] = d["best_tool_packed"] - d["best_tool_raw_columns"]
            d["delta_transforms"] = d["best_tool_raw_columns"] - d["best_tool_delta_columns"]
            d["book_transform_same_information"] = d["best_tool_delta_columns"] - d["best_tool_canonical_A"]
            d["dropping_the_ids"] = d["best_tool_canonical_A"] - d["best_tool_canonical_B"]
            d["ladder4_below_best_tool_B"] = d["best_tool_canonical_B"] - sc["ladder4"]["bpm_B"]
            d["ladder4_below_best_tool_A"] = d["best_tool_canonical_A"] - sc["ladder4"]["bpm_A"]
            d["rung0_below_best_tool_B"] = d["best_tool_canonical_B"] - sc["rungs"]["fast"][0]["total"]
            d["native_over_ladder4_B"] = ref["native_bpm"] / sc["ladder4"]["bpm_B"]
            d["native_over_ladder4_A"] = ref["native_bpm"] / sc["ladder4"]["bpm_A"]
            d["native_over_best_tool_csv"] = ref["native_bpm"] / d["best_tool_csv"]
        tb = sc["ladder4"]["touch"]["bits_per_message"]
        d["touch_messages_time_share_of_their_bits_pct"] = 100 * tb["time"] / sc["ladder4"]["touch"]["total"]
        d["adds_and_deletes_pct_of_messages"] = 100 * (sc["ladder4"]["by_class"]["add"]["share_of_messages"] + sc["ladder4"]["by_class"]["delete"]["share_of_messages"])
        d["adds_and_deletes_pct_of_bits"] = 100 * (sc["ladder4"]["by_class"]["add"]["share_of_bits"] + sc["ladder4"]["by_class"]["delete"]["share_of_bits"])
        out[name] = d
    pv = R["time"]["panel_val"]
    L = R["ladder"]["scopes"]["panel 2019-12-30 (validation)"]
    f4 = L["rungs"]["fast"][4]
    noise = pv["mantissa_bits_per_msg"] - pv["mantissa_adaptive_saving_bpm"]
    mt = R["time"]["mantissa_tests_panel_val"]
    out["time_panel_val"] = {
        "mantissa_bits_per_msg": pv["mantissa_bits_per_msg"], "mantissa_learned_by_ladder4": pv["mantissa_adaptive_saving_bpm"],
        "mantissa_noise_estimate": noise, "noise_share_of_time_bits_pct": 100 * noise / f4["bpm"]["time"], "noise_share_of_all_bits_pct": 100 * noise / f4["total"],
        "octave_symbol_bits_rung4": L["time_parts"]["fast4"]["octave"], "octave_symbol_bits_rung0": L["time_parts"]["fast0"]["octave"],
        "octave_gain_rung0_to_4": L["time_parts"]["fast0"]["octave"] - L["time_parts"]["fast4"]["octave"],
        "poisson_minus_ladder4_time": pv["poisson_bits"] - f4["bpm"]["time"], "poisson_minute_rate_minus_ladder4_time": pv["poisson_bits_minute_rate"] - f4["bpm"]["time"],
        "time_bits_dropped_at_1us": f4["bpm"]["time"] - pv["LOSSY_1us"]["time"], "time_bits_dropped_at_1ms": f4["bpm"]["time"] - pv["LOSSY_1ms"]["time"],
        "log2_1000": float(np.log2(1000)), "log2_1e6": float(np.log2(1e6)),
        "sum_deficits_given_type_bits_per_gap": sum(r["deficit_given_type_millibits"] for r in mt["from_top"]) / 1000,
        "sum_deficits_given_higher_bits_first6_bits_per_gap": sum(r["deficit_given_higher_bits_millibits"] for r in mt["from_top"][:6]) / 1000,
        "sum_deficits_given_type_bits_7_to_15_millibits": sum(r["deficit_given_type_millibits"] for r in mt["from_top"][7:]),
        "mean_octave_of_positive_gaps": pv["mean_octave_given_positive"],
        "bits_of_ladder4_that_are_not_mantissa_noise": f4["total"] - noise,
        "poisson_minus_poisson_minute_rate": pv["poisson_bits"] - pv["poisson_bits_minute_rate"],
        "share_of_log2_1000_dropped_at_1us_pct": 100 * (f4["bpm"]["time"] - pv["LOSSY_1us"]["time"]) / float(np.log2(1000)),
        "zero_gap_share_pct": 100 * pv["zero_gap_share"],
        "share_of_messages_in_octaves_7_to_10_pct": 100 * sum(r["share"] for r in mt["by_octave"] if 7 <= r["octave"] <= 10),
        "gaps_200_to_299_ns": sum(pv["short_gaps"]["hist_50ns_bins_to_2500"][4:6]) if "short_gaps" in pv else None,
        "symbols_whose_commonest_delete_lifetime_is_near_30ms": sorted(s for s, v in R["time"]["per_symbol"].items() if " " not in s and 29_000 <= v["top_delete_lifetimes_us"][0][0] <= 31_000),
        "symbols_whose_commonest_delete_lifetime_is_under_100us": {s: v["top_delete_lifetimes_us"][0][0] for s, v in R["time"]["per_symbol"].items() if " " not in s and v["top_delete_lifetimes_us"][0][0] < 100}}
    fo = pv.get("flag_octave_split", {})
    base, plus = "type+prev_type+prev_gap_class", "type+prev_type+prev_gap_class+prev_moved_touch"
    if plus in fo:
        out["time_panel_val"]["gain_of_knowing_the_previous_message_moved_the_touch_bpm"] = {
            cfg: (fo[base][cfg]["flag"] + fo[base][cfg]["octave"]) - (fo[plus][cfg]["flag"] + fo[plus][cfg]["octave"]) for cfg in ("kt", "fast")}
    w = R["which_order"]
    fs, ks = w["schemes"]["fast"], w["schemes"]["kt"]
    te = fs["schemes"]["level+two_ended|qlen"]["bits_per_ref"]
    out["which_order_panel_val"] = {
        "queue_length_context_on_rank_front": fs["schemes"]["level+rank_front"]["bits_per_ref"] - fs["schemes"]["level+rank_front|qlen"]["bits_per_ref"],
        "queue_length_context_on_rank_back": fs["schemes"]["level+rank_back"]["bits_per_ref"] - fs["schemes"]["level+rank_back|qlen"]["bits_per_ref"],
        "back_instead_of_front": fs["schemes"]["level+rank_front"]["bits_per_ref"] - fs["schemes"]["level+rank_back"]["bits_per_ref"],
        "extra_context_gain_on_two_ended": {c: te - v["bits_per_ref"] for c, v in fs["two_ended_plus_context"].items() if c != "none"},
        "ladder4_below_best_simple_scheme": min(v["bits_per_ref"] for k, v in fs["schemes"].items() if k != "best_per_type") - w["ladder4_ref_bits_per_ref"],
        "ladder4_below_best_per_type": fs["schemes"]["best_per_type"]["bits_per_ref"] - w["ladder4_ref_bits_per_ref"],
        "uniform_over_live_orders_bits_hint": None}
    ids = R["ids"]["panel_val"]
    out["ids_panel_val"] = {"elapsed_time_context_gain_bits_per_id": ids["fast"]["step4_no_context"]["bits_per_new_id"] - ids["fast"]["step4_elapsed_time"]["bits_per_new_id"],
                            "seq_gap_would_add_bits_per_id": ids["fast"]["step4_elapsed_time"]["bits_per_new_id"] - ids["fast"]["step4_given_seq_gap_NOT_IN_BENCHMARK"]["bits_per_new_id"],
                            "late_ids_share_of_id_bits_pct": 100 * ids["fast"]["late_ids_bits"]["bpm"] / ids["fast"]["step4_elapsed_time"]["bpm"],
                            "ladder4_id_bpm": L["ladder4"]["id_bpm"], "ladder4_bits_per_new_id": L["ladder4"]["id_bpm"] / ids["new_ids_per_message"]}
    del out["which_order_panel_val"]["uniform_over_live_orders_bits_hint"]
    R["derived"] = out


def meta():
    """Facts about the runs that the README quotes."""
    from lobzip.budget import ladder as lad
    dev, test = json.loads((HERE / "ladder_dev.json").read_text()), json.loads((HERE / "ladder_test.json").read_text())
    A = json.loads((HERE / "analysis_dev.json").read_text())
    R["meta"] = {
        # printed by `gzip --version`, `bzip2 --version`, `xz --version`, `zstd --version`, `7z` on 2026-11-17
        "tool_versions": {"gzip": "1.14", "bzip2": "1.0.8", "xz": "5.8.2", "zstd": "1.5.7", "7z": "26.02"},
        "ladder_cells": lad.N_CELLS, "ladder_cell_bytes": 8 * lad.N_CELLS, "ladder_megabytes_of_counts": 8 * lad.N_CELLS / 1e6,
        "ladder_type_contexts": (lad.B_SIDE - lad.B_TYPE) // 8,
        # literature figures; NOT measured here. Source: the project's literature notes (their reading of
        # Nagy et al. 2023, LOBS5, Table 1); the paper itself was not re-opened for this experiment.
        "literature_quoted_NOT_measured": {"LOBS5_time_bits": {"INTC": 18.44, "GOOG": 20.89}, "LOBS5_us_and_ns_digit_groups_bits": {"INTC": 15.98, "GOOG": 18.25}},
        "ladder_dev": {"run_at": dev["run_at"], "wall_seconds": dev["wall_seconds"], "symbol_days": len(dev["rows"]), "cpu_seconds": sum(r["seconds"] for r in dev["rows"])},
        "ladder_test": {"run_at": test["run_at"], "wall_seconds": test["wall_seconds"], "symbol_days": len(test["rows"]), "cpu_seconds": sum(r["seconds"] for r in test["rows"])},
        "analysis_dev": {"run_at": A["run_at"], "wall_seconds": A["wall_seconds"]},
        "baseline_thread_seconds_by_scope": {scope: round(sum(r.get("seconds", 0) for r in load_jsonl(HERE / f"baselines_{scope}.jsonl"))) for scope in ("dev", "test")},
        "baseline_jobs_by_scope": {scope: sum(1 for r in load_jsonl(HERE / f"baselines_{scope}.jsonl") if "compressor" in r) for scope in ("dev", "test")}}
    slow = sorted((r for scope in ("dev", "test") for r in load_jsonl(HERE / f"baselines_{scope}.jsonl") if "compressor" in r), key=lambda r: -r["seconds"])[:5]
    R["meta"]["slowest_baseline_jobs"] = [{k: r[k] for k in ("symbol", "date", "rep", "column", "compressor", "raw_bytes", "seconds")} | {"whole_seconds": int(r["seconds"])} for r in slow]
    x = HERE / "time_extra_dev.json"
    if x.exists():
        R["meta"]["time_extra_dev"] = {k: json.loads(x.read_text())[k] for k in ("run_at", "wall_seconds")}


def main():
    meta()
    baselines()
    ladder()
    tuning()
    summary()
    time_field()
    which_order_and_ids()
    derived()
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    MD.sort(key=lambda tl: ORDER.index(tl[0].split()[0]))            # stable: tables of one kind keep their order
    text = "\n".join(line for _, lines in MD for line in lines)
    (HERE / "tables.md").write_text("# Tables of experiment 01_where_the_bits_go (generated by report.py; the same numbers are in results.json)\n" + text + "\n")
    print("wrote results.json and tables.md:", len(MD), "tables")


if __name__ == "__main__":
    main()
