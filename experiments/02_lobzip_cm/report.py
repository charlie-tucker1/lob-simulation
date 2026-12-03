"""report.py: collect the parts written by run.py into results.json and tables.md.

Nothing is measured here except three cheap facts read straight from the streams (type counts,
the typical spread used for the large-tick / small-tick split, the learning-curve blocks of the
saved codelength arrays). Run it at any time; missing stages are simply left out.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from lobzip import book, data

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BIG = ROOT / "data" / "cm"
PARTS = BIG / "parts"
CL = ROOT / "data" / "codelengths"
GROUPS = ("time", "type", "side", "price", "size", "ref", "misc", "id")
CLASSES = ("add", "delete", "cancel", "exec", "replace")
CODED_FIELD_BYTES = np.array([24, 28, 15, 19, 19, 24, 31])       # BENCHMARK.md section 6
ACCS = ("cold", "primed", "universal22", "universal24")
BLOCK = 50_000


def parts(stage):
    d = PARTS / stage
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []


def add(a, b):
    """Sum two {"n", "bits"} records."""
    if a is None:
        return {"n": b["n"], "bits": list(b["bits"])}
    return {"n": a["n"] + b["n"], "bits": [x + y for x, y in zip(a["bits"], b["bits"])]}


def pooled(rows):
    """Message-weighted pooling of summarize() records."""
    out = {"all": None, "session": None, "touch": None, "class": {c: None for c in CLASSES}}
    for r in rows:
        out["all"] = add(out["all"], r)
        out["session"] = add(out["session"], r["session"])
        out["touch"] = add(out["touch"], r["touch"])
        for c in CLASSES:
            out["class"][c] = add(out["class"][c], r["class"][c])
    return out


def per_message(rec):
    """{"n", "bits"} -> bits per message of that subset: by group and in total."""
    n = max(rec["n"], 1)
    g = {name: rec["bits"][k] / n for k, name in enumerate(GROUPS)}
    return {"n": rec["n"], "total": sum(rec["bits"]) / n, **g}


def table_of(p):
    """The contract's tables for one pooled record: all, session, touch, and each class."""
    out = {"all": per_message(p["all"]), "regular_session": per_message(p["session"]),
           "touch_changing": per_message(p["touch"])}
    for c in CLASSES:
        out[c] = per_message(p["class"][c])
    # share of all bits spent on each class / on touch-changing messages
    tot = sum(p["all"]["bits"])
    out["share_of_bits"] = {c: sum(p["class"][c]["bits"]) / tot for c in CLASSES}
    out["share_of_bits"]["touch_changing"] = sum(p["touch"]["bits"]) / tot
    out["share_of_bits"]["regular_session"] = sum(p["session"]["bits"]) / tot
    return out


def stream_facts():
    """Type counts per symbol-day and the typical spread on the validation day. Cached."""
    path = BIG / "stream_facts.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {"types": {}, "spread": {}}
    for d in data.DATES:
        for s in data.PANEL:
            st = data.load_stream(s, d)
            out["types"][f"{d}_{s}"] = np.bincount(st["type"], minlength=7).tolist()
    for s in data.PANEL:
        st = data.load_stream(s, data.VAL_DATE)
        best = book.book_features(st, K=1)["best"]
        ok = (best[:, 0] > 0) & (best[:, 1] > 0) & (st["ts"] >= 34_200 * 10**9) & (st["ts"] < 57_600 * 10**9)
        sp = best[ok, 1] // 100 - best[ok, 0] // 100
        out["spread"][s] = {"mean_ticks": float(sp.mean()), "median_ticks": float(np.median(sp)),
                            "one_tick_share": float(np.mean(sp == 1)),
                            "mid_price": float(np.median((best[ok, 0] + best[ok, 1]) / 2) / 10_000)}
    path.write_text(json.dumps(out))
    return out


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def f3(x):
    return f"{x:.3f}"


def group_row(label, pm, with_n=False):
    row = [label] + ([f"{pm['n']:,}"] if with_n else []) + [f3(pm["total"])] + [f3(pm[g]) for g in GROUPS]
    return row


def main():
    R = {}
    T = []                                              # markdown
    facts = stream_facts()
    frozen = HERE / "FROZEN.json"
    R["frozen"] = json.loads(frozen.read_text()) if frozen.exists() else None
    if R["frozen"]:
        # the files that define the codec must still be the frozen ones (gen.py is not one of them)
        now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "lobzip" / "cm").glob("*.py"))}
        R["frozen"]["codec_files_unchanged_since_freeze"] = {
            f: now.get(f) == R["frozen"]["files_sha256"].get(f) for f in ("model.py", "mix.py", "codec.py", "_jit.py")}
        R["frozen"]["files_changed_since_freeze"] = sorted(f for f in now if now[f] != R["frozen"]["files_sha256"].get(f))
        # edits made after every measurement, by the independent check (2026-11-18): what, why, and
        # the evidence that the coding path is unchanged
        post = HERE / "POST_FREEZE_EDITS.json"
        R["frozen"]["post_freeze_edits"] = json.loads(post.read_text()) if post.exists() else None
        if R["frozen"]["post_freeze_edits"]:
            R["frozen"]["codec_files_match_freeze_or_recorded_edit"] = {
                f: now.get(f) in (R["frozen"]["files_sha256"].get(f),
                                  R["frozen"]["post_freeze_edits"]["files_sha256_after"].get(f))
                for f in ("model.py", "mix.py", "codec.py", "_jit.py")}
    large = {s: facts["spread"][s]["one_tick_share"] >= 0.5 for s in data.PANEL}
    R["tick_class"] = {s: {"class": "large-tick" if large[s] else "small-tick", **facts["spread"][s]} for s in data.PANEL}

    # ------------------------------------------------------------------ references per day
    refs = parts("refs")
    R["reference"] = {}
    for d in data.DATES:
        tc = np.sum([facts["types"][f"{d}_{s}"] for s in data.PANEL], axis=0)
        n = int(tc.sum())
        rec = {"n": n, "coded_fields_bpm": float(8 * (tc * CODED_FIELD_BYTES).sum() / n),
               "native_bpm": float(8 * (tc * np.array([36, 40, 19, 23, 31, 36, 35])).sum() / n), "packed_bpm": 344.0}
        rr = [r for r in refs if r["date"] == d]
        if len(rr) == len(data.PANEL):
            rec["toy_codec_bpm"] = 8 * sum(r["toy_bytes"] for r in rr) / n
            rec["xz9_packed_bpm"] = 8 * sum(r["xz9_packed_bytes"] for r in rr) / n
        R["reference"][d] = rec

    # ------------------------------------------------------------------ the three accountings
    enc = {acc: parts(acc) for acc in ACCS}
    dec = {acc: parts("dec_" + acc) for acc in ACCS}
    hashes = {r["cm_hash"] for acc in ACCS for r in enc[acc]} | {r["cm_hash"] for acc in ACCS for r in dec[acc]}
    R["cm_hashes_seen_in_parts"] = sorted(hashes)
    R["headline"] = {}
    R["per_symbol"] = {}
    R["roundtrips"] = {}
    for d in data.DATES:
        for track in "BA":
            for acc in ACCS:
                rows = [r for r in enc[acc] if r["date"] == d and r["track"] == track]
                if not rows:
                    continue
                drows = {r["sym"]: r for r in dec[acc] if r["date"] == d and r["track"] == track}
                n = sum(r["n"] for r in rows)
                by = sum(r["bytes"] for r in rows)
                rec = {"symbols": len(rows), "n": n, "bytes": by, "bpm_real_bytes": 8 * by / n,
                       "xz_of_output_bytes": sum(r["xz_bytes"] for r in rows),
                       "xz_ratio": sum(r["xz_bytes"] for r in rows) / by,
                       "decoded_exact": sum(1 for r in rows if drows.get(r["sym"], {}).get("ok")),
                       "decoded_tried": sum(1 for r in rows if r["sym"] in drows),
                       "bytes_match_between_encoder_and_decoder": all(
                           drows[r["sym"]]["bytes"] == r["bytes"] for r in rows if r["sym"] in drows),
                       "enc_msgs_per_s_under_load": n / sum(r["enc_seconds"] for r in rows),
                       "state_bytes": rows[0].get("state_bytes", 0),
                       "largest_gap_between_file_and_ideal_bytes": max(
                           abs(r["bytes"] - 11 - sum(r["bits"]) / 8) for r in rows),
                       "ideal": table_of(pooled(rows))}
                if drows:
                    rec["dec_msgs_per_s_under_load"] = sum(r["n"] for r in drows.values()) / sum(
                        r["dec_seconds"] for r in drows.values())
                R["headline"].setdefault(d, {}).setdefault(track, {})[acc] = rec
                R["roundtrips"][f"{acc}_{track}_{d}"] = {"exact": rec["decoded_exact"], "tried": rec["decoded_tried"],
                                                         "encoded": len(rows)}
                for r in rows:
                    ps = R["per_symbol"].setdefault(d, {}).setdefault(r["sym"], {"n": r["n"]})
                    ps[f"{acc}_{track}"] = 8 * r["bytes"] / r["n"]
                    ps[f"{acc}_{track}_bytes"] = r["bytes"]
                    ps[f"{acc}_{track}_exact"] = drows.get(r["sym"], {}).get("ok")
                    ps["native_bpm"] = 8 * r["native_bytes"] / r["n"]
    total_rt = {"exact": 0, "tried": 0, "encoded": 0}
    for k, v in R["roundtrips"].items():
        if k.startswith("cold_"):
            for q in total_rt:
                total_rt[q] += v[q]
    R["roundtrips"]["cold_all"] = total_rt

    for d in (data.VAL_DATE, data.TEST_DATE):
        if d not in R["headline"]:
            continue
        ref = R["reference"][d]
        T.append(f"## Headline, {d} ({'validation' if d == data.VAL_DATE else 'TEST'} day), 24 symbols, "
                 f"{ref['n']:,} messages\n")
        rows = [["native ITCH messages", "reference", f3(ref["native_bpm"]), f3(ref["native_bpm"]), ""],
                ["the coded fields at native widths", "reference", f3(ref["coded_fields_bpm"]), f3(ref["coded_fields_bpm"]), ""]]
        if "xz9_packed_bpm" in ref:
            rows.append(["xz -9 on packed 43-byte records (ids included)", "real bytes", "", f3(ref["xz9_packed_bpm"]), ""])
            rows.append(["toy codec (lobzip.toycodec)", "real bytes, cold", f3(ref["toy_codec_bpm"]), "", ""])
        for acc in ACCS:
            b = R["headline"][d].get("B", {}).get(acc)
            a = R["headline"][d].get("A", {}).get(acc)
            if not b and not a:
                continue
            ex = "; ".join(f"{t}: {x['decoded_exact']}/{x['symbols']} decoded exact" for t, x in (("B", b), ("A", a)) if x)
            sb = (b or a)["state_bytes"]
            rows.append([f"lobzip-cm {acc}", "real bytes" + (f", state {sb:,} B" if sb else ", nothing else needed"),
                         f3(b["bpm_real_bytes"]) if b else "", f3(a["bpm_real_bytes"]) if a else "", ex])
        T.append(md_table(["what", "accounting", "Track B bpm", "Track A bpm", "decoder check"], rows))
        for track in "BA":
            for acc in ACCS:
                x = R["headline"][d].get(track, {}).get(acc)
                if not x:
                    continue
                T.append(f"### Field groups, {d}, Track {track}, {acc} (ideal codelength of the same model; "
                         f"file = {f3(x['bpm_real_bytes'])} bpm)\n")
                rows = [group_row("all messages", x["ideal"]["all"], True),
                        group_row("regular session 09:30-16:00", x["ideal"]["regular_session"], True)]
                rows += [group_row(c, x["ideal"][c], True) for c in CLASSES]
                rows.append(group_row("messages that change the best bid or ask", x["ideal"]["touch_changing"], True))
                T.append(md_table(["subset (bits per message of the subset)", "messages", "total"] + list(GROUPS), rows))

        # per symbol
        T.append(f"### Per symbol, {d}: bits per message from real bytes\n")
        rows = []
        wins = {"large-tick": {}, "small-tick": {}}
        for s in data.PANEL:
            ps = R["per_symbol"][d].get(s)
            if not ps:
                continue
            cand = {a: ps.get(f"{a}_B") for a in ACCS if ps.get(f"{a}_B") is not None}
            bestacc = min(cand, key=cand.get) if cand else ""
            ps["best_B"] = bestacc
            cls = R["tick_class"][s]["class"]
            wins[cls][bestacc] = wins[cls].get(bestacc, 0) + 1
            rows.append([s, cls, f"{ps['n']:,}"] + [f3(ps[f"{a}_B"]) if f"{a}_B" in ps else "" for a in ACCS] +
                        [bestacc] + [f3(ps[f"{a}_A"]) if f"{a}_A" in ps else "" for a in ACCS])
        T.append(md_table(["symbol", "tick", "messages"] + [f"B {a}" for a in ACCS] + ["best B"] + [f"A {a}" for a in ACCS], rows))
        R.setdefault("wins", {})[d] = wins
        # split by tick class
        split = {}
        for cls in ("large-tick", "small-tick"):
            syms = [s for s in data.PANEL if R["tick_class"][s]["class"] == cls]
            rec = {"symbols": syms}
            for track in "BA":
                for acc in ACCS:
                    rr = [r for r in enc[acc] if r["date"] == d and r["track"] == track and r["sym"] in syms]
                    if len(rr) == len(syms):
                        rec[f"{acc}_{track}"] = 8 * sum(r["bytes"] for r in rr) / sum(r["n"] for r in rr)
                        if track == "B":
                            rec[f"{acc}_{track}_groups"] = per_message(pooled(rr)["all"])
            split[cls] = rec
        R.setdefault("tick_split", {})[d] = split
        # cold against same-symbol priming against the chosen universal model, per symbol
        choice = HERE / "universal_choice.json"
        uni = json.loads(choice.read_text())["chosen"] if choice.exists() else "universal22"
        psd = R["per_symbol"][d]
        three = {"universal": uni}
        rows3 = []
        for cls in ("large-tick", "small-tick", "all"):
            syms = [s for s in data.PANEL if (cls == "all" or R["tick_class"][s]["class"] == cls)
                    and all(f"{a}_B" in psd.get(s, {}) for a in ("cold", "primed", uni))]
            if not syms:
                continue
            best = {}
            for s in syms:
                b3 = min(("cold", "primed", uni), key=lambda a: psd[s][f"{a}_B"])
                best[b3] = best.get(b3, 0) + 1
            three[cls] = {"symbols": len(syms), "best": best,
                          "universal_beats_cold": sum(psd[s][f"{uni}_B"] < psd[s]["cold_B"] for s in syms),
                          "universal_beats_primed": sum(psd[s][f"{uni}_B"] < psd[s]["primed_B"] for s in syms),
                          "primed_beats_cold": sum(psd[s]["primed_B"] < psd[s]["cold_B"] for s in syms),
                          "mean_gain_primed": float(np.mean([psd[s]["cold_B"] - psd[s]["primed_B"] for s in syms])),
                          "mean_gain_universal": float(np.mean([psd[s]["cold_B"] - psd[s][f"{uni}_B"] for s in syms]))}
            t3 = three[cls]
            rows3.append([cls, t3["symbols"], t3["primed_beats_cold"], t3["universal_beats_cold"], t3["universal_beats_primed"],
                          f"{t3['mean_gain_primed']:+.3f}", f"{t3['mean_gain_universal']:+.3f}",
                          ", ".join(f"{k} {v}" for k, v in sorted(t3["best"].items()))])
        R.setdefault("three_way", {})[d] = three
        if rows3:
            T.append(f"### Which accounting wins, {d}, Track B (universal = {uni}; gains are unweighted means over symbols, bpm)\n")
            T.append(md_table(["symbols", "count", "same-symbol primed beats cold", "universal beats cold",
                               "universal beats same-symbol primed", "mean gain of same-symbol priming",
                               "mean gain of universal priming", "best of the three"], rows3))
        rows = [[cls, len(split[cls]["symbols"])] + [f3(split[cls][f"{a}_{t}"]) if f"{a}_{t}" in split[cls] else ""
                                                      for t in "BA" for a in ACCS] for cls in split]
        T.append(md_table(["tick class", "symbols"] + [f"{t} {a}" for t in "BA" for a in ACCS], rows))

    # ------------------------------------------------------------------ train days (cold) and priming
    rows = []
    for d in data.DATES:
        for track in "BA":
            x = R["headline"].get(d, {}).get(track, {}).get("cold")
            if x:
                rows.append([d, track, x["symbols"], f"{x['n']:,}", f"{x['bytes']:,}", f3(x["bpm_real_bytes"]),
                             f"{x['decoded_exact']}/{x['symbols']}", f"{x['xz_ratio']:.5f}"])
    if rows:
        T.append("## Cold round trips, every day\n")
        T.append(md_table(["date", "track", "symbol-days", "messages", "bytes", "bpm", "decoded exact", "xz -9 size / size"], rows))

    prim = [p for p in parts("priming") if "sym" in p]
    if prim:
        R["priming_same_symbol"] = {}
        rows = []
        for track in "BA":
            pp = [p for p in prim if p["track"] == track]
            if not pp:
                continue
            rec = {"symbols": len(pp), "state_bytes": pp[0]["state_bytes"], "days": []}
            for k, d in enumerate(data.TRAIN_DATES):
                n = sum(p["days"][k]["n"] for p in pp)
                bits = sum(sum(p["days"][k]["bits"]) for p in pp)
                cold = R["headline"].get(d, {}).get(track, {}).get("cold")
                coldsub = None
                if cold and cold["symbols"] == 24 and len(pp) == 24:
                    coldsub = cold["ideal"]["all"]["total"]
                rec["days"].append({"date": d, "primed_on_days_before": k, "n": n, "bpm_ideal": bits / n, "cold_bpm_ideal": coldsub})
                rows.append([track, d, k, len(pp), f3(bits / n), f3(coldsub) if coldsub else ""])
            R["priming_same_symbol"][track] = rec
        T.append("## While priming on the same symbol: the train days in order (ideal codelength)\n")
        T.append(md_table(["track", "train day", "earlier days of the symbol already seen", "symbols", "bpm", "cold bpm, same day"], rows))
    uni = [p for p in parts("priming") if "name" in p]
    if uni:
        R["priming_universal"] = {}
        rows = []
        for p in uni:
            rec = {"state_bytes": p["state_bytes"], "seconds": p["seconds"], "used_buckets": p["used_buckets"],
                   "buckets": 1 << p["tbits"], "days": []}
            for d in data.TRAIN_DATES:
                dd = [x for x in p["days"] if x["date"] == d]
                n = sum(x["n"] for x in dd)
                bits = sum(sum(x["bits"]) for x in dd)
                cold = R["headline"].get(d, {}).get(p["track"], {}).get("cold")
                rec["days"].append({"date": d, "n": n, "bpm_ideal": bits / n,
                                    "cold_bpm_ideal": cold["ideal"]["all"]["total"] if cold and cold["symbols"] == 24 else None})
                rows.append([p["name"], d, f3(bits / n), f3(rec["days"][-1]["cold_bpm_ideal"]) if rec["days"][-1]["cold_bpm_ideal"] else "",
                             f"{p['used_buckets']:,} of {1 << p['tbits']:,}"])
            rec["table_resets_total"] = sum(x["table_resets"] for x in p["days"])
            R["priming_universal"][p["name"]] = rec
        T.append("## While priming the universal model: all 24 symbols, day by day (ideal codelength)\n")
        T.append(md_table(["model", "train day", "bpm while learning", "cold bpm, same day", "table buckets used at the end"], rows))

    # ------------------------------------------------------------------ ladder and ablations
    for stage, title in (("ladder", "Information ladder"), ("ablate", "Machinery ablation and sensitivities")):
        pp = parts(stage)
        if not pp:
            continue
        R[stage] = {}
        names = []
        for p in pp:
            if p["variant"] not in names:
                names.append(p["variant"])
        if stage == "ladder":
            names = sorted(names)
        else:
            order = ["single_best", "mix1", "mix1_sse", "mix2", "mix2_sse1", "full", "noconf", "nopointer", "nohits",
                     "limit30", "limit60", "limit255", "limit1023", "lr150", "lr300", "lr1200", "lr2400", "lrboost0",
                     "apmrate5", "apmrate6", "tbits18", "tbits20", "tbits24", "mant0", "mant1", "mant2", "mant3"]
            pp = pp + [dict(p, variant="full") for p in parts("ladder") if p["variant"] == "I6"]   # the frozen design
            names = [n for n in order if n in names or n == "full"]
        for scope in ("INTC", "panel"):
            R[stage][scope] = {}
            rows, crow = [], []
            for name in names:
                rr = [p for p in pp if p["variant"] == name and (scope == "panel" or p["sym"] == "INTC")]
                if scope == "panel" and len(rr) != len(data.PANEL):
                    continue
                if not rr:
                    continue
                tab = table_of(pooled(rr))
                tab["msgs_per_s_under_load"] = sum(r["n"] for r in rr) / sum(r["seconds"] for r in rr)
                nn = sum(r["n"] for r in rr)
                fb = {}
                for r in rr:
                    for k, (b, _) in r["fields"].items():
                        fb[k] = fb.get(k, 0.0) + b
                tab["fields_bpm"] = {k: v / nn for k, v in fb.items()}        # the model's own fields
                tab["params"] = rr[0]["params"]
                if "single" in rr[0] and scope == "INTC":
                    tab["single_context_per_field"] = rr[0]["single"]
                R[stage][scope][name] = tab
                rows.append(group_row(name, tab["all"]))
                crow.append([name] + [f3(tab[c]["total"]) for c in CLASSES] + [f3(tab["touch_changing"]["total"]),
                                                                              f3(tab["regular_session"]["total"])])
            if rows:
                T.append(f"## {title}: {scope}, {data.VAL_DATE}, Track B, cold, ideal codelength\n")
                T.append(md_table(["variant", "total"] + list(GROUPS), rows))
                T.append(md_table(["variant (bits per message of the subset)"] + list(CLASSES) + ["touch-changing", "regular session"], crow))
    full = [p for p in parts("ladder") if p["variant"] == "I6"]
    if full:
        R["fields_full_model"] = {}
        for scope in ("INTC", "panel"):
            rr = [p for p in full if scope == "panel" or p["sym"] == "INTC"]
            n = sum(p["n"] for p in rr)
            agg = {}
            for p in rr:
                for k, (b, nd) in p["fields"].items():
                    a = agg.setdefault(k, [0.0, 0])
                    a[0] += b
                    a[1] += nd
            R["fields_full_model"][scope] = {k: {"bpm": b / n, "decisions_per_message": nd / n, "bits_per_decision": b / max(nd, 1)}
                                             for k, (b, nd) in agg.items()}
        T.append(f"## Model fields of the full model: panel, {data.VAL_DATE}, Track B, cold\n")
        T.append(md_table(["field", "bits per message", "decisions per message", "bits per decision"],
                          [[k, f"{v['bpm']:.4f}", f"{v['decisions_per_message']:.3f}", f"{v['bits_per_decision']:.3f}"]
                           for k, v in R["fields_full_model"]["panel"].items()]))

    # ------------------------------------------------------------------ learning curves
    R["learning_curve"] = {}
    for d in (data.VAL_DATE, data.TEST_DATE):
        models = [m for m in ("cm_cold", "cm_primed", "cm_universal22", "cm_universal24")
                  if all((CL / m / s / f"{d}.npy").exists() for s in data.PANEL)]
        if len(models) < 2:
            continue
        curves = {m: {} for m in models}
        intc = {}
        for s in data.PANEL:
            for m in models:
                tot = np.load(CL / m / s / f"{d}.npy", mmap_mode="r").sum(axis=1, dtype=np.float64)
                nb = len(tot) // BLOCK
                blk = tot[:nb * BLOCK].reshape(nb, BLOCK).sum(axis=1)
                for k in range(nb):
                    a = curves[m].setdefault(k, [0.0, 0])
                    a[0] += blk[k]
                    a[1] += BLOCK
                if s == "INTC":
                    intc[m] = (blk / BLOCK).tolist()
        # the first 2,000 messages of the day (04:00): does a primed model start better?
        first = {}
        for s in data.PANEL:
            first[s] = {m: float(np.load(CL / m / s / f"{d}.npy", mmap_mode="r")[:2000].sum(dtype=np.float64) / 2000) for m in models}
        R.setdefault("first_2000", {})[d] = {
            "per_symbol": first, "pooled": {m: float(np.mean([first[s][m] for s in data.PANEL])) for m in models},
            "primed_worse_than_cold": int(sum(first[s]["cm_primed"] > first[s]["cm_cold"] for s in data.PANEL)) if "cm_primed" in models else None}
        R["learning_curve"][d] = {"block": BLOCK, "INTC": intc,
                                  "panel": {m: [curves[m][k][0] / curves[m][k][1] for k in sorted(curves[m])] for m in models},
                                  "panel_symbols_in_block": [curves[models[0]][k][1] // BLOCK for k in sorted(curves[models[0]])]}
        T.append(f"## Learning curve, {d}, Track B: bits per message in successive blocks of {BLOCK:,} messages\n")
        lc = R["learning_curve"][d]
        rows = [[k + 1, lc["panel_symbols_in_block"][k]] + [f3(lc["panel"][m][k]) for m in models] +
                [f3(lc["INTC"][m][k]) if k < len(lc["INTC"][m]) else "" for m in models] for k in range(min(16, len(lc["panel_symbols_in_block"])))]
        T.append(md_table(["block", "symbols that long"] + [f"panel {m}" for m in models] + [f"INTC {m}" for m in models], rows))

    # ------------------------------------------------------------------ the rest
    sp = PARTS / "speed" / "speed.json"
    if sp.exists():
        R["speed"] = json.loads(sp.read_text())
        T.append("## Speed, one process, real compress and decompress (best of 2)\n")
        T.append(md_table(["symbol", "messages", "encode msgs/s", "decode msgs/s", "machine load average"],
                          [[r["sym"], f"{r['n']:,}", f"{r['enc_msgs_per_s']:,.0f}", f"{r['dec_msgs_per_s']:,.0f}", f"{r['load_average']:.1f}"]
                           for r in R["speed"]]))
    g = PARTS / "generate" / "INTC.json"
    if g.exists():
        R["generate"] = json.loads(g.read_text())
        gp = PARTS / "generate" / "INTC_prefix.json"
        R["generate_prefix"] = json.loads(gp.read_text()) if gp.exists() else None
        G = R["generate"]
        cols = [("real next 100,000", G["real_next"])] + [(k[5:].replace("_", " "), G[k]) for k in G if k.startswith("long_")]
        keys = [("messages valid as decoded", "valid_as_decoded_share", "{:.4f}"), ("seconds spanned", "seconds_spanned", "{:,.0f}"),
                ("median gap, microseconds", "dt_median_us", "{:.1f}"), ("share of zero gaps", "dt_zero_share", "{:.4f}"),
                ("mean spread, ticks", "spread_ticks_mean", "{:.2f}"), ("share of messages that arrive at a 1-tick spread", "spread_1_tick_share", "{:.3f}"),
                ("median shares at the touch", "touch_shares_median", "{:,.0f}"), ("median orders at the touch", "touch_orders_median", "{:.0f}"),
                ("median shares in 5 levels", "depth5_shares_median", "{:,.0f}"), ("adds at the touch", "add_at_touch_share", "{:.3f}"),
                ("adds improving the touch", "add_improving_share", "{:.4f}"), ("adds of exactly 100 shares", "add_100_shares_share", "{:.3f}"),
                ("mid price range, dollars", None, ""), ("live orders at the end", "live_orders_end", "{:,}"),
                ("model's own bits per message", "model_bits_per_message", "{:.2f}")]
        rows = []
        for label, key, fmt in keys:
            if key is None:
                rows.append([label] + [f"{x['mid_min']:.3f} to {x['mid_max']:.3f}" for _, x in cols])
            else:
                rows.append([label] + [fmt.format(x[key]) if key in x else "" for _, x in cols])
        for t in "AFDXECU":
            rows.append([f"share of type {t}"] + [f"{x['type_share'][t]:.4f}" for _, x in cols])
        T.append(f"## Generation: one 100,000-message sample from INTC {G['date']} after message {G['pos']:,}, against the real continuation\n")
        T.append(md_table(["", *[c for c, _ in cols]], rows))
        if R["generate_prefix"]:
            P = R["generate_prefix"]
            cols = [("real", P["real_prefix"])] + [(k.replace("_", " "), P[k]["prefix_stats"]) for k in ("adapting", "frozen", "frozen_maxgap") if k in P]
            rows = []
            for label, key, fmt in keys:
                if key and key in cols[0][1]:
                    rows.append([label] + [fmt.format(x[key]) for _, x in cols])
            for t in "ADEU":
                rows.append([f"share of type {t}"] + [f"{x['type_share'][t]:.4f}" for _, x in cols])
            T.append(f"### The first {P['prefix']:,} generated messages only (before either unlimited sample reaches midnight)\n")
            T.append(md_table(["", *[c for c, _ in cols]], rows))
    tb = HERE / "time_bits.json"
    if tb.exists():
        R["time_bits"] = json.loads(tb.read_text())["pooled"]
        T.append("## Time gap: bits per message spent on the mantissa when its top m bits are modelled (order-0 per octave, adaptive) and the rest cost 1 bit each\n")
        T.append(md_table(["m"] + [str(m) for m in range(13)],
                          [["bits per message"] + [f"{R['time_bits']['bits_per_message_with_top_m_modelled'][str(m)]:.3f}" for m in range(13)]]))
    tl = HERE / "test_day_log.jsonl"
    R["test_day_log"] = [json.loads(x) for x in tl.read_text().splitlines()] if tl.exists() else []
    if R["test_day_log"]:
        T.append("## Test day log: every invocation of run.py that named 2020-01-30\n")
        T.append(md_table(["time (EST)", "command"], [[x["time"], "`run.py " + " ".join(x["argv"]) + "`"] for x in R["test_day_log"]]))
    pr = HERE / "prime_rates.json"
    if pr.exists():
        rows_ = json.loads(pr.read_text())["rows"]
        for r in rows_:
            r["variant"] = r["variant"].replace("apmrate 7->9 off", "lrboost 0")
        R["prime_rates"] = rows_
        names = []
        for r in rows_:
            if r["variant"] not in names:
                names.append(r["variant"])
        names.sort(key=lambda v: (len(v), v))
        syms = sorted({r["sym"] for r in rows_})
        rows = []
        for v in names:
            row = [v]
            for sy in syms:
                x = [r for r in rows_ if r["variant"] == v and r["sym"] == sy]
                row += [f3(x[0]["cold_bpm"]), f3(x[0]["primed_bpm"]), f"{x[0]['cold_bpm'] - x[0]['primed_bpm']:+.3f}"] if x else ["", "", ""]
            rows.append(row)
        T.append("## Side experiment: cold against same-symbol priming for slower-adapting variants (validation day, Track B, ideal codelength)\n")
        T.append(md_table(["variant"] + [f"{sy} {k}" for sy in syms for k in ("cold", "primed", "gain")], rows))
    other = ROOT / "experiments" / "01_where_the_bits_go" / "results.json"
    R["experiment_01"] = {}
    if other.exists():                                  # measured by experiment 01, copied for the comparison
        summ = json.loads(other.read_text()).get("summary", {})
        for key, d in (("panel 2019-12-30 (validation)", data.VAL_DATE), ("panel 2020-01-30 (test)", data.TEST_DATE)):
            R["experiment_01"][d] = [r for r in summ.get(key, []) if r["row"].startswith(("best general-purpose", "toy codec", "ladder rung 4"))]
            if R["experiment_01"][d]:
                T.append(f"## Rows measured by experiment 01_where_the_bits_go on the same 24 symbols, {d} (copied from its results.json)\n")
                T.append(md_table(["row", "accounting", "Track B bpm", "Track A bpm"],
                                  [[r["row"], r["accounting"], f3(r["track_B_bpm"]) if r["track_B_bpm"] != "" else "",
                                    f3(r["track_A_bpm"]) if r["track_A_bpm"] != "" else ""] for r in R["experiment_01"][d]]))

    # the independent check of this experiment (experiments/02b_lobzip_cm_check): the numbers the README quotes
    check = ROOT / "experiments" / "02b_lobzip_cm_check" / "results.json"
    R["independent_check"] = json.loads(check.read_text()).get("for_experiment_02") if check.exists() else None

    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    (HERE / "tables.md").write_text("# Tables of experiment 02_lobzip_cm (generated by report.py from results.json)\n\n" + "\n".join(T))
    print("wrote results.json and tables.md;", {k: v for k, v in R["roundtrips"].items()})


if __name__ == "__main__":
    main()
