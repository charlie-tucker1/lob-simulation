"""Items 4, 5 and 6: the time field, the "which order" field, and order ids.

    .venv/bin/python experiments/01_where_the_bits_go/run_analysis.py [workers]

Runs on the development days only (24 symbols on the validation day, INTC on the three train
days) and writes analysis_dev.json. Nothing here is fitted; every "bits" figure is a
prequential codelength with adaptive counts (lobzip/budget/kt.py) unless its key says
"plugin" (in-sample entropy, not a codelength) or "poisson" (a formula).

Count settings: "kt" never forgets, "fast" halves a cell's counts above 64 observations.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from lobzip import book, data  # noqa: E402
from lobzip.budget import analysis, kt, ladder, regular_session  # noqa: E402
from lobzip.budget.kt import combine, plugin_entropy, small_cost, tree_cost, uint_cost  # noqa: E402

LIMITS = {"kt": 0, "fast": 64}
REF_TYPES = "DXECU"


def floor_log2(x):
    """floor(log2(x)) for positive integers (exact, no floating point)."""
    x = np.asarray(x, dtype=np.int64)
    out = np.zeros(x.shape, np.int64)
    for shift in (32, 16, 8, 4, 2, 1):
        big = (x >> shift) > 0
        out += np.where(big, shift, 0)
        x = np.where(big, x >> shift, x)
    return out


def cut(x, edges):
    return np.searchsorted(np.asarray(edges), x, side="right")


# ----------------------------------------------------------------------------- item 4: time

def time_item(s, c, chg, time_bits):
    ts, dt, typ = s["ts"], c["dt"], c["type"].astype(np.int64)
    n = len(ts)
    rth = regular_session(ts)
    pos = dt > 0
    k = floor_log2(np.maximum(dt, 1))
    out = {"n": n, "zero_gap_share": float((~pos).mean()),
           "mean_gap_ns": float((ts[-1] - ts[0]) / (n - 1)),
           "mean_octave_given_positive": float(k[pos].mean()),
           "mantissa_bits_per_msg": float(np.where(pos, k, 0).mean()),
           "bits_below_2p10_per_msg": float(np.where(pos, np.minimum(k, 10), 0).mean()),
           "bits_below_2p20_per_msg": float(np.where(pos, np.minimum(k, 20), 0).mean())}
    out["poisson_bits"] = float(np.log2(np.e * out["mean_gap_ns"]))
    n_rth = int(rth.sum())
    out["rth"] = {"n": n_rth, "mean_gap_ns": 23_400e9 / n_rth,
                  "poisson_bits": float(np.log2(np.e * 23_400e9 / n_rth)),
                  "mantissa_bits_per_msg": float(np.where(pos, k, 0)[rth].mean())}
    # a Poisson process whose rate is the minute's own (in-sample) rate: what a perfect
    # knowledge of the minute-by-minute intensity would give, with no other structure
    per_min = np.bincount((ts // (60 * 10**9)).astype(np.int64))
    per_min = per_min[per_min > 0]
    out["poisson_bits_minute_rate"] = float((per_min * np.log2(np.e * 60e9 / per_min)).sum() / n)
    # orders of magnitude
    sym = np.where(pos, k + 1, 0)
    out["octave_hist"] = np.bincount(sym, minlength=49).tolist()
    out["octave_bits"] = {"plugin_alone": plugin_entropy(sym), "plugin_given_type": plugin_entropy(sym, typ),
                          "kt_alone": float(tree_cost(sym, nbits=6).mean()),
                          "kt_given_type": float(tree_cost(sym, typ, nbits=6).mean())}
    bits, top6 = analysis.dt_bit_tables(dt[1:], typ[1:])             # the first "gap" is since midnight
    # clock structure: where inside the microsecond / millisecond / second do timestamps fall
    mods = {"ns_in_us": np.bincount(ts % 1000, minlength=1000),
            "us_in_ms": np.bincount((ts // 1000) % 1000, minlength=1000),
            "ms_in_s": np.bincount((ts // 10**6) % 1000, minlength=1000)}
    # the gap after a message that moved the touch, against all other gaps (quarter octaves)
    q = np.where(pos, 1 + (4 * np.log2(np.maximum(dt, 1))).astype(np.int64), 0)
    after = np.zeros(n, bool)
    after[1:] = chg[:-1] > 0
    gap_hist = np.stack([np.bincount(q[~after], minlength=200), np.bincount(q[after], minlength=200)])
    out["gap_after_touch_change"] = {
        "n_after": int(after.sum()), "zero_share_after": float((~pos)[after].mean()),
        "zero_share_other": float((~pos)[~after].mean()),
        "median_gap_ns_after": float(np.median(dt[after])), "median_gap_ns_other": float(np.median(dt[~after])),
        "time_bits_after": float(time_bits[after].mean()), "time_bits_other": float(time_bits[~after].mean())}
    # order lifetimes, and what coding the lifetime instead of the gap would save
    ref = typ >= 2
    life = c["ref_age_ns"][ref]
    age_prev = life - dt[ref]                                        # age at the previous message
    flag_ctx = combine(typ[ref] - 2, cut(floor_log2(np.maximum(age_prev, 1)) * (age_prev > 0), [1, 14, 17, 20, 24, 27, 30, 34]))
    cost1 = time_bits[ref].astype(np.float64)
    lq = np.where(life > 0, 1 + (4 * np.log2(np.maximum(life, 1))).astype(np.int64), 0)
    is_d = typ[ref] == data.T_D
    life_hist = np.bincount(lq[is_d], minlength=200)
    us, cnt = np.unique(life[is_d] // 1000, return_counts=True)
    top = np.argsort(-cnt)[:15]
    out["lifetime"] = {"n_refs": int(ref.sum()), "n_deletes": int(is_d.sum()),
                       "top_delete_lifetimes_us": [[int(us[i]), int(cnt[i])] for i in top],
                       "ladder_time_bits_on_refs": float(cost1.sum())}
    for name, limit in LIMITS.items():
        cost2, total, mixed = analysis.lifetime_expert(life, typ[ref], flag_ctx, cost1, limit)
        out["lifetime"][name] = {
            "bits_with_flag": float(total.sum()), "saved_bits_flag": float(cost1.sum() - total.sum()),
            "saved_bits_mixture": float(cost1.sum() - mixed.sum()),
            "saved_bits_mixture_by_type": {t: float((cost1 - mixed)[typ[ref] == 2 + i].sum()) for i, t in enumerate(REF_TYPES)},
            "saved_bits_if_choice_were_free": float(np.maximum(cost1 - cost2, 0).sum()),
            "share_using_lifetime": float((cost2 < cost1).mean()),
            "lifetime_alone_bits": float(cost2.sum()),
            "saved_bits_flag_by_type": {t: float((cost1 - total)[typ[ref] == 2 + i].sum()) for i, t in enumerate(REF_TYPES)}}
    return out, {"bits": bits, "top6": top6, "gap_hist": gap_hist, "life_hist": life_hist, **mods}


# ----------------------------------------------------------------------------- item 5: which order

def previous_level(s, c, f):
    """Level index (0..9, or 10 = deeper or gone) in the book before message i of the price
    the previous message's order sits at; -1 for the first message."""
    n = len(s["ts"])
    t = c["type"]
    own_price = np.where((t <= data.T_F) | (t == data.T_U), s["price"], c["ref_price"])
    side = s["side"].astype(np.int64)
    out = np.full(n, 10, np.int64)
    i = np.arange(1, n)
    ps, pp = side[:-1], own_price[:-1]
    best = f["best"][i, ps]
    target = np.abs(best // 100 - pp // 100)
    hit = (f["off"][i, ps, :] == target[:, None]) & (best[:, None] > 0)
    out[1:] = np.where(hit.any(1), hit.argmax(1), 10)
    out[0] = -1
    return out


def which_order_item(s, c, rec, f):
    typ = c["type"].astype(np.int64)
    ref = typ >= 2
    t5 = typ[ref] - 2
    side = c["side"][ref].astype(np.int64)
    lvl, rank, q = (c[k][ref].astype(np.int64) for k in ("ref_level", "ref_rank", "ref_qlen"))
    back = q - 1 - rank
    lvb = cut(lvl, [1, 2, 6])
    qc = np.where(q <= 8, q - 1, 8 + cut(q, [17, 33, 65, 129]))        # 0 = alone, 1..7 = 2..8, then log buckets
    n_ref = int(ref.sum())
    out = {"n_refs": n_ref, "n_by_type": np.bincount(t5, minlength=5).tolist(),
           "share_alone_in_queue": float((q == 1).mean()), "share_last": float((back == 0).mean()),
           "share_first": float((rank == 0).mean()),
           "share_newest_on_side": float((rec["rank_side"][ref] == 0).mean()),
           "share_newest_in_book": float((rec["rank_all"][ref] == 0).mean()),
           "median_live_orders": float(np.median(rec["live_all"][ref])), "schemes": {}}

    def by_type(bits):
        return np.bincount(t5, weights=bits, minlength=5).tolist()

    # extra contexts for the "what helps" test
    t1 = np.r_[7, typ[:-1]][ref]
    dcl = lambda d: np.where(d > 0, 1 + cut(floor_log2(np.maximum(d, 1)), [10, 14, 17, 20, 24, 30]), 0)
    dc = dcl(c["dt"])[ref]
    dc1 = np.r_[0, dcl(c["dt"])[:-1]][ref]
    prev_side = np.r_[0, s["side"][:-1].astype(np.int64)][ref]
    plv = previous_level(s, c, f)[ref]
    samelv = ((prev_side == side) & (plv == lvl)).astype(np.int64)
    bb, ba = f["best"][ref, 0], f["best"][ref, 1]
    sp = np.where((bb > 0) & (ba > 0), 1 + cut(ba // 100 - bb // 100, [2, 3]), 0)
    own_cnt = cut(f["count"][ref, side, 0], [2, 4, 8])
    extras = {"none": None, "prev_type": t1, "same_level_as_prev_msg": samelv, "gap_class": dc,
              "prev_gap_class": dc1, "spread": sp, "touch_count": own_cnt,
              "prev_type+same_level": combine(t1, samelv)}

    for name, limit in LIMITS.items():
        sch = {}
        side_bits = tree_cost(side, t5, nbits=1, limit=limit)
        level_bits = small_cost(lvl, combine(t5, side), t5, limit)
        base = side_bits + level_bits
        sch["level+rank_front"] = by_type(base + small_cost(rank, combine(t5, lvb), t5, limit))
        sch["level+rank_back"] = by_type(base + small_cost(back, combine(t5, lvb), t5, limit))
        sch["level+rank_front|qlen"] = by_type(base + small_cost(rank, combine(t5, lvb, qc), t5, limit))
        sch["level+rank_back|qlen"] = by_type(base + small_cost(back, combine(t5, lvb, qc), t5, limit))
        sch["level+two_ended|qlen"] = by_type(base + two_ended(t5, lvb, q, rank, None, limit))
        sch["side+age_rank"] = by_type(side_bits + small_cost(rec["rank_side"][ref], t5, t5, limit))
        sch["age_rank_all"] = by_type(small_cost(rec["rank_all"][ref], t5, t5, limit))
        sch["parts"] = {"side": by_type(side_bits), "level": by_type(level_bits)}
        ctx_test = {}
        for cname, extra in extras.items():                     # one extra context on the two-ended scheme
            lv_ctx = combine(t5, side) if extra is None else combine(t5, side, extra)
            sd_ctx = t5 if extra is None else combine(t5, extra)
            bits = (tree_cost(side, sd_ctx, nbits=1, limit=limit) + small_cost(lvl, lv_ctx, t5, limit)
                    + two_ended(t5, lvb, q, rank, extra, limit))
            ctx_test[cname] = by_type(bits)
        sch["two_ended_plus_context"] = ctx_test
        out["schemes"][name] = sch
    out["plugin"] = {"level+rank_front": n_ref * (plugin_entropy(side, t5) + plugin_entropy(lvl, combine(t5, side))
                                                  + plugin_entropy(rank, combine(t5, lvb))),
                     "level+rank_back|qlen": n_ref * (plugin_entropy(side, t5) + plugin_entropy(lvl, combine(t5, side))
                                                      + plugin_entropy(back, combine(t5, lvb, qc))),
                     "age_rank_all": n_ref * plugin_entropy(rec["rank_all"][ref], t5)}
    return out


def two_ended(t5, lvb, q, rank, extra, limit):
    """Bits of the queue position coded as in ladder rung 4: nothing if the order is alone;
    else "is it the last"; else (queue of 3 or more) "is it the first"; else (4 or more) the
    number of orders behind it minus one. Context: type, level bucket, queue-length class."""
    bits = np.zeros(len(rank))
    qc12 = np.where(q <= 8, q - 2, 7 + cut(q, [17, 33, 65, 129]))
    parts = [t5, qc12, lvb] if extra is None else [t5, qc12, lvb, extra]
    ctx = combine(*[np.maximum(p, 0) for p in parts])
    back = q - 1 - rank
    m = q >= 2
    bits[m] += tree_cost((back[m] == 0).astype(np.int64), ctx[m], nbits=1, limit=limit)
    m = (q >= 3) & (back > 0)
    bits[m] += tree_cost((rank[m] == 0).astype(np.int64), ctx[m], nbits=1, limit=limit)
    m = (q >= 4) & (back > 0) & (rank > 0)
    bits[m] += small_cost(back[m] - 1, combine(t5[m], qc12[m]), t5[m], limit)
    return bits


# ----------------------------------------------------------------------------- item 6: order ids

def id_item(s):
    t = s["type"]
    new = (t <= data.T_F) | (t == data.T_U)
    ids, ts, seq = s["order_id"][new], s["ts"][new], s["seq"][new]
    nt = np.minimum(t[new].astype(np.int64), 2)
    m = len(ids)
    runmax = np.r_[0, np.maximum.accumulate(ids)[:-1]]
    delta = ids - runmax
    kind = np.where((delta > 0) & (delta % 4 == 0), 0, np.where((delta < 0) & (-delta % 4 == 0), 1, 2))
    gap = ts - np.r_[0, ts[:-1]]
    el = np.where(gap > 0, np.minimum(1 + floor_log2(np.maximum(gap, 1)) // 2, 15), 0)
    win = ((ts >= ladder.POST_OPEN[0]) & (ts < ladder.POST_OPEN[1])).astype(np.int64)
    up, late, other = kind == 0, kind == 1, kind == 2
    g4 = delta[up] // 4 - 1
    prev_g = np.r_[0, 1 + floor_log2(g4[:-1] + 1)]                       # class of the previous step up
    seq_gap = seq - np.r_[0, seq[:-1]]
    seq_cls = np.minimum(floor_log2(np.maximum(seq_gap, 1)), 31)
    out = {"n_new": m, "n_messages": len(t), "late": int(late.sum()), "other": int(other.sum()),
           "max_id_bits": int(ids.max()).bit_length(), "residues_mod4": np.unique(ids % 4).tolist(),
           "step_is_4_share": float((delta[up] == 4).mean()), "models": {}}
    for name, limit in LIMITS.items():
        tail = (uint_cost(-delta[late] // 4 - 1, limit=limit).sum()
                + uint_cost(np.where(delta[other] >= 0, 2 * delta[other], -2 * delta[other] - 1), limit=limit).sum())
        late_bits = float(uint_cost(-delta[late] // 4 - 1, limit=limit).sum())
        res = {
            "delta_from_previous": float(uint_cost(np.where(np.diff(ids, prepend=0) >= 0, 2 * np.diff(ids, prepend=0),
                                                            -2 * np.diff(ids, prepend=0) - 1), limit=limit).sum()),
            "step4_no_context": float(tree_cost(kind, nbits=2, limit=limit).sum() + small_cost(g4, limit=limit).sum() + tail),
            "step4_elapsed_time": float(tree_cost(kind, win * 3 + nt, nbits=2, limit=limit).sum()
                                        + small_cost(g4, (nt * 16 + el)[up], limit=limit).sum() + tail),
            "step4_elapsed_time+prev_step": float(tree_cost(kind, win * 3 + nt, nbits=2, limit=limit).sum()
                                                  + small_cost(g4, combine(el[up], prev_g), limit=limit).sum() + tail),
            "step4_given_seq_gap_NOT_IN_BENCHMARK": float(tree_cost(kind, win * 3 + nt, nbits=2, limit=limit).sum()
                                                          + small_cost(g4, seq_cls[up], limit=limit).sum() + tail),
            "late_ids_bits": late_bits}
        out["models"][name] = res
    return out


# ----------------------------------------------------------------------------- driver

def one(job):
    symbol, date = job
    t0 = time.time()
    s = data.load_stream(symbol, date)
    c = book.encode_canonical(s)
    bits, chg = ladder.cost(s, 4, "B", 64, 256, canon=c)
    time_res, arrays = time_item(s, c, chg, bits[:, 0])
    f = book.book_features(s, K=10)
    rec = analysis.recency_ranks(s)
    res = {"symbol": symbol, "date": date, "time": time_res, "which_order": which_order_item(s, c, rec, f),
           "ids": id_item(s), "ladder4_ref_bits": float(bits[:, 5].sum(dtype=np.float64)),
           "seconds": round(time.time() - t0, 1)}
    return res, arrays


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = [(sym, data.VAL_DATE) for sym in data.PANEL] + [("INTC", d) for d in data.TRAIN_DATES]
    t0 = time.time()
    one(("SIRI", data.TRAIN_DATES[0]))                                   # compile before forking
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(one, jobs))
    rows = [r for r, _ in results]
    pooled = {}
    for label, pick in (("panel_val", lambda r: r["date"] == data.VAL_DATE),
                        ("INTC_val", lambda r: r["date"] == data.VAL_DATE and r["symbol"] == "INTC"),
                        ("INTC_train", lambda r: r["date"] in data.TRAIN_DATES)):
        arrs = [a for r, a in results if pick(r)]
        pooled[label] = {k: sum(a[k] for a in arrs).tolist() for k in arrs[0]}
    np.savez_compressed(ROOT / "data/budget/analysis_tables.npz",
                        **{f"{lab}__{k}": np.array(v) for lab, d in pooled.items() for k, v in d.items()})
    out = {"wall_seconds": round(time.time() - t0, 1), "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "limits": LIMITS, "rows": rows}
    (HERE / "analysis_dev.json").write_text(json.dumps(out))
    print(f"analysis: {len(rows)} symbol-days, {out['wall_seconds']} s wall")


if __name__ == "__main__":
    main()
