# Author: Claude Code, 2026-12-01
"""What do the codes of a run mean? Usage, perplexity, and what they line up with.

    ./.venv/bin/python experiments/11_fsq_tokenizer/usage.py --name NAME        (CPU only)

Reads the code of every message of the validation panel sample (written by `run.py score` to
data/fsq11/runs/NAME/codes_every4/<symbol>.npy) and the same messages' tokens from the
validation pool. Writes extra_usage_NAME.json:

    codes_used / codes      how much of the codebook appears at all
    entropy_bits            H(code) over the sample, without any conditioning; perplexity = 2^H
    fields                  for each message field X: H(X), and I(code; X) = how many of those bits
                            the code alone pins down (no history, no book)
    top_codes               the most frequent codes with what their messages are

The fields, all read from the exact tokens (schema v2) and the book inputs:
    type       A F D X E C U
    side       of the order the message is about: the side slot for an add; for the others the
               rside slot when the order is named by position, else the side of the recent order
               the pointer names (feat column of that order)
    dist       ticks between the order's price and its own side's best: for an add from the poff
               slot (0 = joins the best, < 0 = improves it); for the others from ctx column 1.
               Buckets: improves, at best, 1, 2-4, 5-15, 16+, n/a
    dt_oct     the octave of the time gap (bit length of the nanoseconds since the last message)
    dt_m1      the four bits below the leading one of the gap (close to pure noise)
    size       buckets of the size slot: < 100, 100, 101-200, > 200 shares, n/a
    ptr        which recent order a D X E C U names (0..15), 16 = by position
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                                   # noqa: E402

import numpy as np                                # noqa: E402

TYPES = "AFDXECU"
DIST = ("improves", "at best", "1", "2-4", "5-15", "16+", "n/a")
SIZE = ("<100", "100", "101-200", ">200", "n/a")


def fields_of(tok, feat, ctx):
    """{name: (int array per message, number of classes)} for the rows given."""
    from lobzip.nn import tokens as T
    from lobzip.nn import tokens2 as T2
    typ = tok[:, T2.S_TYPE].astype(np.int64)
    add = typ <= 1
    ptr = tok[:, T2.S_PTR].astype(np.int64)
    # side: 0 bid, 1 ask, 2 unknown
    side = np.full(len(tok), 2, np.int64)
    side[add] = tok[add, T2.S_SIDE]
    pos = ptr == T.N_PTR
    side[pos] = tok[pos, T2.S_RSIDE]
    near = (ptr >= 0) & (ptr < T.N_PTR)
    rec = feat[np.flatnonzero(near), T.F_REC + T.REC_W * ptr[near]].astype(np.int64) - 1      # stored as side + 1
    side[near] = np.where((rec == 0) | (rec == 1), rec, 2)
    # distance from the own side's best, in ticks, then buckets
    ticks = np.full(len(tok), -10**6, np.int64)                    # -10**6 = not available
    poff = tok[:, T2.S_POFF].astype(np.int64)
    exact = add & (poff >= 0) & (poff <= T.POFF_HI - T.POFF_LO)
    ticks[exact] = poff[exact] + T.POFF_LO
    ticks[add & (poff == T.POFF_NEG)] = -100
    ticks[add & (poff == T.POFF_POS)] = 1000
    c1 = ctx[:, 1].astype(np.int64)                                # lc1 code: v + 1 below 16, coarser above, 0 = missing
    ref = ~add & (c1 > 0)
    ticks[ref] = np.where(c1[ref] <= 16, c1[ref] - 1, 16)
    dist = np.full(len(tok), 6, np.int64)
    known = ticks > -10**6
    dist[known] = np.digitize(ticks[known], [0, 1, 2, 5, 16])     # <0, 0, 1, 2-4, 5-15, 16+
    # size buckets from the size slot's class (class k < 200 = k + 1 shares)
    sz = tok[:, T2.S_SIZE].astype(np.int64)
    size = np.full(len(tok), 4, np.int64)
    size[sz >= 0] = np.digitize(sz[sz >= 0], [99, 100, 200])      # <100, 100, 101-200, >200
    return {"type": (typ, 7), "side": (side, 3), "dist": (dist, 7), "dt_oct": (tok[:, T2.S_DT_OCT].astype(np.int64), 48),
            "dt_m1": (np.maximum(tok[:, T2.S_DT_M1].astype(np.int64), -1) + 1, 17), "size": (size, 5),
            "ptr": (ptr + 1, 18)}


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def sample_rows(vd, every):
    """Pool rows of the panel sample, symbol by symbol, in the order run.py scored them."""
    from lobzip import data
    where = {tuple(p): i for i, p in enumerate(vd.pairs)}
    out = {}
    for sym in data.PANEL:
        day = where[(sym, R.VAL_DATE)]
        n = int(vd.rows[day]) - 1
        msg = np.concatenate([np.arange(lo, min(lo + R.BLOCK, n)) for lo in range(0, n, every * R.BLOCK)])
        out[sym] = int(vd.start[day]) + 1 + msg                    # row 0 of a day is its start row
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--top", type=int, default=16)
    a = p.parse_args()
    from lobzip.scale.pool import PoolData
    mc = R.read_json(R.RUNS_JSON / f"{a.name}.json")["config"]
    K = int(np.prod(mc["levels"]))
    vd = PoolData(R.VAL_POOL)
    tok_all, feat_all, ctx_all = vd.tok.numpy(), vd.feat.numpy(), vd.ctx.numpy()
    joint, classes, n_code = {}, {}, np.zeros(K, np.int64)
    for sym, rows in sample_rows(vd, a.every).items():
        codes = np.load(R.RUNS_DATA / a.name / f"codes_every{a.every}" / f"{sym}.npy").astype(np.int64)
        assert len(codes) == len(rows)
        f = fields_of(tok_all[rows], feat_all[rows], ctx_all[rows])
        n_code += np.bincount(codes, minlength=K)
        for name, (x, c) in f.items():
            classes[name] = c
            joint[name] = joint.get(name, 0) + np.bincount(codes * c + x, minlength=K * c).reshape(K, c)
    n = int(n_code.sum())
    h_code = entropy(n_code)
    out = {"run": a.name, "script": "experiments/11_fsq_tokenizer/usage.py", "levels": mc["levels"], "codes": K,
           "messages": n, "codes_used": int((n_code > 0).sum()), "fraction_used": round(float((n_code > 0).mean()), 4),
           "codes_for_99_percent_of_messages": int(np.searchsorted(np.cumsum(np.sort(n_code)[::-1]), 0.99 * n) + 1),
           "entropy_bits": round(h_code, 4), "perplexity": round(2 ** h_code, 1),
           "log2_codes": round(float(np.log2(K)), 4), "fields": {}}
    for name, j in joint.items():
        h_x = entropy(j.sum(0))
        h_x_given_code = sum(entropy(row) * row.sum() for row in j if row.sum()) / n
        out["fields"][name] = {"entropy_bits": round(h_x, 4), "bits_the_code_pins_down": round(h_x - h_x_given_code, 4),
                               "fraction": round((h_x - h_x_given_code) / h_x, 4)}
    top = []
    for c in np.argsort(-n_code)[:a.top]:
        if n_code[c] == 0:                        # fewer codes in use than rows asked for
            break
        t, s, d = joint["type"][c], joint["side"][c], joint["dist"][c]
        o = joint["dt_oct"][c]
        cum = np.cumsum(o) / o.sum()
        top.append({"code": int(c), "digits": [int(c // np.prod(mc["levels"][k + 1:], dtype=np.int64) % mc["levels"][k])
                                                for k in range(len(mc["levels"]))],
                    "share_of_messages": round(float(n_code[c] / n), 4),
                    "type": TYPES[int(t.argmax())], "type_share": round(float(t.max() / t.sum()), 3),
                    "bid_share": round(float(s[0] / max(s[0] + s[1], 1)), 3),
                    "dist": DIST[int(d.argmax())], "dist_share": round(float(d.max() / d.sum()), 3),
                    "dt_oct_10_50_90": [int(np.searchsorted(cum, q)) for q in (0.1, 0.5, 0.9)]})
    out["top_codes"] = top
    R.write_json(HERE / f"extra_usage_{a.name}.json", out)
    print(f"{a.name}: {out['codes_used']} of {K} codes used, entropy {h_code:.2f} bits (perplexity {2 ** h_code:.0f})")
    for name, v in out["fields"].items():
        print(f"  {name:7s} H = {v['entropy_bits']:.3f}  code pins down {v['bits_the_code_pins_down']:.3f} ({100 * v['fraction']:.0f} %)")
    print("  code   share  type        bid   dist             dt_oct 10/50/90 %")
    for t in top:
        print(f"  {t['code']:5d} {100 * t['share_of_messages']:5.1f}%  {t['type']} {100 * t['type_share']:4.0f}%  "
              f"{100 * t['bid_share']:4.0f}%  {t['dist']:8s} {100 * t['dist_share']:4.0f}%   {t['dt_oct_10_50_90']}")


if __name__ == "__main__":
    main()
