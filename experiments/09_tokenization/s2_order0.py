"""Stage A, step 3: the order-0 gate (CPU, no network).

    s2_order0.py [WORKERS]

The adaptive order-0 code of experiment 03 (lobzip.nn.evaluate.order0_bits: one frequency table per
slot, or per (message type, slot), empty at the start of every symbol-day and updated after each
message) over the v1 tokens, the "p" tokens (pmove) and the "pcl" tokens (pmove, pcache, lcache) of
the whole validation day, all 24 symbols. Ideal codelengths, cold. The three message classes are
defined once, from the v1 tokens, so every schema is summed over the same messages:

    replace     type U
    far add     an add whose v1 poff is 253 or 254 (price outside -32..220 ticks)
    deep ref    v1 lesc active (order named by position at level 63 or deeper)

The gate of research/06, test 1: the panel's price bits on replaces near 0.18 bpm with pmove.
Writes runs/order0_gate.json.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, VAL, WHOLE_DAY, write_json
from lobzip import data
from lobzip.nn import prep, tokens as T
from lobzip.nn.evaluate import group_bits, order0_bits

SCHEMAS = (("v1", None), ("p", "p"), ("pcl", "pcl"))
G_PRICE, G_REF = T.G_PRICE, T.G_REF


def classes(tok1):
    """The three message classes of a symbol-day, from its v1 tokens."""
    tok1 = np.asarray(tok1)
    return {"replace": tok1[:, T.S_TYPE] == 6,
            "far_add": (tok1[:, T.S_SIDE] >= 0) & (tok1[:, T.S_POFF] >= T.POFF_NEG),
            "deep_ref": tok1[:, T.S_LESC] >= 0}


def one(sym):
    z1 = prep.load_tokens(sym, VAL)
    cls = classes(z1["tok"])
    out = {"n": len(z1["tok"]), "counts": {k: int(v.sum()) for k, v in cls.items()}}
    for name, variant in SCHEMAS:
        z = z1 if variant is None else prep.load_tokens(sym, VAL, variant=variant)
        tok, raw = np.asarray(z["tok"]), np.asarray(z["rawbits"])
        for mode, by_type in (("order0", False), ("order0_by_type", True)):
            bits = group_bits(order0_bits(tok, by_type=by_type), raw).astype(np.float64)
            out[f"{name}.{mode}"] = {"groups": bits.sum(0).tolist(),
                                     "price_on_replace": float(bits[cls["replace"], G_PRICE].sum()),
                                     "price_on_far_add": float(bits[cls["far_add"], G_PRICE].sum()),
                                     "ref_on_deep_ref": float(bits[cls["deep_ref"], G_REF].sum())}
    return sym, out


if __name__ == "__main__":
    workers = min(int(sys.argv[1]) if len(sys.argv) > 1 else 4, 4)
    with ProcessPoolExecutor(workers) as ex:
        per = dict(ex.map(one, data.PANEL))
    N = sum(v["n"] for v in per.values())
    keys = [k for k in per["INTC"] if "." in k]
    panel = {"messages": N, "shares": {c: sum(v["counts"][c] for v in per.values()) / N for c in ("replace", "far_add", "deep_ref")}}
    for k in keys:
        g = np.sum([v[k]["groups"] for v in per.values()], 0) / N
        panel[k] = {"total": float(g.sum()), "groups": dict(zip(T.GROUPS, g.tolist())),
                    **{c: sum(v[k][c] for v in per.values()) / N for c in ("price_on_replace", "price_on_far_add", "ref_on_deep_ref")}}
    by_symbol = {s: {k: {"total": sum(per[s][k]["groups"]) / per[s]["n"],
                         **{c: per[s][k][c] / per[s]["n"] for c in ("price_on_replace", "price_on_far_add", "ref_on_deep_ref")}}
                     for k in keys} for s in data.PANEL}
    write_json(RUNS / "order0_gate.json", {"date": VAL, "accounting": "ideal codelength of an adaptive order-0 code, cold, per symbol-day; bits per message of the panel (by_symbol: of the symbol)",
                                          "panel": panel, "by_symbol": by_symbol, "per_symbol_sums": per})
    print("messages", N, panel["shares"])
    print(f"{'':24s}" + "".join(f"{k:>22s}" for k in keys))
    for c in ("total", "price_on_replace", "price_on_far_add", "ref_on_deep_ref"):
        print(f"{c:24s}" + "".join(f"{panel[k][c]:22.4f}" for k in keys))
    for g in ("price", "size", "ref"):
        print(f"{'group ' + g:24s}" + "".join(f"{panel[k]['groups'][g]:22.4f}" for k in keys))
    for s in WHOLE_DAY:
        print(f"{s + ' total':24s}" + "".join(f"{by_symbol[s][k]['total']:22.4f}" for k in keys))
