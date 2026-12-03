"""time_bits.py: how many bits of a time gap carry structure? (validation day, all 24 symbols)

A model-free check that complements the `mant` ablation. For each symbol the gaps dt > 0 are
split into octaves (2^k <= dt < 2^(k+1)). Within an octave the top m mantissa bits are coded
with an adaptive order-0 code (KT estimator, one table per octave, learned from zero on that
day), the remaining bits cost 1 bit each. The KT codelength has a closed form in the final
counts, so no loop is needed, and it is a causal codelength (ideal, cold): it includes the cost
of learning the table. If the total falls when m grows, those bits carry structure that a day
is long enough to learn; when it rises, the extra bits are noise at this sample size.

The same test is applied to the LOW bits of the gap and of the timestamp itself, and to the
timestamp modulo 1000 ns and modulo 1,000,000 ns (would reveal a clock with coarser steps).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln

from lobzip import data

LN2 = np.log(2.0)


def kt_bits(counts):
    """Codelength in bits of a sequence with these symbol counts under the KT (add-1/2) code."""
    c = np.asarray(counts, np.float64)
    k, n = len(c), c.sum()
    return float((gammaln(n + k / 2) - gammaln(k / 2) - (gammaln(c + 0.5) - gammaln(0.5)).sum()) / LN2)


def one(sym, date):
    ts = data.load_stream(sym, date)["ts"]
    dt = np.diff(ts, prepend=0)
    n = len(dt)
    pos = dt[dt > 0]
    oc = np.floor(np.log2(pos.astype(np.float64))).astype(np.int64)
    oc = np.where(pos >> oc == 1, oc, np.where(pos >> (oc + 1) == 1, oc + 1, oc - 1))   # exact
    out = {"sym": sym, "n": n, "n_positive": int(len(pos)), "mean_mantissa_bits": float(oc.mean())}
    top = {}
    for m in range(0, 13):
        total = 0.0
        for k in np.unique(oc):
            x = pos[oc == k]
            mm = min(m, int(k))
            if mm == 0:
                total += k * len(x)
                continue
            sym_ = (x >> (k - mm)) - (1 << mm)                 # the top mm bits below the leading one
            total += kt_bits(np.bincount(sym_, minlength=1 << mm)) + (k - mm) * len(x)
        top[m] = total / n
    out["bits_per_message_with_top_m_modelled"] = top
    low = {}
    for m in (1, 2, 3, 4, 6, 8, 10):
        x = pos[oc >= m] & ((1 << m) - 1)
        low[m] = kt_bits(np.bincount(x, minlength=1 << m)) / max(len(x), 1)
    out["low_m_bits_of_gap_bits_each"] = low
    lowts = {}
    for m in (1, 2, 3, 4, 6, 8, 10):
        lowts[m] = kt_bits(np.bincount(ts & ((1 << m) - 1), minlength=1 << m)) / n
    out["low_m_bits_of_timestamp_bits_each"] = lowts
    out["timestamp_mod_1000_bits"] = kt_bits(np.bincount(ts % 1000, minlength=1000)) / n
    out["uniform_mod_1000_bits"] = float(np.log2(1000))
    out["timestamp_mod_1e6_div_1000_bits"] = kt_bits(np.bincount((ts % 1_000_000) // 1000, minlength=1000)) / n
    return out


if __name__ == "__main__":
    res = [one(s, data.VAL_DATE) for s in data.PANEL]
    n = sum(r["n"] for r in res)
    pooled = {"n": n,
              "bits_per_message_with_top_m_modelled": {m: sum(r["bits_per_message_with_top_m_modelled"][m] * r["n"] for r in res) / n
                                                       for m in range(13)},
              "timestamp_mod_1000_bits": sum(r["timestamp_mod_1000_bits"] * r["n"] for r in res) / n,
              "timestamp_mod_1e6_div_1000_bits": sum(r["timestamp_mod_1e6_div_1000_bits"] * r["n"] for r in res) / n,
              "low_m_bits_of_timestamp_bits_each": {m: sum(r["low_m_bits_of_timestamp_bits_each"][m] * r["n"] for r in res) / n
                                                    for m in (1, 2, 3, 4, 6, 8, 10)},
              "low_m_bits_of_gap_bits_each": {m: sum(r["low_m_bits_of_gap_bits_each"][m] * r["n_positive"] for r in res) /
                                              sum(r["n_positive"] for r in res) for m in (1, 2, 3, 4, 6, 8, 10)}}
    Path(__file__).with_name("time_bits.json").write_text(json.dumps({"date": data.VAL_DATE, "pooled": pooled, "symbols": res}, indent=1))
    print(json.dumps(pooled, indent=1))
    for r in res:
        if r["sym"] in ("INTC", "AMZN", "SPY", "SIRI"):
            print(r["sym"], {m: round(v, 4) for m, v in r["bits_per_message_with_top_m_modelled"].items()})
