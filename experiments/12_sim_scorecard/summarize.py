# Author: Claude Code, 2026-12-01
"""Per-label summary over symbols, from results.json: results.json key `summary`.

    ../../.venv/bin/python summarize.py

summary.<label> = {symbols: {SYM: {l1_mean, w1_mean, l1_median, n_windows}}, n_symbols,
l1_mean_over_symbols, w1_mean_over_symbols}. INTC is read from scores.<label> (where it always
was), every other symbol from by_symbol.<SYM>.scores.<label>. A mean over symbols is the plain
mean of the per-symbol means: compare two labels only over the same list of symbols
(`symbols_key` names the list).
"""
from __future__ import annotations

import json

from common import HERE, SYMBOL, log, update_results


def build(res):
    per = {}                                               # label -> {symbol: short scores}
    for label, v in res.get("scores", {}).items():
        if not v.get("smoke"):
            per.setdefault(label, {})[SYMBOL] = v
    for sym, d in res.get("by_symbol", {}).items():
        for label, v in d.get("scores", {}).items():
            if not v.get("smoke"):
                per.setdefault(label, {})[sym] = v
    out = {}
    for label, d in sorted(per.items()):
        syms = sorted(d)
        out[label] = {"symbols": {s: {"l1_mean": d[s]["l1_mean"], "w1_mean": d[s]["w1_mean"],
                                      "l1_median": d[s]["l1_median"], "n_windows": d[s]["n_windows"]} for s in syms},
                      "n_symbols": len(syms), "symbols_key": " ".join(syms),
                      "l1_mean_over_symbols": sum(d[s]["l1_mean"] for s in syms) / len(syms),
                      "w1_mean_over_symbols": sum(d[s]["w1_mean"] for s in syms) / len(syms),
                      "script": "summarize.py"}
    return out


def main():
    res = json.loads((HERE / "results.json").read_text())
    out = build(res)
    update_results("summary", out)
    return out


if __name__ == "__main__":
    out = main()
    for label, v in out.items():
        if v["n_symbols"] > 1:
            log(f"{label}: {v['n_symbols']} symbols, mean L1 {v['l1_mean_over_symbols']:.4f}, mean W1 {v['w1_mean_over_symbols']:.4f}")
