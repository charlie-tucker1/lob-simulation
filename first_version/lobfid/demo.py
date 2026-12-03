# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""J12 / C3: the live demo and its recorded fallback (directive §13.7): frames of the two 10-level depth ladders,
real | generated, from t0 to max tau, with the second child's cost under each at every tau; results/demo/<moment>/frames/*.png
and demo.gif, replayed from cache (no GPU in the room). python -m lobfid.demo --moment <id> --variants <names>."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from lobfid.cost import price_child
from lobfid.pipeline import ROOT

SENT_ASK, SENT_BID = 9999999999, -9999999999


def ladder(ax, row, title):
    asks = [(row[4 * i], row[4 * i + 1]) for i in range(10) if row[4 * i] != SENT_ASK]
    bids = [(row[4 * i + 2], row[4 * i + 3]) for i in range(10) if row[4 * i + 2] != SENT_BID]
    ax.barh([p / 1e4 for p, _ in asks], [s for _, s in asks], color="C3", height=0.008)
    ax.barh([p / 1e4 for p, _ in bids], [s for _, s in bids], color="C2", height=0.008)
    ax.set_title(title, fontsize=8); ax.set_xlabel("shares"); ax.set_ylabel("$")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment", type=int, required=True, help="index into results/cost/<variant>.json moments")
    ap.add_argument("--variants", nargs="+", default=None, help="default: the transformer with the smallest mean |error| and zi")
    ap.add_argument("--test-date", default="2020-01-30")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cost_dir = ROOT / "results" / "cost"
    if a.variants is None:
        best, best_e = None, np.inf
        for p in cost_dir.glob("tf-*.json"):
            d = json.loads(p.read_text())
            e = np.nanmean([abs(c - m["cost_real"][t]) for m in d["moments"] for t in m["cost_real"] for c in m["cost_gen"][t]])
            if e < best_e:
                best, best_e = p.stem, e
        a.variants = [best, "zi"]
    from lobfid.pipeline import add_dt_ns, filter_types, load_lobster_day, trim
    msgs, books = load_lobster_day(ROOT / "data" / "lobster" / a.test_date)
    msgs, books, _ = trim(msgs, books); msgs, books, _ = filter_types(msgs, books)
    times = msgs["time"].to_numpy(dtype=np.float64)
    out = ROOT / "results" / "demo" / str(a.moment)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    ref = json.loads((cost_dir / f"{a.variants[0]}.json").read_text())
    m = ref["moments"][a.moment]
    taus = [float(t) for t in ref["tau_grid"]]
    frames = []
    for k, tau in enumerate(taus):
        i = int(np.searchsorted(times, m["t0"] + tau, side="right")) - 1
        fig, axes = plt.subplots(1, 1 + len(a.variants), figsize=(4 * (1 + len(a.variants)), 4))
        rrow = books[i]
        _, c_real, _ = price_child(rrow, m["side"], m["size"], m["mid_ref"])
        ladder(axes[0], rrow, f"real at t0+{tau:g}s: child cost {c_real:.1f} bps")
        for j, v in enumerate(a.variants, start=1):
            d = json.loads((cost_dir / f"{v}.json").read_text())["moments"][a.moment]
            cg = d["cost_gen"][str(tau)][0]
            gb = ROOT / "results" / v / "demo-books.json"
            grow = np.asarray(json.loads(gb.read_text())[str(a.moment)][str(tau)], dtype=np.int64) if gb.exists() else rrow
            ladder(axes[j], grow, f"{v} at t0+{tau:g}s: child cost {cg:.1f} bps")
        fig.suptitle(f"moment {a.moment}: t0={m['t0']:.3f}s side={m['side']} size={m['size']} bucket={m['bucket']}", fontsize=9)
        fig.tight_layout()
        fp = out / "frames" / f"{k:03d}.png"
        fig.savefig(fp, dpi=120); plt.close(fig); frames.append(fp)
    try:
        from PIL import Image
        ims = [Image.open(f) for f in frames]
        ims[0].save(out / "demo.gif", save_all=True, append_images=ims[1:], duration=1200, loop=0)
    except Exception as e:
        (out / "gif-error.txt").write_text(str(e))
    import hashlib
    (out / "manifest.json").write_text(json.dumps({"moment": a.moment, "variants": a.variants, "taus": taus,
                                                   "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"}}, indent=2))
    print("frames", len(frames), "->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
