# Author: Claude Code, 2026-12-01
"""results.json -> tables.md: floors and the clock ratio by depth for every label, the floor itself, the checks.

    ./.venv/bin/python experiments/14_long_scorecard/make_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    res = json.loads((HERE / "results.json").read_text())
    out = [f"# Long-rollout scorecard: tables (from results.json of {res['made']})", ""]
    for set_name, spec in res["sets"].items():
        depths = [str(d) for d in spec["depths"]]
        out += [f"## Set `{set_name}`: {spec['n_stocks']} stocks, {spec['n_starts']} starts, depths {', '.join(f'{int(d):,}' for d in depths)}", "",
                "Stocks (starts): " + ", ".join(f"{s} {n}" for s, n in spec["stocks"].items()), "",
                "Distance from real **in floors** (1.0 = a second real sample), by messages already generated:", "",
                "| label | " + " | ".join(f"{int(d):,}" for d in depths) + " |", "|---|" + "---:|" * len(depths)]
        rows_t, rows_n, rows_s = [], [], []
        for label, e in res["labels"].items():
            if set_name not in e or label == "real_floor":
                continue
            cells = e[set_name]
            mark = lambda d: "" if d not in cells or not cells[d]["missing_stocks"] else f" ({cells[d]['n_stocks']} stocks)"
            out.append(f"| `{label}` | " + " | ".join((fmt(cells[d]["floors"]) + mark(d)) if d in cells else "-" for d in depths) + " |")
            rows_t.append(f"| `{label}` | " + " | ".join(fmt(cells[d]["time_ratio"]) if d in cells else "-" for d in depths) + " |")
            rows_n.append(f"| `{label}` | " + " | ".join(fmt(cells[d].get("floors_without_clock_statistics")) if d in cells else "-" for d in depths) + " |")
            if any(cells[d].get("starts_without_a_block") for d in cells):
                rows_s.append(f"| `{label}` | " + " | ".join(str(cells[d].get("starts_without_a_block", 0)) if d in cells else "-" for d in depths) + " |")
        head = ["| label | " + " | ".join(f"{int(d):,}" for d in depths) + " |", "|---|" + "---:|" * len(depths)]
        out += ["", "The same from the 20 statistics that do not read the clock (without log_inter_arrival_time, log_time_to_cancel, vol_per_min):", ""] + head + rows_n
        if rows_s:
            out += ["", "Starts without a block at that depth (their rollout was stopped by the sampler; the label is scored on the others):", ""] + head + rows_s
        rows_o = [f"| `{label}` | " + " | ".join(f"{e[set_name][d]['one_sided_book_rows']} / {e[set_name][d]['blocks_with_clock_past_16h']}" if d in e[set_name] else "-" for d in depths) + " |"
                  for label, e in res["labels"].items() if set_name in e and not label.startswith("real_")
                  and any(e[set_name][d]["one_sided_book_rows"] or e[set_name][d]["blocks_with_clock_past_16h"] for d in e[set_name])]
        if rows_o:
            out += ["", f"Book rows with an empty side (of {spec['n_starts']} x 400 per depth) / blocks whose simulated clock is past 16:00 (of {spec['n_starts']}); labels with none are left out:", ""] + head + rows_o
        fl = res["floor"].get(set_name, {})
        if fl:
            out += ["", "The floor itself (mean L1 of the second real sample, mean over the set's stocks) and a model's raw mean L1 for scale:", "",
                    "| | " + " | ".join(f"{int(d):,}" for d in depths) + " |", "|---|" + "---:|" * len(depths),
                    "| floor (real_floor) | " + " | ".join(fmt(sum(fl[d].values()) / len(fl[d]), 4) if d in fl else "-" for d in depths) + " |"]
            for label, e in res["labels"].items():
                if set_name in e and label not in ("real_floor",):
                    out.append(f"| `{label}` mean L1 | " + " | ".join(fmt(e[set_name][d]["l1_mean"], 4) if d in e[set_name] else "-" for d in depths) + " |")
        out += ["", "Simulated / real market time of the block's 400 messages (geometric mean over stocks of the ratio of medians over starts; 1 = the real clock):", "",
                "| label | " + " | ".join(f"{int(d):,}" for d in depths) + " |", "|---|" + "---:|" * len(depths)] + rows_t + [""]
    out += ["## Checks", "", "```", json.dumps(res.get("checks", {}), indent=1)[:6000], "```", ""]
    (HERE / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:60]))


if __name__ == "__main__":
    main()
