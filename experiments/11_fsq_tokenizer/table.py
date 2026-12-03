# Author: Claude Code, 2026-12-01
"""The tables of the README, from results.json (run `run.py collect` first).

    ./.venv/bin/python experiments/11_fsq_tokenizer/table.py [NAME ...]      (CPU only; no names = all runs)

Prints markdown: one row per run with total bits per message of the validation panel sample,
the split code / slots given the code / raw, the reporting groups (slot bits + raw bits; the
code's bits belong to no group), parameters, training speed, and code usage when usage.py has
been run for it.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ("time", "type", "side", "price", "size", "ref")


def describe(c):
    if c["baseline"]:
        return "baseline (slot by slot from h)"
    bits = []
    if c.get("hand_slots"):
        bits.append("hand code: " + " ".join(c["hand_slots"]))
    elif c["levels"]:
        bits.append("FSQ " + "x".join(str(v) for v in c["levels"]))
    else:
        bits.append("no code")
    if c["dec_hidden"]:
        bits.append("decoder sees h")
    if c.get("enc_groups"):
        bits.append(f"one digit per field group ({len(c['enc_groups'])} groups)")
    elif c["levels"] and not c.get("enc_book", True):
        bits.append("encoder: slots only")
    if c.get("dec_embed"):
        bits.append(f"decoder lookup ({c['dec_embed']})")
    if c.get("nograd_slots"):
        bits.append("no encoder gradient from " + " ".join(c["nograd_slots"]))
    if c["rate_weight"]:
        bits.append(f"rate gradient {c['rate_weight']:g} (temp {c['rate_temp']:g})")
    if c.get("aux_slots"):
        bits.append("transformer also trained on the slots")
    if c.get("enc_from"):
        bits.append(f"encoder fixed, from {c['enc_from']}")
    if c["prior"] == "joint" and c["levels"]:
        bits.append("one softmax")
    return ", ".join(bits)


def main():
    res = json.loads((HERE / "results.json").read_text())
    names = sys.argv[1:] or list(res["runs"])
    print("| run | what | size | parameters | total | code | slots given code | raw | " + " | ".join(GROUPS)
          + " | codes used | perplexity | train messages/s |")
    print("|---|---|---|---:|---:|---:|---:|---:|" + "---:|" * len(GROUPS) + "---:|---:|---:|")
    for name in names:
        r = res["runs"][name]
        if "score_every4" not in r:
            continue
        p, c, t = r["score_every4"]["panel"], r["config"], r["train"]
        u = res.get(f"usage_{name}")
        used = f"{u['codes_used']:,} of {u['codes']:,}" if u else ""
        perp = f"{u['perplexity']:,.0f}" if u else ""
        print(f"| {name} | {describe(c)} | {c['size']} | {t['params']:,} | {p['total']:.3f} | {p['code']:.3f} | "
              f"{p['slots_given_code']:.3f} | {p['raw']:.3f} | " + " | ".join(f"{p['groups'][g]:.3f}" for g in GROUPS)
              + f" | {used} | {perp} | {t['messages_per_sec']:,} |")


if __name__ == "__main__":
    main()
