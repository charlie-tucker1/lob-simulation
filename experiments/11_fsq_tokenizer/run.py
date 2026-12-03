# Author: Claude Code, 2026-12-01
"""Experiment 11: a small test of an FSQ message code against the slot-by-slot baseline.

    run.py train --name NAME [--baseline | --levels 5,5,5] [--size S] [--seed 0] ...
    run.py score --name NAME            the validation panel sample (2019-12-30, one block in 4, bf16)
    run.py all   --name NAME ...        train, then score
    run.py collect                      runs/*.json -> results.json

Every GPU command is meant to be run as `flock data/gpu.lock ./.venv/bin/python run.py ...`.
A run's weights and state live in data/fsq11/runs/NAME (large, not in git); its numbers in
experiments/11_fsq_tokenizer/runs/NAME.json. `train` is resumable: the same command continues
from the state file. The test day is never opened: the two pools below are the three train days
and the validation day, nothing else.

The recipe is the baseline's (experiments/08_scale_up, section 13): 32 windows of 128 messages
per step, lr 1e-3 (S) or 6e-4 (M), 100 warm-up steps, cosine decay to a tenth, the weights after
the LAST step. The training loop is lobzip.scale.trainer.train_resumable, unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

TRAIN_POOL = "train_u24_3d_7d520007_v2pcl"    # 24 symbols x 3 train days, schema v2 pcl (08 README 13.2 a)
VAL_POOL = "val_u24_1d_010c064d_v2pcl"        # 24 symbols, 2019-12-30, with rawbits / ts / chg
VAL_DATE = "2019-12-30"
RUNS_DATA = ROOT / "data" / "fsq11" / "runs"
RUNS_JSON = HERE / "runs"
N_CTX = 128
BLOCK = 16384                                  # the scoring block of lobzip.scale.score
SIZES = {"S": dict(d_model=128, n_layer=4, n_head=4, d_head=128, d_feat=4),
         "M": dict(d_model=256, n_layer=6, n_head=8, d_head=256, d_feat=8)}
THIS = "experiments/11_fsq_tokenizer/run.py"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def update_json(path, **new):
    obj = read_json(path, {})
    obj.update(new)
    write_json(path, obj)
    return obj


def setup_torch(device="cuda"):
    import torch
    if device == "cpu":                               # the fallback when the shared GPU has a long queue: float32,
        torch.set_num_threads(int(os.environ.get("FSQ11_THREADS", "4")))      # at most 4 threads
        return
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = True      # as experiments/08_scale_up/job.py
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)


def weights_fingerprint(model):
    """SHA-256 over names and values of the weights (the rule of experiments/08_scale_up/job.py)."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode() + b"\0" + v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- models

def model_config(a):
    """What defines a run's network, from the command line."""
    levels = [] if (a.baseline or not a.levels or a.levels == "none") else [int(v) for v in a.levels.split(",")]
    return {"baseline": bool(a.baseline), "size": a.size, "seed": a.seed, "levels": levels, "prior": a.prior,
            "dec_hidden": bool(a.dec_hidden), "n_block": a.n_block, "rate_weight": a.rate_weight,
            "rate_temp": a.rate_temp, "enc_book": not a.enc_slots_only,
            "nograd_slots": [v for v in a.nograd_slots.split(",") if v], "dec_embed": a.dec_embed,
            "hand_slots": [v for v in a.hand_slots.split(",") if v],
            "enc_groups": [g.split(",") for g in GROUP_PRESETS.get(a.enc_groups, a.enc_groups).split("|") if g],
            "aux_slots": a.aux_slots, "enc_from": a.enc_from, "device": a.device}


# "FSQ per field": which slots feed which code dimension (--enc-groups NAME, or "a,b|c|d,e" written out).
# The low bits of the time gap, the MPID and the print flag are in no group: they never enter the code.
GROUP_PRESETS = {
    "fields5": "type|dt_oct|side,ptr,rside,level,lcache,lesc,rank,resc|szeq,size,size_m|pmove,poff,pcache,pesc,pcents,sub",
    "fields3": "type|dt_oct|side,ptr,rside,level,lcache,lesc,rank,resc,szeq,size,size_m,pmove,poff,pcache,pesc,pcents,sub",
}


# settings added after the first runs were made, with the value those runs had
LATER_DEFAULTS = {"enc_book": True, "nograd_slots": [], "dec_embed": "", "hand_slots": [], "enc_groups": [],
                  "aux_slots": 0.0, "enc_from": "", "device": "cuda"}


def new_model(mc):
    """The untrained network of a run. The baseline is built exactly as job.py builds it (seed,
    then LobModel), so the same seed gives the same initial weights as the reference run."""
    import torch
    from lobzip.nn.fsq import FsqConfig, FsqModel
    from lobzip.nn.model import Config, LobModel
    cfg = Config(n_ctx=N_CTX, use_l2=True, use_l3=True, n_symbols=0, schema="v2", variant="pcl", pos="index",
                 **SIZES[mc["size"]])
    torch.manual_seed(mc["seed"])
    device = mc.get("device", "cuda")
    if mc["baseline"]:
        return LobModel(cfg).to(device)
    fcfg = FsqConfig(levels=tuple(mc["levels"]), prior=mc["prior"], dec_hidden=mc["dec_hidden"],
                     n_block=mc["n_block"], rate_weight=mc["rate_weight"], rate_temp=mc["rate_temp"],
                     enc_book=mc.get("enc_book", True), nograd_slots=tuple(mc.get("nograd_slots", ())),
                     dec_embed=mc.get("dec_embed", ""), hand_slots=tuple(mc.get("hand_slots", ())),
                     enc_groups=tuple(tuple(g) for g in mc.get("enc_groups", ())),
                     aux_slots=mc.get("aux_slots", 0.0), enc_frozen=bool(mc.get("enc_from")))
    model = FsqModel(cfg, fcfg)
    if mc.get("enc_from"):                         # stage two: the tokenizer of an earlier run, fixed
        ck = torch.load(RUNS_DATA / mc["enc_from"] / f"{mc['enc_from']}.pt", map_location="cpu", weights_only=False)
        model.load_encoder(ck["state"])
    return model.to(device)


def panel_picks(td, date):
    """Three fixed spans of 2,048 messages per panel symbol (the rule of job.py's training checks)."""
    from lobzip import data
    from lobzip.scale.score import fixed_spans
    where = {tuple(p): i for i, p in enumerate(td.pairs)}
    return [(where[(s, date)], fixed_spans(int(td.rows[where[(s, date)]]) - 1)) for s in data.PANEL]


def spans_check(td, picks):
    """model -> bits per message over the picked spans, WITHOUT raw bits: slot bits for the
    baseline, slot bits + code bits for an FSQ model. Logged during training, chooses nothing."""
    from lobzip.nn.fsq import day_cols

    def check(model):
        tot, n = 0.0, 0
        for day, spans in picks:
            for lo, hi in spans:
                cols = day_cols(model, td, day, lo, hi)
                tot += float(cols.sum())
                n += len(cols)
        return tot / max(n, 1)
    return check


# ----------------------------------------------------------------------------- train

def cmd_train(a):
    import torch
    from lobzip.scale.pool import PoolData
    from lobzip.scale.trainer import train_resumable
    setup_torch(a.device)
    out = RUNS_JSON / f"{a.name}.json"
    run_dir = RUNS_DATA / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    steps = a.message_steps // (a.batch * N_CTX)
    mc = model_config(a)
    config = {"name": a.name, **mc, "message_steps": a.message_steps, "steps": steps, "batch": a.batch,
              "n_ctx": N_CTX, "lr": a.lr, "warmup": 100, "keep": "final", "checks": a.checks,
              "amp": "bf16" if a.device == "cuda" else "none (float32 on the CPU)",
              "train_pool": TRAIN_POOL, "schema": "v2", "variant": "pcl"}
    old = read_json(out, {}).get("config")
    if old is not None and {**LATER_DEFAULTS, **old} != config:
        raise SystemExit(f"run {a.name} exists with other settings: use another --name\n  old {old}\n  new {config}")
    if (run_dir / f"{a.name}.pt").exists() and "train" in read_json(out, {}):
        say(f"already trained: {a.name}")
        return
    update_json(out, config=config)
    td = PoolData(TRAIN_POOL)                       # memory-mapped, as the reference run read it
    vd = PoolData(VAL_POOL)
    model = new_model(mc)
    init = weights_fingerprint(model)
    n_params = sum(p.numel() for p in model.parameters())
    say(f"=== {a.name}: {'baseline' if mc['baseline'] else 'code ' + str(mc['hand_slots'] or mc['levels'])} {a.size} "
        f"({n_params:,} parameters), {steps:,} steps of {a.batch} x {N_CTX}, lr {a.lr}, seed {a.seed}")
    check = spans_check(vd, panel_picks(vd, VAL_DATE))
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    done, info = train_resumable(model, td, steps, a.batch, a.lr, run_dir / "state.pt", warmup=100, seed=a.seed,
                                 check=check, check_every=max(steps // a.checks, 1), keep_best=False,
                                 time_limit=None, save_every_sec=120.0, log=say, prefetch=4, loader_threads=4)
    assert done
    save_checkpoint(model, run_dir / f"{a.name}.pt", mc)
    update_json(out, train={**info, "params": n_params, "init_sha256": init,
                            "messages_per_sec": round(info["messages_seen"] / info["train_sec"]),
                            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "cuda" else None,
                            "on_battery": on_battery(), "script": THIS,
                            "curve_note": "val_bpm = validation panel spans, model part only (slot bits + code "
                                          "bits, no raw bits), bf16; train_sec includes the checks"})
    say(f"{a.name}: trained in {info['train_sec']:.0f} s ({info['messages_seen'] / info['train_sec']:,.0f} messages/s)")


def on_battery():
    try:
        return any(p.read_text().strip() == "Discharging" for p in Path("/sys/class/power_supply").glob("BAT*/status"))
    except OSError:
        return None


def save_checkpoint(model, path, mc):
    from lobzip.nn.fsq import save_fsq
    from lobzip.nn.model import save_model
    if mc["baseline"]:
        save_model(model, path, {"config": mc})
    else:
        save_fsq(model, path, {"config": mc})


def load_checkpoint(name, device="cuda"):
    from lobzip.nn.fsq import load_fsq
    from lobzip.nn.model import load_model
    path = RUNS_DATA / name / f"{name}.pt"
    mc = read_json(RUNS_JSON / f"{name}.json")["config"]
    return (load_model(path, device) if mc["baseline"] else load_fsq(path, device)), mc


# ----------------------------------------------------------------------------- score

def score_model(model, vd, every, with_codes, codes_dir=None):
    """The panel sample: for each of the 24 symbols one block of 16,384 messages in `every`
    (blocks 0, every, 2 every, ...), bf16. Returns per-symbol sums of bits (8 reporting groups of
    slot bits + raw bits; the 23 slots; the code's digits; the raw bits alone)."""
    import numpy as np
    from lobzip import data
    from lobzip.nn.evaluate import group_bits
    from lobzip.nn.fsq import day_cols
    where = {tuple(p): i for i, p in enumerate(vd.pairs)}
    n_slots = vd.tok.shape[1]
    per = {}
    for sym in data.PANEL:
        day = where[(sym, VAL_DATE)]
        ex = vd.extras(day)
        n = int(vd.rows[day]) - 1
        raw = np.asarray(ex["rawbits"])
        t0 = time.time()
        acc = {"n": 0, "groups": np.zeros(8), "slots": np.zeros(n_slots), "code": None, "raw_groups": np.zeros(8)}
        codes = []
        for lo in range(0, n, every * BLOCK):
            hi = min(lo + BLOCK, n)
            got = day_cols(model, vd, day, lo, hi, with_codes=with_codes)
            cols, c = got if with_codes else (got, None)
            acc["n"] += hi - lo
            acc["groups"] += group_bits(cols[:, :n_slots], raw[lo:hi]).sum(0, dtype=np.float64)
            acc["slots"] += cols[:, :n_slots].sum(0, dtype=np.float64)
            acc["raw_groups"] += raw[lo:hi].sum(0, dtype=np.float64)
            if cols.shape[1] > n_slots:
                d = cols[:, n_slots:].sum(0, dtype=np.float64)
                acc["code"] = d if acc["code"] is None else acc["code"] + d
            if with_codes:
                codes.append(c)
        if with_codes and codes_dir is not None:
            codes_dir.mkdir(parents=True, exist_ok=True)
            np.save(codes_dir / f"{sym}.npy", np.concatenate(codes))
        per[sym] = {"n": acc["n"], "sec": round(time.time() - t0, 1),
                    **{k: (None if acc[k] is None else acc[k].tolist()) for k in ("groups", "slots", "code", "raw_groups")}}
    return per


def panel_summary(per, slot_names):
    """Bits per message over all scored messages of the panel (weighted by messages)."""
    import numpy as np
    from lobzip.nn import tokens as T
    n = sum(r["n"] for r in per.values())

    def mean(key):
        return (np.sum([r[key] for r in per.values()], 0) / n).tolist()
    groups, raw = mean("groups"), mean("raw_groups")
    has_code = next(iter(per.values()))["code"] is not None
    code = mean("code") if has_code else []
    out = {"symbols": len(per), "n": int(n),
           "total": round(sum(groups) + sum(code), 5),
           "code": round(sum(code), 5),
           "slots_given_code": round(sum(groups) - sum(raw), 5),
           "raw": round(sum(raw), 5),
           "groups": dict(zip(T.GROUPS, [round(v, 5) for v in groups])),
           "raw_groups": dict(zip(T.GROUPS, [round(v, 5) for v in raw])),
           "code_digits": [round(v, 5) for v in code],
           "slots": dict(zip(slot_names, [round(v, 5) for v in mean("slots")]))}
    return out


def cmd_score(a):
    setup_torch(a.device)
    from lobzip.scale.pool import PoolData
    out = RUNS_JSON / f"{a.name}.json"
    key = f"score_every{a.every}"
    if key in read_json(out, {}) and not a.again:
        say(f"already scored: {a.name}")
        return
    model, mc = load_checkpoint(a.name, a.device)
    vd = PoolData(VAL_POOL)
    with_codes = (not mc["baseline"]) and model.n_dim > 0
    arithmetic = ("bf16 autocast with TF32 matrix products" if a.device == "cuda" else "float32 on the CPU")
    t0 = time.time()
    per = score_model(model, vd, a.every, with_codes, RUNS_DATA / a.name / f"codes_every{a.every}")
    panel = panel_summary(per, model.sch.slot_names)
    update_json(out, **{key: {
        "panel": panel, "per_symbol_total": {s: round((sum(r["groups"]) + sum(r["code"] or [])) / r["n"], 5)
                                             for s, r in per.items()},
        "sec": round(time.time() - t0, 1), "script": THIS,
        "accounting": f"ideal codelength, Track B, frozen weights, {arithmetic}, "
                      f"validation day {VAL_DATE}, one block of 16,384 messages in {a.every} per symbol. "
                      "total = code (prior bits of the code) + slots_given_code (decoder bits of the 23 slots) + raw "
                      "(bits the tokenizer sends unmodelled). groups = slot bits + raw bits by reporting group; "
                      "the code's bits are not in any group."}})
    say(f"{a.name}: panel sample {panel['total']:.4f} bpm over {panel['n']:,} messages = code {panel['code']:.4f} "
        f"+ slots {panel['slots_given_code']:.4f} + raw {panel['raw']:.4f}")


def cmd_all(a):
    cmd_train(a)
    import gc
    import torch
    gc.collect()
    if a.device == "cuda":
        torch.cuda.empty_cache()
    cmd_score(a)


def cmd_collect(a):
    """All runs' numbers in one file, with the script that made each part."""
    res = {"made_by": f"{THIS} collect (from runs/*.json; each part names its own script)", "runs": {}}
    for f in sorted(RUNS_JSON.glob("*.json")):
        res["runs"][f.stem] = read_json(f)
    for f in sorted(HERE.glob("extra_*.json")):       # checks, reference comparisons, usage tables
        res[f.stem[len("extra_"):]] = read_json(f)
    write_json(HERE / "results.json", res)
    say(f"results.json: {len(res['runs'])} runs")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def train_args(q):
        q.add_argument("--name", required=True)
        q.add_argument("--baseline", action="store_true", help="the slot-by-slot model of lobzip.nn.model, no code")
        q.add_argument("--levels", default="", help="FSQ levels, e.g. 5,5,5; 'none' = no code (control a)")
        q.add_argument("--prior", default="ar", choices=["ar", "joint"])
        q.add_argument("--dec-hidden", action="store_true", help="control b: the decoder also sees the hidden state")
        q.add_argument("--n-block", type=int, default=2)
        q.add_argument("--rate-weight", type=float, default=0.0)
        q.add_argument("--rate-temp", type=float, default=0.5)
        q.add_argument("--enc-slots-only", action="store_true", help="the encoder reads the 23 slots only")
        q.add_argument("--nograd-slots", default="", help="slot names whose bits do not train the encoder, e.g. dt_m1,dt_m2")
        q.add_argument("--dec-embed", default="", choices=["", "hard", "soft"], help="decoder also gets a vector per digit value")
        q.add_argument("--hand-slots", default="", help="no FSQ: the code is these slots, e.g. type,dt_oct")
        q.add_argument("--enc-groups", default="", help="FSQ per field: a preset (fields5, fields3) or 'a,b|c|d' slot groups, one per digit")
        q.add_argument("--aux-slots", type=float, default=0.0, help="training only: the transformer also predicts the 23 slots (loss weight)")
        q.add_argument("--enc-from", default="", help="two stages: take the encoder of this finished run and keep it fixed")
        q.add_argument("--size", default="S", choices=list(SIZES))
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--lr", type=float, default=1e-3)
        q.add_argument("--batch", type=int, default=32)
        q.add_argument("--message-steps", type=int, default=8144250)
        q.add_argument("--checks", type=int, default=12)
        q.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                       help="cpu = the slow fallback: float32 instead of bf16, 4 threads; say so wherever its number is quoted")

    def score_args(q):
        q.add_argument("--every", type=int, default=4)
        q.add_argument("--again", action="store_true")

    q = sub.add_parser("train")
    train_args(q)
    q = sub.add_parser("score")
    q.add_argument("--name", required=True)
    q.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    score_args(q)
    q = sub.add_parser("all")
    train_args(q)
    score_args(q)
    sub.add_parser("collect")
    a = p.parse_args(argv)
    return {"train": cmd_train, "score": cmd_score, "all": cmd_all, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
