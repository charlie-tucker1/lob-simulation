# Author: Claude Code, 2026-12-01
"""Long rollouts with a DYNAMIC clock controller in the sampler (experiments/14_long_scorecard).

It sits next to cloud_sample_long.py (which is not changed and is imported for the start of a batch) and has
three modes:

    label (default)   the long scorecard's rollouts of the validation day 2019-12-30, written exactly as
                      cloud_sample_long.py writes them (OUT/<label>/<SYM>/rollouts_{main,deep}.npz, sample.json),
                      so that long_score.py scores them unchanged
        python cloud_sample_clock.py --ckpt F --pack-dir DIR --starts starts_long.json --out OUT \
               --label <run>_gov_seed0 --seed 0 --clock gov=1
    --tune SPEC       several clock settings side by side on TRAIN-DAY starts (2019-10-30, starts_train.json):
                      every start is sampled once per setting in one batch, nothing is kept but the clock
                      numbers (OUT/<tune name>.json). This is where gains and horizons are chosen.
        python cloud_sample_clock.py --ckpt F --pack-dir DIR --starts starts_train.json --out OUT \
               --label tune1_seed0 --tune "asis:none;tilt:tilt=0.056;gov:gov=1;p1:K=500,gain=0.05,b0=0.056"
    --legacy400       the 400-message scorecard's own windows (starts_all.json, 17 stocks) with a clock
                      setting, written as cloud_sample.py writes them (OUT/<label>/<SYM>/{rollouts.npz,sample.json})

A clock setting is a list key=value[,key=value...]:
    none                    the sampler as trained
    tilt=T                  the constant repair of api2.sample (time_tilt): odds of every time octave against the
                            one below x exp(T), for the whole rollout
    gov=1[,horizon=64,ref=400]
                            the EXISTING governor of api2.sample (clock_ref), copied line for line: each rollout
                            has a tilt b, 0 at the start, moved after every message by
                            (level - mean octave of the distribution just sampled from) / (spread * horizon),
                            level and spread = mean and variance of the time octave of the last `ref` real
                            messages before the start; b within +-0.1; octaves above 34 weigh as octave 34
    K=..,gain=..[,kp=0,b0=0,bmax=0.1,exp=0,w=1,L=4096]
                            the PACE controller (new here). It steers elapsed time. Each rollout keeps a tilt b,
                            applied like the governor's (octaves above 34 weigh as 34). After every message:
                                T    = the time the last K messages took (generated ones, and real ones before
                                       the start while fewer than K are generated). exp=1: the EXPECTED time
                                       under the distributions sampled from instead of the drawn gaps
                                goal = K x the real pace before the start: geometric blend, weight w on the
                                       time per message of the last K real messages, 1 - w on the last L
                                e    = log(goal / T), kept within +-2
                                I   += gain * e / K            (starts at b0, kept within +-bmax)
                                b    = I + kp * e              (kept within +-bmax)
                            so a clock that ran fast over the last K messages is slowed a little, and the
                            other way round; with gain g the tilt moves by g per e-fold of pace error held
                            for K messages.

Draws: the loop is cloud_sample_long.sample_long's (so api2.sample's) with the controllers added at the
time-octave slot. With setting `none` a rollout is the one cloud_sample_long gives, with `tilt=T` the one of
--time-tilt T, with `gov=1` the one api2.generate2(clock_governor=True) gives (check_sampler_clock.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_sample_long as C                             # noqa: E402

VAL_DAY, TRAIN_DAY = "2019-12-30", "2019-10-30"           # the only two days this script reads
HIST = 4096                                               # real messages kept before a start for the pace goal
E_MAX = 2.0
CLOSE_NS = 57_600 * 10**9
DEFAULTS = {"tilt": 0.0, "gov": 0, "horizon": 64, "ref": 400, "K": 0, "gain": 0.0, "kp": 0.0, "b0": 0.0, "bmax": 0.1,
            "exp": 0, "w": 1.0, "L": HIST}


def parse_setting(text):
    cfg = dict(DEFAULTS)
    text = (text or "none").strip()
    if text not in ("", "none"):
        for item in text.split(","):
            k, v = item.split("=")
            if k not in DEFAULTS:
                raise SystemExit(f"unknown clock setting {k!r}")
            cfg[k] = type(DEFAULTS[k])(float(v))
    if cfg["K"] and not 1 <= cfg["K"] <= HIST:
        raise SystemExit(f"K must be between 1 and {HIST}")
    if sum(bool(x) for x in (cfg["tilt"], cfg["gov"], cfg["K"])) > 1:
        raise SystemExit("one of tilt, gov, K per setting")
    return cfg


def prepare_symbol(api2, model, stream, positions, c, after=0, refs=(400,)):
    """cloud_sample_long.prepare_symbol plus what the controllers read of the real past: the time-octave level
    and spread before each start (the governor's reference, for each length in `refs`) and the times of the last
    HIST real messages. after > 0 also keeps the real times of the `after` messages behind each start (tune mode)."""
    T2 = api2.T2
    day = api2.Day2(model, stream)
    idx = np.asarray(positions, np.int64)
    if (idx < c + 1).any() or (idx > day.n).any():
        raise ValueError("every start needs `context` + 1 real messages before it")
    states = [day.state_at(int(p)) for p in idx]
    tok, ctx, feat = day.z["tok"], day.z["ctx"], day.z["feat"]
    rows = (idx - c)[:, None] + np.arange(c)[None, :]
    prev = rows - 1
    octs = tok[:, T2.S_DT_OCT].astype(np.float64)
    ts = np.asarray(stream["ts"], np.int64)
    back = np.maximum(idx[:, None] - 1 - np.arange(HIST, -1, -1)[None, :], 0)       # (W, HIST + 1): messages g0-1-HIST .. g0-1
    p = {"states": states, "tok_prev": tok[prev].copy(), "ctx_prev": ctx[prev].copy(), "feat": feat[rows].copy(), "rows": rows,
         "last_tok": tok[idx - 1].copy(), "last_ctx": ctx[idx - 1].copy(), "idx": idx,
         "oct_ref": {int(r): np.array([[octs[max(q - int(r), 0):q].mean(), octs[max(q - int(r), 0):q].var()] for q in idx]) for r in refs},   # generate2's reference
         "hist": ts[back].astype(np.float64), "avail": np.minimum(idx - 1, HIST)}
    if after:
        p["after"] = ts[(idx - 1)[:, None] + np.arange(after + 1)[None, :]]            # (W, after + 1): messages g0-1 .. g0+after-1
    return p


@torch.no_grad()
def start_many(model, prep, jobs):
    """cloud_sample_long.start_many with a COPY of each start's decoder state: the Stepper changes the states it is
    given, and here one start is continued by several streams (one per setting in tune mode)."""
    from lobzip.nn.stepper import make_stepper
    states = [prep[s]["states"][j].copy() for s, j in jobs]
    stp = make_stepper(model, states, sym=None, strict=True)
    cat = lambda k: np.stack([prep[s][k][j] for s, j in jobs])
    x = model.embed(stp._t(cat("tok_prev")), stp._t(cat("ctx_prev")), stp._t(cat("feat")), None)
    cache = model.new_cache(len(jobs))
    model._run(x, cache, stp._t(cat("rows").astype(np.float64)) if stp.rotary else None)
    stp.cache = cache
    stp.prev_tok[:] = cat("last_tok")
    stp.prev_ctx[:] = cat("last_ctx")
    stp.count[:] = cat("idx")
    return stp


def make_ctrl(prep, part, cfgs):
    """Per-stream controller arrays for the jobs `part` = [(symbol, start number)], cfgs = one setting per job."""
    B = len(part)
    g = lambda k, t=np.float64: np.array([c[k] for c in cfgs], t)
    ctrl = {"const": g("tilt"), "gov": g("gov", np.bool_), "gov_h": g("horizon"), "K": g("K", np.int64), "gain": g("gain"), "kp": g("kp"),
            "b0": g("b0"), "bmax": g("bmax"), "exp": g("exp", np.bool_), "hist": np.stack([prep[s]["hist"][j] for s, j in part])}
    ref = np.stack([prep[s]["oct_ref"][int(c["ref"])][j] for (s, j), c in zip(part, cfgs)])
    ctrl["gov_level"], ctrl["gov_spread"] = ref[:, 0].copy(), np.maximum(ref[:, 1], 1.0)
    goal = np.zeros(B)
    for i, ((s, j), c) in enumerate(zip(part, cfgs)):
        if c["K"]:
            h, avail = prep[s]["hist"][j], int(prep[s]["avail"][j])
            if avail < c["K"]:
                raise SystemExit(f"{s}: a start has {avail} real messages before it, the pace controller needs K = {c['K']}")
            L = min(int(c["L"]), avail)
            pk, pl = (h[HIST] - h[HIST - c["K"]]) / c["K"], (h[HIST] - h[HIST - L]) / L
            goal[i] = c["K"] * np.exp(c["w"] * np.log(max(pk, 1.0)) + (1.0 - c["w"]) * np.log(max(pl, 1.0)))
    ctrl["goal"] = goal
    return ctrl


def sample_ctrl(api2, stp, n_messages, rngs, ctrl, max_tries=50, progress=None, trace_every=400):
    """cloud_sample_long.sample_long with a clock setting per stream (see the top of the file).
    Returns (rows, info, n_valid, stopped, trace): trace (B, n_messages // trace_every) = each rollout's dynamic
    tilt at the end of every block of trace_every messages."""
    T, T2 = api2.T, api2.T2
    B = len(stp.states)
    mvocab = np.asarray(stp.model.mpid_vocab)
    out = np.zeros((B, n_messages, len(T.STREAM_COLS)), np.int64)
    force_add = np.zeros(B, np.bool_)
    kk = np.arange(T2.VOCAB[T2.S_DT_OCT], dtype=np.float64)
    kc = np.minimum(kk, 34.0) - 24.0                      # the governor's exponent: octaves above 34 weigh as 34
    dtmid = np.where(kk >= 1, 1.5 * 2.0 ** (kk - 1), 0.0)  # mean gap of octave class k in ns: class k is [2^(k-1), 2^k)
    const, gov_on, pace_on, pace_exp = ctrl["const"], ctrl["gov"], ctrl["K"] > 0, ctrl["exp"] & (ctrl["K"] > 0)
    has_const, has_dyn = bool(const.any()), bool(gov_on.any() or pace_on.any())
    const_w = np.exp(const[:, None] * kk[None, :]) if has_const else None       # api2: exp(time_tilt * k)
    b_dyn = np.where(pace_on, ctrl["b0"], 0.0)            # the tilt in force: the governor's b, or the pace controller's
    integ = b_dyn.copy()
    edt = np.zeros(B)
    K, H = ctrl["K"], ctrl["hist"].shape[1] - 1
    pace_idx = np.flatnonzero(pace_on)
    vt = None
    if len(pace_idx):                                     # each pace stream's clock: real before the start, then simulated
        vt = np.zeros((B, H + n_messages + 1))
        vt[:, :H + 1] = ctrl["hist"]
    last_ts = ctrl["hist"][:, H].copy()
    trace = np.zeros((B, n_messages // trace_every), np.float32)

    touched = (const != 0) | gov_on | pace_on             # streams whose time-octave distribution is changed at all

    def draw(rows, probs):
        cdf = np.cumsum(probs, 1)
        u = np.array([rngs[j].random() for j in rows]) * cdf[:, -1]
        return np.minimum((cdf < u[:, None]).sum(1), probs.shape[1] - 1)

    def tilted(rows, probs):
        """The time-octave distribution of the listed (touched) streams with their setting; the controllers move."""
        if has_const:
            probs = probs * const_w[rows]
        if has_dyn:
            probs = probs * np.exp(b_dyn[rows][:, None] * kc[None, :])
            first = tries[rows] == 0                      # the controllers move once per message
            g = first & gov_on[rows]
            if g.any():                                   # api2.sample's governed(), for the governed streams
                r = rows[g]
                mean = (probs[g] @ kk) / probs[g].sum(1)
                b_dyn[r] = np.clip(b_dyn[r] + (ctrl["gov_level"][r] - mean) / (ctrl["gov_spread"][r] * ctrl["gov_h"][r]), -0.1, 0.1)
            p = first & pace_exp[rows]
            if p.any():                                   # the expected gap of the distribution about to be sampled from
                edt[rows[p]] = (probs[p] @ dtmid) / probs[p].sum(1)
        return probs

    def choose(s, rows, probs):
        if s == T2.S_TYPE and force_add[rows].any():
            probs = probs.copy()
            probs[force_add[rows], 1:] = 0.0
        if s == T2.S_DT_OCT:
            mod = touched[rows]
            if mod.all():
                return draw(rows, tilted(rows, probs))
            if mod.any():                                 # a batch of several settings: the untouched streams keep api2's arithmetic
                res = np.empty(len(rows), np.int64)
                res[~mod] = draw(rows[~mod], probs[~mod])
                res[mod] = draw(rows[mod], tilted(rows[mod], probs[mod]))
                return res
        return draw(rows, probs)

    def choose_raw(col, rows, bits):
        if col == T.R_SUB:
            return np.array([rngs[j].integers(1, 100) for j in rows], np.int64)
        if col == T.R_MPID:
            return np.array([mvocab[rngs[j].integers(0, len(mvocab))] for j in rows], np.int64)
        return np.array([rngs[j].integers(0, 1 << int(b)) for j, b in zip(rows, bits)], np.int64)

    info = {"messages": 0, "passes": 0, "draws": 0, "rejected_draws": 0, "rejected_no_such_order": 0,
            "rejected_by_the_book": 0, "messages_with_a_rejection": 0, "repaired_messages_forced_add": 0,
            "most_tries_for_one_message": 0, "rejected_draws_by_type": [0] * 7}
    stopped = []
    alive = np.ones(B, np.bool_)
    n_valid = np.full(B, n_messages, np.int64)
    no_order, by_book = np.zeros(B, np.int64), np.zeros(B, np.int64)
    t0 = time.time()
    tries = np.zeros(B, np.int64)
    for m in range(n_messages):
        stp.begin()
        todo = np.flatnonzero(alive)
        if not len(todo):
            break
        tries[:] = 0
        force_add[:] = False
        no_order[:] = 0
        by_book[:] = 0
        while len(todo):
            dead = stp.run(todo, choose, choose_raw)
            info["passes"] += 1
            bad = dead.copy()
            ok = np.flatnonzero(~dead)
            if len(ok):
                bad[ok] = stp.commit(todo[ok])
            info["draws"] += len(todo)
            info["rejected_draws"] += int(bad.sum())
            info["rejected_no_such_order"] += int(dead.sum())
            info["rejected_by_the_book"] += int(bad.sum() - dead.sum())
            for t in stp.tok[todo[bad], T2.S_TYPE]:
                info["rejected_draws_by_type"][int(t)] += 1
            no_order[todo[dead]] += 1
            by_book[todo[bad & ~dead]] += 1
            tries[todo[bad]] += 1
            stuck = todo[bad][tries[todo[bad]] > 20 * max_tries]
            for j in stuck:
                alive[j] = False
                n_valid[j] = m
                stopped.append({"stream": int(j), "at_message": int(m), "draws_naming_no_order": int(no_order[j]),
                                "draws_refused_by_the_book": int(by_book[j])})
            if len(stuck):
                bad = bad & ~np.isin(todo, stuck)
            force_add[todo[bad]] = tries[todo[bad]] >= max_tries
            todo = todo[bad]
        live = np.flatnonzero(alive)
        info["messages"] += len(live)
        info["messages_with_a_rejection"] += int((tries[live] > 0).sum())
        info["repaired_messages_forced_add"] += int(force_add[live].sum())
        if len(live):
            info["most_tries_for_one_message"] = max(info["most_tries_for_one_message"], int(tries[live].max()) + 1)
        out[:, m] = stp.strm
        if len(pace_idx):                                 # the pace controller: once per message, on the live pace streams
            pj = pace_idx[alive[pace_idx]]
            now = out[pj, m, 0].astype(np.float64)
            vt[pj, H + m + 1] = vt[pj, H + m] + np.where(pace_exp[pj], edt[pj], now - last_ts[pj])
            last_ts[pj] = now
            took = vt[pj, H + m + 1] - vt[pj, H + m + 1 - K[pj]]
            e = np.clip(np.log(ctrl["goal"][pj] / np.maximum(took, 1.0)), -E_MAX, E_MAX)
            integ[pj] = np.clip(integ[pj] + ctrl["gain"][pj] * e / K[pj], -ctrl["bmax"][pj], ctrl["bmax"][pj])
            b_dyn[pj] = np.clip(integ[pj] + ctrl["kp"][pj] * e, -ctrl["bmax"][pj], ctrl["bmax"][pj])
        if (m + 1) % trace_every == 0:
            trace[:, m // trace_every] = b_dyn
        stp.advance()
        if progress is not None and (m + 1) % progress == 0:
            print(f"  sample: {m + 1}/{n_messages} messages, {time.time() - t0:.0f} s" + (f", {len(stopped)} rollouts stopped" if stopped else ""), flush=True)
    info["sample_seconds"] = time.time() - t0
    return out, info, n_valid, stopped, trace


# ----------------------------------------------------------------------------- tune mode: the clock numbers of one setting

def octave_of(dt):
    dt = np.asarray(dt, np.int64)
    return np.where(dt > 0, np.floor(np.log2(np.maximum(dt, 1))).astype(np.int64) + 1, 0)


def clock_numbers(ts_sim, real, n_valid, block=400):
    """ts_sim (W, n) simulated times, real (W, n + 1) the real times of messages g0-1 .. g0+n-1.
    Per block of `block` messages: simulated / real time (ratio of medians over starts), the same cumulative,
    and the distance between the gap distributions by octave (half the L1 of the two histograms)."""
    W, n = ts_sim.shape
    ok = n_valid >= n
    sim = np.concatenate([real[:, :1], ts_sim], 1)[ok]     # (W, n + 1), same indexing as real
    rl = real[ok]
    edges = np.arange(0, n + 1, block)
    sb, rb = np.diff(sim[:, edges], axis=1) / 1e9, np.diff(rl[:, edges], axis=1) / 1e9
    sc, rc = (sim[:, edges[1:]] - sim[:, :1]) / 1e9, (rl[:, edges[1:]] - rl[:, :1]) / 1e9
    so, ro = octave_of(np.diff(sim, axis=1)), octave_of(np.diff(rl, axis=1))
    gap_l1 = []
    for a in edges[:-1]:
        hs, hr = np.bincount(so[:, a:a + block].ravel(), minlength=64)[:64], np.bincount(ro[:, a:a + block].ravel(), minlength=64)[:64]
        gap_l1.append(float(0.5 * np.abs(hs / max(hs.sum(), 1) - hr / max(hr.sum(), 1)).sum()))
    r = lambda x, y: [float(a / b) if b > 0 else None for a, b in zip(x, y)]
    return {"starts": int(ok.sum()), "block_ratio_of_medians": r(np.median(sb, 0), np.median(rb, 0)), "block_ratio_of_means": r(sb.mean(0), rb.mean(0)),
            "cumulative_ratio_of_medians": r(np.median(sc, 0), np.median(rc, 0)), "gap_octave_l1": gap_l1,
            "clock_past_16h_at_end": int((sim[:, -1] > CLOSE_NS).sum())}


def geo(xs):
    xs = [x for x in xs if x and x > 0]
    return float(np.exp(np.mean(np.log(xs)))) if xs else None


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True, help="<name>_seed<k>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clock", default="none", help="the clock setting of a label (see the top of the file)")
    ap.add_argument("--tune", default=None, help="train day: 'name:setting;name:setting;...'; every start once per setting, only clock numbers are kept")
    ap.add_argument("--tune-messages", type=int, default=8400)
    ap.add_argument("--tune-starts", type=int, default=40, help="tune: this many starts per stock, evenly spread")
    ap.add_argument("--legacy400", action="store_true", help="the 400-message scorecard's windows (starts_all.json), 400 messages, its file layout")
    ap.add_argument("--symbols", nargs="+", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-gb", type=float, default=24.0)
    ap.add_argument("--max-batch", type=int, default=None)
    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--windows", type=int, default=None, help="smoke: only the first N starts of each stock")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--api2-file", default=str(Path(__file__).resolve().parent / "api2.py"))
    ap.add_argument("--shard-tag", default=None,
                    help="label mode: this job samples only the stocks of --symbols as one part of a label; it writes "
                         "sample.<tag>.json instead of sample.json (pace_tools.py merge joins the parts and writes sample.json)")
    a = ap.parse_args()
    if not a.label.endswith(f"_seed{a.seed}"):
        raise SystemExit(f"the label must end in _seed{a.seed}")
    out_root = Path(a.out)
    sample_name = f"sample.{a.shard_tag}.json" if a.shard_tag else "sample.json"
    done = out_root / (f"{a.label}.json" if a.tune else f"{a.label}/{sample_name}")
    if done.exists():
        print(f"{a.label}: already there", flush=True)
        return
    torch.set_num_threads(a.threads)
    from lobzip import book
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    api2 = C.load_api2(a.api2_file) if Path(a.api2_file).exists() else __import__("lobzip.nn.api2", fromlist=["x"])
    starts = json.loads(Path(a.starts).read_text())
    day = TRAIN_DAY if a.tune else VAL_DAY                 # settings are chosen on the train day, labels are of the validation day
    if starts["date"] != day:
        raise SystemExit(f"this mode reads {day}; the starts file is of {starts['date']}")
    pack = wide.Pack(day, a.pack_dir)
    if "pack_sha256" in starts and pack.index["pack_sha256"] != starts["pack_sha256"]:
        raise SystemExit("the pack is not the one the starts were made from")
    model = load_model(a.ckpt, a.device)
    sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    n_par = sum(p.numel() for p in model.parameters())
    cfg = model.cfg
    if cfg.n_symbols:
        raise SystemExit("a model with a symbol embedding is not supported here")
    c = cfg.n_ctx // 2 if a.context is None else int(a.context)
    batch = max(1, int(a.cache_gb * 2**30 // max(api2.cache_bytes(model, 1), 1)))
    if a.max_batch:
        batch = min(batch, a.max_batch)
    settings = [("label", parse_setting(a.clock))] if not a.tune else [(x.split(":", 1)[0], parse_setting(x.split(":", 1)[1])) for x in a.tune.split(";") if x]
    refs = sorted({int(s["ref"]) for _, s in settings})
    print(f"{a.label}: {n_par:,} parameters, window {cfg.n_ctx}, {c} real messages in it at the start, on {a.device}; at most {batch} rollouts in a batch; "
          f"day {day}; settings {[(n, {k: v for k, v in s.items() if v != DEFAULTS[k]}) for n, s in settings]}", flush=True)

    t_all = time.time()
    symbols = a.symbols or list(starts["symbols"])
    prep, wins = {}, {}
    for sym in symbols:
        t0 = time.time()
        w = starts["symbols"][sym]["windows"][: a.windows]
        if a.tune and len(w) > a.tune_starts:
            w = [w[int(i)] for i in np.linspace(0, len(w) - 1, a.tune_starts)]
        wins[sym] = w
        prep[sym] = prepare_symbol(api2, model, book.relabel_ids(pack.read(sym)), [x["g0"] for x in w], c,
                                   after=a.tune_messages if a.tune else (400 if a.legacy400 else 0), refs=refs)
        print(f"{sym}: {len(w)} starts prepared in {time.time() - t0:.1f} s", flush=True)
    t_prep = time.time() - t_all

    if a.tune:
        groups = [("tune", a.tune_messages, [(s, j, k) for k in range(len(settings)) for s in symbols for j in range(len(wins[s]))])]
    elif a.legacy400:
        groups = [("legacy", 400, [(s, j, 0) for s in symbols for j in range(len(wins[s]))])]
    else:
        n_main, n_deep = starts["sets"]["main"]["messages_per_rollout"], starts["sets"]["deep"]["messages_per_rollout"]
        if a.max_depth is None or a.max_depth > starts["sets"]["main"]["depths"][-1]:
            groups = [("deep", n_deep, [(s, j, 0) for s in symbols for j, w in enumerate(wins[s]) if w["deep"]]),
                      ("main", n_main, [(s, j, 0) for s in symbols for j, w in enumerate(wins[s]) if not w["deep"]])]
        else:
            groups = [("main", n_main, [(s, j, 0) for s in symbols for j in range(len(wins[s]))])]
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    total, per_group, all_stopped, tune_rows = None, {}, [], {}
    root = out_root / a.label
    for name, n, jobs in groups:
        if not jobs:
            continue
        res, g_info, t0 = {}, None, time.time()
        for b0 in range(0, len(jobs), batch):
            part = jobs[b0:b0 + batch]
            sj = [(s, j) for s, j, _ in part]
            stp = start_many(model, prep, sj)
            rngs = [np.random.default_rng([int(a.seed), int(prep[s]["idx"][j])]) for s, j in sj]      # generate2's seeding
            ctrl = make_ctrl(prep, sj, [settings[k][1] for _, _, k in part])
            out, info, n_valid, stopped, trace = sample_ctrl(api2, stp, n, rngs, ctrl, progress=max(n // 8, 1))
            g_info = C.add_info(g_info, info)
            facts = {e["stream"]: C.book_facts(stp.states[e["stream"]]) for e in stopped}
            for i, ((s, j, k), rows, nv) in enumerate(zip(part, out, n_valid)):
                res.setdefault((k, s), []).append((j, rows, int(nv), trace[i]))
            for e in stopped:
                i = e.pop("stream")
                s, j, k = part[i]
                e.update({"symbol": s, "real_id": wins[s][j]["real_id"], "group": name, "setting": settings[k][0],
                          "last_time_ns": int(out[i, e["at_message"] - 1, 0]) if e["at_message"] else None, **facts[i]})
                all_stopped.append(e)
                print(f"  STOPPED: {e}", flush=True)
            if a.tune:                                    # one-sided books at the end, per setting
                for i, (s, j, k) in enumerate(part):
                    f = C.book_facts(stp.states[i])
                    tune_rows.setdefault(k, {"one_sided_books_at_end": 0})["one_sided_books_at_end"] += int(f["bid_levels"] == 0 or f["ask_levels"] == 0)
            print(f"  {name}: batch of {len(part)} rollouts x {n} messages in {info['sample_seconds']:.0f} s "
                  f"({1000 * info['sample_seconds'] / n:.1f} ms per step)", flush=True)
            del stp
        per_group[name] = {"rollouts": len(jobs), "messages_per_rollout": n, "sample_seconds": round(g_info["sample_seconds"], 1),
                           "messages_per_second": round(g_info["messages"] / max(g_info["sample_seconds"], 1e-9), 1),
                           "milliseconds_per_step": round(1000 * g_info["sample_seconds"] / (n * -(-len(jobs) // batch)), 2),
                           "wall_seconds": round(time.time() - t0, 1)}
        total = C.add_info(total, g_info)
        for (k, s), lst in res.items():
            js = [j for j, _, _, _ in lst]
            rows = np.stack([r for _, r, _, _ in lst])     # (W, n, 10)
            nv = np.array([v for _, _, v, _ in lst])
            tr = np.stack([t for _, _, _, t in lst])
            if a.tune:
                num = clock_numbers(rows[:, :, 0], prep[s]["after"][js], nv)
                num["tilt_mean_by_block"] = [float(x) for x in tr[nv >= n].mean(0)] if (nv >= n).any() else []
                num["tilt_at_bound_at_end"] = int((np.abs(tr[:, -1]) >= settings[k][1]["bmax"] - 1e-6).sum())
                tune_rows.setdefault(k, {"one_sided_books_at_end": 0}).setdefault("symbols", {})[s] = num
                continue
            if a.legacy400:
                if (nv < n).any():
                    raise SystemExit(f"{s}: a rollout was stopped inside its 400 messages; the 400-message scorecard cannot score that")
                (root / s).mkdir(parents=True, exist_ok=True)
                np.savez(root / s / "rollouts.npz", real_id=np.array([wins[s][j]["real_id"] for j in js]),
                         **{col: rows[:, :, i].astype(t) for i, (col, t) in enumerate(zip(api2.T.STREAM_COLS, api2.T.STREAM_TYPES))})
                real = prep[s]["after"][js]                # the clock of the 400 messages against the real 400 that followed
                sim_s, real_s = (rows[:, -1, 0] - real[:, 0]) / 1e9, (real[:, n] - real[:, 0]) / 1e9
                (root / s / "sample.json").write_text(json.dumps({
                    "simulated_seconds_of_400_messages_median": float(np.median(sim_s)), "real_seconds_of_400_messages_median": float(np.median(real_s)),
                    "span_ratio_of_medians_400_messages": float(np.median(sim_s) / max(np.median(real_s), 1e-9)),
                    "label": a.label, "symbol": s, "date": day, "checkpoint_sha256": sha, "parameters": n_par, "messages": int(len(js) * n),
                    "messages_per_rollout": n, "windows": len(js), "smoke": a.windows is not None, "seed": int(a.seed), "context_messages": c,
                    "clock_control": settings[k][1], "time_tilt": settings[k][1]["tilt"], "temperature": 1.0,
                    "tilt_mean_at_end": float(tr[:, -1].mean()), "script": "cloud_sample_clock.py --legacy400", "when": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
                continue
            cols = {col: rows[:, :, api2.T.STREAM_COLS.index(col)].astype(api2.T.STREAM_TYPES[api2.T.STREAM_COLS.index(col)]) for col in C.KEEP}
            (root / s).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(root / s / f"rollouts_{name}.npz", real_id=np.array([wins[s][j]["real_id"] for j in js]),
                                g0=np.array([wins[s][j]["g0"] for j in js]), n_valid=nv, b_trace=tr, **cols)
    total.update({"label": a.label, "date": day, "checkpoint": str(a.ckpt), "checkpoint_sha256": sha, "parameters": n_par,
                  "config": {k: getattr(cfg, k) for k in ("n_ctx", "d_model", "n_layer", "n_head", "schema", "variant", "pos", "n_symbols")},
                  "seed": int(a.seed), "context_messages": c, "temperature": 1.0, "batch_limit": batch, "groups": per_group,
                  "symbols": {s: len(wins[s]) for s in symbols}, "stopped_rollouts": all_stopped,
                  "largest_batch": int(min(batch, max(len(g[2]) for g in groups))), "shard": a.shard_tag,
                  "cache_bytes_per_rollout": int(api2.cache_bytes(model, 1)),
                  "stopped_rule": "no valid message in 1,001 draws of one message (the last 951 as forced plain adds): the rollout ends there",
                  "messages_per_second": round(total["messages"] / max(total["sample_seconds"], 1e-9), 1),
                  "prepare_seconds": round(t_prep, 1), "wall_seconds": round(time.time() - t_all, 1), "device": a.device,
                  "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if a.device.startswith("cuda") else None,
                  "script": "cloud_sample_clock.py", "when": time.strftime("%Y-%m-%d %H:%M:%S")})
    if a.tune:
        table = {}
        for k, (sname, s) in enumerate(settings):
            row = tune_rows[k]
            nb = a.tune_messages // 400
            over = lambda key: [geo([row["symbols"][x][key][i] for x in row["symbols"]]) for i in range(nb)]
            br = over("block_ratio_of_medians")
            row.update({"setting": {q: v for q, v in s.items() if v != DEFAULTS[q]}, "block_ratio_of_medians_over_stocks": br,
                        "cumulative_ratio_of_medians_over_stocks": over("cumulative_ratio_of_medians"), "gap_octave_l1_over_stocks": [float(np.mean([row["symbols"][x]["gap_octave_l1"][i] for x in row["symbols"]])) for i in range(nb)],
                        "worst_log_block_ratio": float(max(abs(np.log(x)) for x in br if x)),
                        "worst_log_block_ratio_of_a_stock": float(max(abs(np.log(x)) for y in row["symbols"].values() for x in y["block_ratio_of_medians"] if x)),
                        "stopped": sum(e["setting"] == sname for e in all_stopped),
                        "clock_past_16h_at_end": sum(y["clock_past_16h_at_end"] for y in row["symbols"].values()),
                        "tilt_at_bound_at_end": sum(y["tilt_at_bound_at_end"] for y in row["symbols"].values())})
            table[sname] = row
            show = [0, 5, 10, 20] if nb > 20 else [0, nb // 2, nb - 1]
            print(f"TUNE {sname:10s} block ratio at " + " ".join(f"{i * 400}: {br[i]:.2f}" for i in show if i < nb)
                  + f" | worst |log| {row['worst_log_block_ratio']:.2f} (a stock {row['worst_log_block_ratio_of_a_stock']:.2f}) | gap L1 first block {row['gap_octave_l1_over_stocks'][0]:.3f}"
                  + f" | stopped {row['stopped']} past 16h {row['clock_past_16h_at_end']} one-sided {row['one_sided_books_at_end']} at bound {row['tilt_at_bound_at_end']}", flush=True)
        total.update({"tune": table, "tune_messages": a.tune_messages, "starts_per_stock": {s: len(wins[s]) for s in symbols}})
        out_root.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps(total, indent=1))
        return
    total.update({"clock_control": settings[0][1], "time_tilt": settings[0][1]["tilt"], "time_long_bias": 0.0,
                  "deep_sampled": any(g[0] == "deep" for g in groups),
                  "smoke": bool(a.windows is not None or (a.symbols is not None and not a.shard_tag)),
                  "legacy400": bool(a.legacy400), "limit_messages": None,
                  "starts_made": starts.get("made"), "pack_sha256": pack.index["pack_sha256"]})
    print(f"{a.label}: {total['messages']} messages in {total['sample_seconds']:.0f} s, stopped rollouts {len(all_stopped)}, wall {total['wall_seconds']:.0f} s, "
          f"peak GPU {total['peak_gpu_mb']} MB", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / sample_name).write_text(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
