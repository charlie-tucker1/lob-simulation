# Author: Claude Code, 2026-12-01
"""Sample the LONG rollouts of the long-rollout scorecard (experiments/14_long_scorecard) on a remote GPU.

THIS IS THE COPY OF experiments/15_pace_anchor. Added: a model with the pace anchor (Config.n_clock = 1) gets, per
rollout, the anchor of its start message, computed from the real messages before the start and held fixed
(--anchor-shift / --anchor-value: the dial); and every label gets clock.json, the simulated and the real market
time of the 400 messages at each depth of each rollout (long_score.py's definition of the block and cumulative
times), so the clock can be read without the scoring job. For a model without the anchor the rollouts are what
experiments/14_long_scorecard/cloud_sample_long.py samples.

    python cloud_sample_long.py --ckpt run.pt --pack-dir DIR --starts starts_long.json --out OUT \
                                --label <name>_seed0 --seed 0 [--time-tilt T] [--context C] [--max-depth 16000]

    DIR                 holds streams_2019-12-30.pack and .json (the 400-message scorecard's bundle)
    starts_long.json    the starting points (make_long_starts.py)
    OUT/<label>/<SYM>/rollouts_main.npz   starts that are not continued to the deep depths: real_id, g0 and
                                          the stream columns, each (W, 8,400)
    OUT/<label>/<SYM>/rollouts_deep.npz   the deep starts: the same, (W, 16,400)
    OUT/<label>/sample.json               speed, rejections, the checkpoint's hash; written LAST

What is the same as the 400-message scorecard's sampler (cloud_sample.py -> api2.generate2): the
model's own distribution at temperature 1, the rejection rule, the draws of api2.sample (its loop
is copied here as sample_long, see there for the one difference), the start state (the real book and decoder state at the start, the last n_ctx / 2
real messages in the attention window unless --context says otherwise) and the random generator
of a rollout, seeded by (seed, its start message). So a rollout is the one generate2 would give
for that start, up to floating point (check_sampler_long.py compares them).

What is different: generate2 advances the starts of ONE stock together; here starts of all
stocks share a batch (start_many), because a step costs a fixed time plus a little per rollout
and long rollouts of a few starts per stock would pay the fixed part many times. And a rollout
for which no valid message can be found (api2.sample raises and loses the batch) is STOPPED and
recorded (n_valid in the npz files, stopped_rollouts in sample.json); the others go on. A batch is as
many rollouts as keep the attention cache under --cache-gb. Starts of one length go together:
first the deep ones (16,400 messages), then the others (8,400).

--max-depth 8000 samples every start for 8,400 messages only (no deep set). --windows N and
--limit-messages N are for smoke runs (the output is marked and must not be scored as a label).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DATE = "2019-12-30"                                     # the validation day; this script reads no other day
KEEP = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")   # what the conversion to rows reads


def load_api2(path):
    """api2.py next to this script (the copy the bundle was made with), as lobzip.nn.api2."""
    import lobzip.nn                                     # the file's relative imports need the package
    spec = importlib.util.spec_from_file_location("lobzip.nn.api2", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lobzip.nn.api2"] = mod
    spec.loader.exec_module(mod)
    return mod


def prepare_symbol(api2, model, stream, positions, c, anchor_shift=0, anchor_value=None):
    """For the starts of one stock (increasing): the decoder state at each start and the token
    rows that put the last c real messages into the attention window (what api2.start_stepper
    reads from the day). For a model with the pace anchor also the anchors, as api2.start_stepper
    sets them: of the context rows, and of the start (held for the whole rollout)."""
    day = api2.Day2(model, stream)
    idx = np.asarray(positions, np.int64)
    if (idx < c + 1).any() or (idx > day.n).any():
        raise ValueError("every start needs `context` + 1 real messages before it")
    states = [day.state_at(int(p)) for p in idx]
    tok, ctx, feat = day.z["tok"], day.z["ctx"], day.z["feat"]
    rows = (idx - c)[:, None] + np.arange(c)[None, :]
    prev = rows - 1
    out = {"states": states, "tok_prev": tok[prev].copy(), "ctx_prev": ctx[prev].copy(), "feat": feat[rows].copy(), "rows": rows,
           "last_tok": tok[idx - 1].copy(), "last_ctx": ctx[idx - 1].copy(), "idx": idx}
    if model.cfg.n_clock:
        from lobzip.nn import pace
        out["anchor_real"] = day.pace[idx].copy()
        out["clock"] = pace.shifted_anchor(day.pace[idx], anchor_shift, anchor_value)[:, None]
        in_view = np.repeat(day.pace[idx][:, None], c, 1) if day.pace_forward else day.pace[rows]     # as api2.start_stepper
        out["clock_ctx"] = pace.shifted_anchor(in_view, anchor_shift, anchor_value)[..., None]
    return out


@torch.no_grad()
def start_many(model, prep, jobs):
    """A Stepper2 with one stream per job = (symbol, number of the start among the symbol's starts):
    api2.start_stepper for starts of several stocks in one batch."""
    from lobzip.nn.stepper import make_stepper
    states = [prep[s]["states"][j] for s, j in jobs]
    stp = make_stepper(model, states, sym=None, strict=True)
    cat = lambda k: np.stack([prep[s][k][j] for s, j in jobs])
    if model.cfg.n_clock:
        stp.clock = cat("clock")
        x = model.embed(stp._t(cat("tok_prev")), stp._t(cat("ctx_prev")), stp._t(cat("feat")), None, clock=stp._t(cat("clock_ctx")))
    else:
        x = model.embed(stp._t(cat("tok_prev")), stp._t(cat("ctx_prev")), stp._t(cat("feat")), None)
    cache = model.new_cache(len(jobs))
    model._run(x, cache, stp._t(cat("rows").astype(np.float64)) if stp.rotary else None)
    stp.cache = cache
    stp.prev_tok[:] = cat("last_tok")
    stp.prev_ctx[:] = cat("last_ctx")
    stp.count[:] = cat("idx")
    return stp


class AnchorGovernor:
    """Feedback through the model's own pace input (experiments/15_pace_anchor, added 22:50): each rollout's anchor is
    moved while it runs so that its clock keeps the pace of the real messages before its start.

    The rule is the pace controller's of experiments/14_long_scorecard (its K and its error), with the anchor code
    as the thing that is moved instead of a tilt of the time-octave odds. After every generated message:
        T    = the time the rollout's last K messages took (real messages before the start fill the window at first)
        goal = the time the last K real messages before the start took
        e    = log(goal / T), kept within +-2                      (> 0: the rollout runs fast)
        c   += phi * e / (slope * K)                               (slope < 0: d log(time) / d code, from the train-day fit)
    and the rollout's anchor is its real one + round(c), for everything it generates next. With phi = 1 a pace error
    held for K messages moves the anchor by what the dial needs to undo it. c starts at c0 (the train-day offset) and
    stays within +-bound codes of it. Nothing here was chosen on the validation day."""

    def __init__(self, base, hist_ts, k, slope, c0=0.0, phi=1.0, bound=32.0):
        self.base = np.asarray(base, np.int64)                 # (B,) each rollout's real anchor
        hist = np.asarray(hist_ts, np.int64)                   # (B, K + 1): times of the K + 1 real messages before the start
        assert hist.shape[1] == k + 1 and slope < 0
        self.goal = np.maximum(hist[:, -1] - hist[:, 0], 1).astype(np.float64)
        self.buf = hist[:, 1:].copy()                          # the times of the last K messages, oldest at self.p
        self.p, self.k, self.slope, self.phi, self.c0, self.bound = 0, int(k), float(slope), float(phi), float(c0), float(bound)
        self.c = np.full(len(self.base), float(c0))
        self.trace = []                                        # (message, mean c, smallest, largest) every 100 messages

    def clock(self):
        return np.where(self.base > 0, np.clip(self.base + np.rint(self.c), 1, 255), 0).astype(np.uint8)[:, None]

    def update(self, m, ts_now, alive):
        t = np.maximum(np.asarray(ts_now, np.int64) - self.buf[:, self.p], 1).astype(np.float64)
        e = np.clip(np.log(self.goal / t), -2.0, 2.0)
        step = self.phi * e / (self.slope * self.k)
        self.c = np.where(alive, np.clip(self.c + step, self.c0 - self.bound, self.c0 + self.bound), self.c)
        self.buf[:, self.p] = np.where(alive, ts_now, self.buf[:, self.p])
        self.p = (self.p + 1) % self.k
        if m % 100 == 0:
            self.trace.append((int(m), float(self.c[alive].mean()) if alive.any() else None, float(self.c.min()), float(self.c.max())))


def sample_long(api2, stp, n_messages, rngs, max_tries=50, progress=None, time_tilt=0.0, time_long_bias=0.0, gov=None):
    """api2.sample (same draws, same order, same rejection rule and counts; the clock governor left out) with ONE
    change. Where api2.sample gives up on the whole batch (RuntimeError "no valid message found, even as a forced
    add": one rollout had 20 * max_tries = 1,000 draws of one message refused, the last 950 as forced plain adds),
    this loop STOPS that one rollout and goes on with the others. A 16,400-message batch of 393 rollouts did hit
    that case (job 6b0f4b776c5d61fff1944588, 2026-12-01).

    Returns (rows (B, n_messages, 10), info, n_valid (B,)): rollout j has n_valid[j] valid messages; its rows
    from n_valid[j] on are not messages. info["stopped"] lists (stream, message index, tries of the kinds)."""
    T, T2 = api2.T, api2.T2
    B = len(stp.states)
    mvocab = np.asarray(stp.model.mpid_vocab)
    out = np.zeros((B, n_messages, len(T.STREAM_COLS)), np.int64)
    force_add = np.zeros(B, np.bool_)
    tilt = None
    if time_tilt or time_long_bias:
        k = np.arange(T2.VOCAB[T2.S_DT_OCT])
        tilt = np.exp(float(time_tilt) * k + float(time_long_bias) * (k >= api2.LONG_OCTAVE))[None, :]

    def choose(s, rows, probs):
        if s == T2.S_TYPE and force_add[rows].any():
            probs = probs.copy()
            probs[force_add[rows], 1:] = 0.0
        if tilt is not None and s == T2.S_DT_OCT:
            probs = probs * tilt
        cdf = np.cumsum(probs, 1)
        u = np.array([rngs[j].random() for j in rows]) * cdf[:, -1]
        return np.minimum((cdf < u[:, None]).sum(1), probs.shape[1] - 1)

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
            dead = stp.run(todo, choose, choose_raw)     # True: the slots name no order of that book
            info["passes"] += 1
            bad = dead.copy()
            ok = np.flatnonzero(~dead)
            if len(ok):
                bad[ok] = stp.commit(todo[ok])           # True: the book refused the message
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
            for j in stuck:                               # api2.sample raises here; this rollout ends at message m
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
        stp.advance()
        if gov is not None:                              # the anchor governor: this message's time moves the next message's anchor
            gov.update(m, out[:, m, T.STREAM_COLS.index("ts")], alive)
            stp.clock = gov.clock()
        if progress is not None and (m + 1) % progress == 0:
            print(f"  sample: {m + 1}/{n_messages} messages, {time.time() - t0:.0f} s" + (f", {len(stopped)} rollouts stopped" if stopped else ""), flush=True)
    info["sample_seconds"] = time.time() - t0
    return out, info, n_valid, stopped


def book_facts(st):
    """Levels and best prices of a decoder state's book (for the record of a stopped rollout)."""
    from lobzip import book as B
    b, res = st.b, {}
    for s, name in ((0, "bid"), (1, "ask")):
        n = int(b[s])
        res[f"{name}_levels"] = n
        res[f"best_{name}"] = int(b[b[B.M_LEV + s] + B.LW * (n - 1) + B.L_PRICE]) if n else None
    return res


BLOCK = 400
SLOW_NS = 1 << 20                                      # a "slow" gap: 1.05 ms or more (time-octave class 21 up)


def clock_times(store, sim_ts, real_ts, win, depths, anchor):
    """The market time of the 400 messages at each depth of one rollout, simulated and real (the times of
    experiments/14_long_scorecard/long_score.py: a block runs from the message before it to its last message).
    store: depth -> {"real_id", "deep", "sim_block_s", "real_block_s", "sim_cum_s", "real_cum_s", "anchor", "anchor_real"} lists,
    and the block's time split into HOW OFTEN and HOW LONG: "sim_slow_n" / "real_slow_n" = the number of the block's 400 gaps
    that are slow (SLOW_NS or more), "sim_slow_s" / "real_slow_s" = their sum in seconds (nearly all of the block's time)."""
    g0 = int(win["g0"])
    t_start = int(real_ts[g0 - 1])
    for d in depths:
        if d + BLOCK > len(sim_ts) or g0 + d + BLOCK > len(real_ts):
            continue
        sim_end, real_end = int(sim_ts[d + BLOCK - 1]), int(real_ts[g0 + d + BLOCK - 1])
        sim_a = int(sim_ts[d - 1]) if d else t_start
        e = store.setdefault(str(d), {k: [] for k in ("real_id", "deep", "sim_block_s", "real_block_s", "sim_cum_s", "real_cum_s",
                                                      "anchor", "anchor_real", "sim_slow_n", "real_slow_n", "sim_slow_s", "real_slow_s")})
        sim_gaps = np.diff(np.concatenate([[sim_a], np.asarray(sim_ts[d:d + BLOCK], np.int64)]))
        real_gaps = np.diff(np.asarray(real_ts[g0 + d - 1:g0 + d + BLOCK], np.int64))
        for name, gaps in (("sim", sim_gaps), ("real", real_gaps)):
            e[f"{name}_slow_n"].append(int((gaps >= SLOW_NS).sum()))
            e[f"{name}_slow_s"].append(float(gaps[gaps >= SLOW_NS].sum() / 1e9))
        e["real_id"].append(int(win["real_id"]))
        e["deep"].append(bool(win["deep"]))
        e["sim_block_s"].append((sim_end - sim_a) / 1e9)
        e["real_block_s"].append((real_end - int(real_ts[g0 + d - 1])) / 1e9)
        e["sim_cum_s"].append((sim_end - t_start) / 1e9)
        e["real_cum_s"].append((real_end - t_start) / 1e9)
        e["anchor"].append(None if anchor is None else anchor[0])
        e["anchor_real"].append(None if anchor is None else anchor[1])


def clock_summary(clock, starts, wins):
    """Per set and depth: simulated / real time of the block, per stock the ratio of the medians over its starts,
    then the geometric mean over stocks (the `time_ratio` of the long scorecard); the same for the cumulative
    time; and, for a model with the anchor, the simulated and the real message rate of the block against the
    rate the anchor names (geometric means over stocks of per-stock medians)."""
    out = {}
    for set_name, spec in starts["sets"].items():
        by_depth = {}
        for d in spec["depths"]:
            per = {}
            for s in spec["symbols"]:
                e = clock.get(s, {}).get(str(d))
                if not e:
                    continue
                keep = np.array(e["deep"]) if set_name == "deep" else np.ones(len(e["deep"]), bool)
                if not keep.any():
                    continue
                sb, rb = np.array(e["sim_block_s"])[keep], np.array(e["real_block_s"])[keep]
                sc, rc = np.array(e["sim_cum_s"])[keep], np.array(e["real_cum_s"])[keep]
                row = {"n": int(keep.sum()), "block": float(np.median(sb) / np.median(rb)) if np.median(rb) > 0 and np.median(sb) > 0 else None,
                       "cumulative": float(np.median(sc) / np.median(rc)) if np.median(rc) > 0 and np.median(sc) > 0 else None,
                       "sim_rate": float(BLOCK / np.median(sb)) if np.median(sb) > 0 else None,
                       "real_rate": float(BLOCK / np.median(rb)) if np.median(rb) > 0 else None}
                # how often and how long: slow gaps per block, and the mean slow gap (over all blocks of the stock)
                sn, rn = np.array(e["sim_slow_n"])[keep].sum(), np.array(e["real_slow_n"])[keep].sum()
                ss, rs = np.array(e["sim_slow_s"])[keep].sum(), np.array(e["real_slow_s"])[keep].sum()
                if min(sn, rn) > 0 and min(ss, rs) > 0:
                    row.update({"slow_count": float(sn / rn), "slow_length": float((ss / sn) / (rs / rn)), "time_of_means": float(sb.sum() / rb.sum())})
                if e["anchor"][0] is not None:
                    from lobzip.nn import pace
                    row["anchor_rate"] = float(np.median(pace.anchor_rate(np.array(e["anchor"])[keep])))
                    row["anchor_real_rate"] = float(np.median(pace.anchor_rate(np.array(e["anchor_real"])[keep])))
                per[s] = row
            gm = lambda k: (float(np.exp(np.mean([np.log(v[k]) for v in per.values() if v.get(k)]))) if any(v.get(k) for v in per.values()) else None)
            by_depth[str(d)] = {"stocks": len(per), "starts": int(sum(v["n"] for v in per.values())), "time_ratio": gm("block"),
                                "time_ratio_cumulative": gm("cumulative"), "sim_rate": gm("sim_rate"), "real_rate": gm("real_rate"),
                                "anchor_rate": gm("anchor_rate"), "anchor_real_rate": gm("anchor_real_rate"),
                                # simulated / real: the number of slow gaps, their mean length, and the block time summed over starts
                                # (the product of the first two is nearly the third: fast gaps hold almost no time)
                                "slow_count_ratio": gm("slow_count"), "slow_length_ratio": gm("slow_length"),
                                "time_ratio_of_means": gm("time_of_means"), "per_stock": per}
        out[set_name] = by_depth
    return out


def add_info(total, info):
    if total is None:
        return dict(info)
    for k, v in info.items():
        if k == "most_tries_for_one_message":
            total[k] = max(total[k], v)
        elif isinstance(v, list):
            total[k] = [x + y for x, y in zip(total[k], v)]
        else:
            total[k] += v
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True, help="<name>_seed<k>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symbols", nargs="+", default=None, help="default: every stock of the starts file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-gb", type=float, default=24.0, help="attention cache per batch; the peak is about 2.5 to 3 times this plus the weights")
    ap.add_argument("--max-batch", type=int, default=None, help="at most this many rollouts in a batch")
    ap.add_argument("--max-depth", type=int, default=None, help="8000: no deep continuation (every start gets 8,400 messages)")
    ap.add_argument("--windows", type=int, default=None, help="smoke: only the first N starts of each stock")
    ap.add_argument("--limit-messages", type=int, default=None, help="smoke / speed probe: only N messages per rollout; nothing is saved")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--context", type=int, default=None,
                    help="real messages in the attention window at the start (default: half the checkpoint's window)")
    ap.add_argument("--time-tilt", type=float, default=0.0, help="the clock repair of api2.sample (default 0 = off)")
    ap.add_argument("--time-long-bias", type=float, default=0.0, help="the other form of the clock repair (default 0 = off)")
    ap.add_argument("--api2-file", default=str(Path(__file__).resolve().parent / "api2.py"),
                    help="an api2.py to use instead of the package's (this experiment ships none: lobzip.nn.api2 of code_pace is used)")
    ap.add_argument("--anchor-shift", type=int, default=0, help="the dial: add this to every anchor code (8 = one octave faster)")
    ap.add_argument("--anchor-value", type=int, default=None, help="the dial: this anchor code for every rollout")
    ap.add_argument("--anchor-fit", default=None,
                    help="the json of cloud_fit_anchor.py (a train-day fit): its anchor_shift is used as --anchor-shift unless that is given")
    ap.add_argument("--anchor-gov", default=None, metavar="K=250,phi=1[,bound=32][,c0=0]",
                    help="the anchor governor (AnchorGovernor): feedback on each rollout's anchor; needs --anchor-fit for the dial's slope "
                         "and, unless c0 is given, for the offset every rollout starts from")
    ap.add_argument("--no-pack-check", action="store_true")
    a = ap.parse_args()
    if not a.label.endswith(f"_seed{a.seed}"):
        raise SystemExit(f"the label must end in _seed{a.seed}")
    done = Path(a.out) / a.label / "sample.json"
    if done.exists():
        print(f"{a.label}: already there", flush=True)
        return
    torch.set_num_threads(a.threads)
    from lobzip import book
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    api2 = load_api2(a.api2_file) if Path(a.api2_file).exists() else __import__("lobzip.nn.api2", fromlist=["x"])
    starts = json.loads(Path(a.starts).read_text())
    if starts["date"] != DATE:
        raise SystemExit("the starts file is not of the validation day")
    pack = wide.Pack(DATE, a.pack_dir)
    if not a.no_pack_check and pack.index["pack_sha256"] != starts["pack_sha256"]:
        raise SystemExit("the pack is not the one the starts were made from")
    model = load_model(a.ckpt, a.device)
    sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    n_par = sum(p.numel() for p in model.parameters())
    cfg = model.cfg
    if cfg.n_symbols:
        raise SystemExit("a model with a symbol embedding is not supported here")
    c = cfg.n_ctx // 2 if a.context is None else int(a.context)
    n_main = starts["sets"]["main"]["messages_per_rollout"]
    n_deep = starts["sets"]["deep"]["messages_per_rollout"]
    deep_on = a.max_depth is None or a.max_depth > starts["sets"]["main"]["depths"][-1]
    batch = max(1, int(a.cache_gb * 2**30 // max(api2.cache_bytes(model, 1), 1)))
    if a.max_batch:
        batch = min(batch, a.max_batch)
    print(f"{a.label}: {n_par:,} parameters, {cfg.d_model} wide, {cfg.n_layer} layers, pos {cfg.pos}, window {cfg.n_ctx}, "
          f"{c} real messages in it at the start, on {a.device}; at most {batch} rollouts in a batch", flush=True)

    t_all = time.time()
    symbols = a.symbols or list(starts["symbols"])
    fit = json.loads(Path(a.anchor_fit).read_text()) if a.anchor_fit else None
    gov_set = None
    if a.anchor_gov:
        if fit is None or not fit.get("slope") or fit["slope"] >= 0:
            raise SystemExit("--anchor-gov needs --anchor-fit with a negative slope (a dial that slows the clock)")
        # c0, where every rollout's offset starts: the train-day fit unless given; the real rows in view get the same offset
        gov_set = {"k": 250, "phi": 1.0, "bound": 32.0, "c0": float(fit.get("anchor_shift") or 0),
                   **{k: float(v) for k, v in (x.split("=") for x in a.anchor_gov.split(","))}}
        gov_set["k"] = int(gov_set["k"])
        a.anchor_shift = int(round(gov_set["c0"]))
    elif fit is not None and not a.anchor_shift:
        if fit.get("anchor_shift") is None:
            raise SystemExit("the anchor fit found no offset (its dial does not slow the clock)")
        a.anchor_shift = int(fit["anchor_shift"])
    if (a.anchor_shift or a.anchor_value is not None or gov_set) and not cfg.n_clock:
        raise SystemExit("--anchor-shift / --anchor-value / --anchor-gov: this checkpoint has no pace anchor")
    prep, wins, real_ts = {}, {}, {}
    for sym in symbols:
        t0 = time.time()
        wins[sym] = starts["symbols"][sym]["windows"][: a.windows]
        stream = book.relabel_ids(pack.read(sym))
        real_ts[sym] = np.asarray(stream["ts"], np.int64)
        prep[sym] = prepare_symbol(api2, model, stream, [w["g0"] for w in wins[sym]], c, a.anchor_shift, a.anchor_value)
        print(f"{sym}: {len(wins[sym])} starts prepared in {time.time() - t0:.1f} s", flush=True)
    t_prep = time.time() - t_all

    groups = []                                           # (name, messages, jobs)
    if deep_on:
        groups.append(("deep", n_deep, [(s, j) for s in symbols for j, w in enumerate(wins[s]) if w["deep"]]))
        groups.append(("main", n_main, [(s, j) for s in symbols for j, w in enumerate(wins[s]) if not w["deep"]]))
    else:
        groups.append(("main", n_main, [(s, j) for s in symbols for j, w in enumerate(wins[s])]))
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    total, per_group, all_stopped = None, {}, []
    gov_traces = {}                                       # group -> per batch: (message, mean c, min, max) every 100 messages
    clock = {}                                            # symbol -> depth -> per rollout times (clock_times)
    i_ts = api2.T.STREAM_COLS.index("ts")
    root = Path(a.out) / a.label
    for name, n_msg, jobs in groups:
        if not jobs:
            continue
        n = min(n_msg, a.limit_messages) if a.limit_messages else n_msg
        res = {}                                          # symbol -> list of (j, (n, 10) rows)
        g_info, t0 = None, time.time()
        for b0 in range(0, len(jobs), batch):
            part = jobs[b0:b0 + batch]
            stp = start_many(model, prep, part)
            rngs = [np.random.default_rng([int(a.seed), int(prep[s]["idx"][j])]) for s, j in part]      # generate2's seeding
            gov = None
            if gov_set:
                k = gov_set["k"]
                hist = np.stack([real_ts[s][int(prep[s]["idx"][j]) - k - 1:int(prep[s]["idx"][j])] for s, j in part])
                gov = AnchorGovernor(np.array([prep[s]["anchor_real"][j] for s, j in part]), hist, k, fit["slope"], gov_set["c0"],
                                     gov_set["phi"], gov_set["bound"])
                stp.clock = gov.clock()
            out, info, n_valid, stopped = sample_long(api2, stp, n, rngs, progress=max(n // 8, 1), time_tilt=a.time_tilt, time_long_bias=a.time_long_bias, gov=gov)
            if gov is not None:
                gov_traces.setdefault(name, []).append(gov.trace)
            g_info = add_info(g_info, info)
            for (s, j), rows, nv in zip(part, out, n_valid):
                res.setdefault(s, []).append((j, rows, int(nv)))
                depths = starts["sets"]["deep" if name == "deep" else "main"]["depths"]
                clock_times(clock.setdefault(s, {}), rows[:int(nv), i_ts], real_ts[s], wins[s][j], depths,
                            None if not cfg.n_clock else (int(prep[s]["clock"][j, 0]), int(prep[s]["anchor_real"][j])))
            for e in stopped:                              # which rollout, and the book it could not go on from
                k = e.pop("stream")
                s, j = part[k]
                e.update({"symbol": s, "real_id": wins[s][j]["real_id"], "group": name})
                e["last_time_ns"] = int(out[k, e["at_message"] - 1, 0]) if e["at_message"] else None
                e.update(book_facts(stp.states[k]))
                all_stopped.append(e)
                print(f"  STOPPED: {e}", flush=True)
            print(f"  {name}: batch of {len(part)} rollouts x {n} messages in {info['sample_seconds']:.0f} s "
                  f"({len(part) * n / info['sample_seconds']:.0f} messages per second, {1000 * info['sample_seconds'] / n:.1f} ms per step)", flush=True)
            del stp
        per_group[name] = {"rollouts": len(jobs), "messages_per_rollout": n, "sample_seconds": round(g_info["sample_seconds"], 1),
                           "messages_per_second": round(g_info["messages"] / max(g_info["sample_seconds"], 1e-9), 1),
                           "milliseconds_per_step": round(1000 * g_info["sample_seconds"] / (n * -(-len(jobs) // batch)), 2),
                           "wall_seconds": round(time.time() - t0, 1)}
        total = add_info(total, g_info)
        if a.limit_messages:
            continue
        for s, lst in res.items():
            js = [j for j, _, _ in lst]
            rows = np.stack([r for _, r, _ in lst])        # (W, n, 10)
            cols = {k: rows[:, :, api2.T.STREAM_COLS.index(k)].astype(api2.T.STREAM_TYPES[api2.T.STREAM_COLS.index(k)]) for k in KEEP}
            (root / s).mkdir(parents=True, exist_ok=True)
            if cfg.n_clock:                                 # the anchor each rollout was held at, and the real one of its start
                cols["anchor"] = np.array([prep[s]["clock"][j, 0] for j in js])
                cols["anchor_real"] = np.array([prep[s]["anchor_real"][j] for j in js])
            np.savez_compressed(root / s / f"rollouts_{name}.npz", real_id=np.array([wins[s][j]["real_id"] for j in js]),
                                g0=np.array([wins[s][j]["g0"] for j in js]), n_valid=np.array([nv for _, _, nv in lst]), **cols)
    smoke = a.windows is not None or a.limit_messages is not None or a.symbols is not None
    total.update({"label": a.label, "date": DATE, "checkpoint": str(a.ckpt), "checkpoint_sha256": sha, "parameters": n_par,
                  "config": {k: getattr(cfg, k) for k in ("n_ctx", "d_model", "n_layer", "n_head", "schema", "variant", "pos", "n_symbols")},
                  "seed": int(a.seed), "context_messages": c, "time_tilt": float(a.time_tilt), "time_long_bias": float(a.time_long_bias),
                  "temperature": 1.0, "batch_limit": batch, "groups": per_group, "symbols": {s: len(wins[s]) for s in symbols},
                  "deep_sampled": bool(deep_on), "smoke": bool(smoke), "limit_messages": a.limit_messages,
                  "stopped_rollouts": all_stopped,
                  "stopped_rule": "no valid message in 1,001 draws of one message (the last 951 as forced plain adds): the rollout ends there",
                  "messages_per_second": round(total["messages"] / max(total["sample_seconds"], 1e-9), 1),
                  "fraction_of_messages_with_a_rejection": total["messages_with_a_rejection"] / max(total["messages"], 1),
                  "prepare_seconds": round(t_prep, 1), "wall_seconds": round(time.time() - t_all, 1), "device": a.device,
                  "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if a.device.startswith("cuda") else None,
                  "starts_made": starts["made"], "pack_sha256": starts["pack_sha256"],
                  "anchor": bool(cfg.n_clock), "anchor_shift": int(a.anchor_shift), "anchor_value": a.anchor_value,
                  "anchor_fit": fit and {k: fit[k] for k in ("anchor_shift", "slope", "date", "trace", "checkpoint_sha256")},
                  "anchor_governor": gov_set and {**gov_set, "slope": fit["slope"], "rule": "AnchorGovernor of cloud_sample_long.py",
                                                  "mean_offset_every_100_messages": gov_traces},
                  "anchor_kind": None if not cfg.n_clock else "forward (held: the rate of the 2,048 messages before the start)"
                  if getattr(model, "extra", {}).get("config", {}).get("anchor") == "forward" else "trailing 30 minutes",
                  "clock_summary": clock_summary(clock, starts, wins),
                  "script": "cloud_sample_long.py (experiments/15_pace_anchor)", "when": time.strftime("%Y-%m-%d %H:%M:%S")})
    for set_name, by_depth in total["clock_summary"].items():
        print(f"CLOCK {set_name}: " + "  ".join(f"{d}: {v['time_ratio']:.2f}" for d, v in by_depth.items() if v["time_ratio"]), flush=True)
    print(f"{a.label}: {total['messages']} messages in {total['sample_seconds']:.0f} s ({total['messages_per_second']:.0f} per second), "
          f"rejected draws {total['rejected_draws']}, forced adds {total['repaired_messages_forced_add']}, stopped rollouts {len(all_stopped)}, wall {total['wall_seconds']:.0f} s, "
          f"peak GPU {total['peak_gpu_mb']} MB", flush=True)
    if a.limit_messages:
        print("SPEED " + json.dumps({"label": a.label, "groups": per_group, "peak_gpu_mb": total["peak_gpu_mb"], "batch_limit": batch}), flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    (root / "clock.json").write_text(json.dumps(clock))
    done.write_text(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
