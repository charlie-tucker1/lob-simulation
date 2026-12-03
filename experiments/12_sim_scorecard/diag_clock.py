# Author: Claude Code, 2026-12-01
"""Why does a model's simulated clock run fast? Three measurements and the tool of the repair.

    ../../.venv/bin/python diag_clock.py calib   --ckpt F --tag T --symbols INTC AAPL ...
    ../../.venv/bin/python diag_clock.py rollout --ckpt F --tag T --date 2019-10-30 --symbols INTC ...
                                                 [--context 64] [--tilt 0.0] [--seed 0] [--windows N]
    ../../.venv/bin/python diag_clock.py existing --labels ladder_M_5d_2p_seed0 M_v2c_4x_seed0 ...
    ../../.venv/bin/python diag_clock.py drift   --ckpt F --tag T --symbols INTC ... [--modes free real_gaps real_rest]
    ../../.venv/bin/python diag_clock.py long    --ckpt F --tag T [--symbols INTC AAPL SIRI] [--messages 4000] [--block 250]
                                                 [--windows 48] [--context N] [--seed 0] [--device cpu]

calib     Teacher forced on the validation day, on the scorecard's own windows (the 400 real
          messages after each start, the real stream fed in, nothing sampled into the state).
          At every message the model's distribution of the time octave is read with the type
          summed out, p(octave) = sum_t p(t) p(octave | t), and averaged; next to it the real
          frequency of each octave. Also one time gap is DRAWN per message from the model's
          one-step distribution (type, octave, two mantissa slots, raw bits) and thrown away:
          its mean and its shares above 10 ms, 100 ms and 1 s against the real gaps.
rollout   Free-running rollouts (lobzip/nn/api2.py) on any day whose stream exists, windows by
          the scorecard's rule, compared with the real continuation of the same windows: time
          spanned by the 400 messages, gap shares, mean gap, first against last hundred messages.
          --context is the number of real messages in the attention window at the start,
          --tilt the sampler's clock repair. Nothing is scored with the benchmark here.
existing  The same clock numbers for rollouts already on disk (validation day, any label, all
          symbols that have it).
drift     Where the feedback runs (see drift_symbol): the model's own probability of a long gap
          along a rollout, with everything sampled, with the real clock, and with the real content.
long      Long rollouts (added 2026-12-01 for models with a long attention window; see long_symbol):
          the scorecard generates 400 messages, and a model whose window starts with 1,024 real
          messages can hardly drift inside 400 of its own. This rolls a checkpoint out for
          --messages (default 4,000) from some of the scorecard's windows on the validation day and
          gives, per block of --block messages, the market time the simulated block spans over the
          time the real block at the same place of the real continuation spans. 1 = the real pace,
          below 1 = the simulated clock runs fast. Nothing is scored with the benchmark.
          With --device cuda start it as `flock data/gpu.lock ...` (and mind the battery rule).

A time octave k is a gap of 2^(k-1) to 2^k ns (0 = no gap); octave 24 starts at 8.4 ms, 28 at
134 ms, 31 at 1.07 s. Results: results.json key `clock` (calibration, rollouts, existing).
Only 2019-12-30 and train days are read; the test day is refused.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from lobzip import book, data
from lobzip.nn import api2
from lobzip.nn import tokens as T
from lobzip.nn import tokens2 as T2
from lobzip.nn.model import load_model

from common import DATE, N_CONTEXT_ROWS, N_ROWS, OUT, SYMBOL, T_HI, T_LO, load_starts_of, log, real_stream_of, sym_root, update_results_at

MS = 10**6
N_OCT = T2.VOCAB[T2.S_DT_OCT]
EDGES = {"above_8.4ms": 24, "above_134ms": 28, "above_1.07s": 31}      # octave classes at or above


def windows_of(symbol, date):
    """(renumbered stream, windows) of a symbol-day. The validation day: the scorecard's own
    windows. Another day: the same rule (make_starts.plan), applied to that day's stream."""
    if date == data.TEST_DATE:
        raise SystemExit("the test day is never read")
    if date == DATE:
        return real_stream_of(symbol), load_starts_of(symbol)["windows"]
    raw = data.load_stream(symbol, date)
    ts = raw["ts"]
    m_lo, m_hi = int(np.searchsorted(ts, T_LO)), int(np.searchsorted(ts, T_HI))
    first_row = np.concatenate([[0], np.cumsum(1 + (raw["type"][m_lo:m_hi] == data.T_U).astype(np.int64))])
    rows = int(first_row[-1])
    n = min(200, rows // 900)
    stride = rows // n
    windows = []
    for k in range(n):
        p = k * stride + N_CONTEXT_ROWS
        j = int(np.searchsorted(first_row, p, side="right") - 1)
        g0 = m_lo + j + (1 if first_row[j] != p else 0)
        windows.append({"real_id": k + 1, "g0": g0, "t0_ns": int(ts[g0 - 1])})
    return book.relabel_ids(raw), windows


def clock_stats(ts, t0):
    """ts int64 (W, n): the times of n messages after the clock t0 (W,). Numbers about the clock."""
    ts, t0 = np.asarray(ts, np.int64), np.asarray(t0, np.int64)
    gaps = np.diff(np.concatenate([t0[:, None], ts], 1), axis=1)
    span = (ts[:, -1] - t0) / 1e9
    n = ts.shape[1]
    q = n // 4
    first = (ts[:, q - 1] - t0) / 1e9
    last = (ts[:, -1] - ts[:, n - q - 1]) / 1e9
    return {"windows": int(len(ts)), "messages": int(gaps.size), "span_s_median": float(np.median(span)), "span_s_mean": float(span.mean()),
            "gap_ms_mean": float(gaps.mean() / MS), "gap_ms_median": float(np.median(gaps) / MS),
            "share_above_10ms": float((gaps > 10 * MS).mean()), "share_above_100ms": float((gaps > 100 * MS).mean()),
            "share_above_1s": float((gaps > 1000 * MS).mean()), "share_zero": float((gaps == 0).mean()),
            "span_first_quarter_s_median": float(np.median(first)), "span_last_quarter_s_median": float(np.median(last)),
            "span_first_quarter_s_mean": float(first.mean()), "span_last_quarter_s_mean": float(last.mean()),
            "_span": span}


def compare(gen, real):
    """Generated against real clock numbers of the same windows."""
    out = {"generated": {k: v for k, v in gen.items() if not k.startswith("_")},
           "real": {k: v for k, v in real.items() if not k.startswith("_")}}
    ratio = gen["_span"] / np.maximum(real["_span"], 1e-9)
    out["span_ratio_of_medians"] = gen["span_s_median"] / real["span_s_median"]
    out["span_ratio_of_means"] = gen["span_s_mean"] / real["span_s_mean"]
    out["span_ratio_per_window_geometric_mean"] = float(np.exp(np.mean(np.log(np.maximum(ratio, 1e-12)))))
    out["mean_gap_ratio"] = gen["gap_ms_mean"] / real["gap_ms_mean"]
    for k in ("share_above_10ms", "share_above_100ms", "share_above_1s"):
        out[k + "_generated_over_real"] = gen[k] / real[k] if real[k] else None
    return out


def real_clock(stream, windows, n=N_ROWS):
    g0 = np.array([w["g0"] for w in windows])
    ts = stream["ts"][g0[:, None] + np.arange(n)[None, :]]
    return clock_stats(ts, stream["ts"][g0 - 1])


def draw(p, rng):
    """One class per row of a (R, V) probability array."""
    cdf = np.cumsum(p, 1)
    u = rng.random(len(p)) * cdf[:, -1]
    return np.minimum((cdf < u[:, None]).sum(1), p.shape[1] - 1)


@torch.no_grad()
def calib_symbol(model, symbol, seed=0):
    stream, windows = windows_of(symbol, DATE)
    day = api2.Day2(model, stream)
    g0 = np.array([w["g0"] for w in windows])
    stp = api2.start_stepper(day, g0)
    z, B = day.z, len(g0)
    rows = np.arange(B)
    rng = np.random.default_rng(seed)
    dev = stp.dev
    p_sum = np.zeros(N_OCT)                       # sum of the predicted octave distribution, type summed out
    p_sum_given_type = np.zeros(N_OCT)            # the same given the real type (the slot as it is coded)
    real_count = np.zeros(N_OCT)
    type_sum, type_count = np.zeros(7), np.zeros(7)
    drawn, real_gap = [], []
    types = [torch.full((B,), t, device=dev) for t in range(7)]
    for m in range(N_ROWS):
        g = g0 + m
        stp.begin()
        z0 = stp.z0
        p_type = model.head_probs(z0, T2.S_TYPE).cpu().numpy()                       # (B, 7)
        p_oct_t = np.stack([model.head_probs(z0 + model.head_emb(T2.S_TYPE, types[t]), T2.S_DT_OCT).cpu().numpy()
                            for t in range(7)], 1)                                   # (B, 7, 48)
        p_oct = (p_type[:, :, None] * p_oct_t).sum(1)
        p_sum += p_oct.sum(0)
        type_sum += p_type.sum(0)
        rt = z["tok"][g, T2.S_TYPE].astype(np.int64)
        ro = z["tok"][g, T2.S_DT_OCT].astype(np.int64)
        p_sum_given_type += p_oct_t[rows, rt].sum(0)
        np.add.at(real_count, ro, 1)
        np.add.at(type_count, rt, 1)
        # one gap drawn from the one-step distribution: type, octave, mantissa 1, mantissa 2, raw bits
        t_s = draw(p_type, rng)
        zz = z0 + model.head_emb(T2.S_TYPE, torch.from_numpy(t_s).to(dev))
        o_s = draw(p_oct_t[rows, t_s], rng)
        zz = zz + model.head_emb(T2.S_DT_OCT, torch.from_numpy(o_s).to(dev))
        nb = np.maximum(o_s - 1, 0)
        b1 = np.minimum(4, nb)
        b2 = np.minimum(4, nb - b1)
        low = nb - b1 - b2
        m1 = draw(model.head_probs(zz, T2.S_DT_M1).cpu().numpy(), rng)
        m1 = np.where(b1 > 0, np.minimum(m1, (1 << b1) - 1), 0)
        zz = zz + model.head_emb(T2.S_DT_M1, torch.from_numpy(m1).to(dev)) * torch.from_numpy(o_s >= 2).to(dev)[:, None]
        m2 = draw(model.head_probs(zz, T2.S_DT_M2).cpu().numpy(), rng)
        m2 = np.where(b2 > 0, np.minimum(m2, (1 << b2) - 1), 0)
        raw = (rng.random(B) * (1 << low)).astype(np.int64)
        dt = np.where(o_s == 0, 0, (1 << nb) + (m1 << (nb - b1)) + (m2 << low) + raw)
        drawn.append(dt)
        real_gap.append(day.z["rawv"][g, T.R_DT] * 0 + (stream["ts"][g] - stream["ts"][g - 1]))

        # now the real message goes in
        def choose(s, r, probs):
            return z["tok"][g[r], s].astype(np.int64)

        def choose_raw(col, r, bits):
            return z["rawv"][g[r], col]

        dead = stp.run(rows, choose, choose_raw)
        assert not dead.any() and not stp.commit(rows).any(), "the real message did not apply"
        stp.advance()
    n = B * N_ROWS
    drawn, real_gap = np.concatenate(drawn), np.concatenate(real_gap)
    pred, real = p_sum / n, real_count / n
    k = np.arange(N_OCT)
    res = {"symbol": symbol, "messages": int(n), "windows": int(B),
           "octave_probability_predicted": [round(float(x), 6) for x in pred],
           "octave_probability_predicted_given_real_type": [round(float(x), 6) for x in p_sum_given_type / n],
           "octave_frequency_real": [round(float(x), 6) for x in real],
           "mean_octave_predicted": float((pred * k).sum()), "mean_octave_real": float((real * k).sum()),
           "type_probability_predicted": [round(float(x), 5) for x in type_sum / n],
           "type_frequency_real": [round(float(x), 5) for x in type_count / n],
           "largest_absolute_octave_difference": float(np.abs(pred - real).max()),
           "one_step_draw": {"gap_ms_mean": float(drawn.mean() / MS), "share_above_10ms": float((drawn > 10 * MS).mean()),
                             "share_above_100ms": float((drawn > 100 * MS).mean()), "share_above_1s": float((drawn > 1000 * MS).mean()),
                             "share_zero": float((drawn == 0).mean())},
           "real": {"gap_ms_mean": float(real_gap.mean() / MS), "share_above_10ms": float((real_gap > 10 * MS).mean()),
                    "share_above_100ms": float((real_gap > 100 * MS).mean()), "share_above_1s": float((real_gap > 1000 * MS).mean()),
                    "share_zero": float((real_gap == 0).mean())}}
    for name, lo in EDGES.items():
        res[f"predicted_{name}"] = float(pred[lo:].sum())
        res[f"real_{name}"] = float(real[lo:].sum())
    res["one_step_mean_gap_over_real"] = res["one_step_draw"]["gap_ms_mean"] / res["real"]["gap_ms_mean"]
    return res


def cmd_calib(a):
    model = load_model(a.ckpt, a.device)
    for sym in a.symbols:
        t0 = time.time()
        res = calib_symbol(model, sym)
        res.update({"checkpoint": str(a.ckpt), "script": "diag_clock.py calib", "seconds": round(time.time() - t0, 1)})
        update_results_at(["clock", "calibration", a.tag, sym], res)
        log(f"{a.tag} {sym}: mean octave predicted {res['mean_octave_predicted']:.3f} real {res['mean_octave_real']:.3f}; "
            + "; ".join(f"{k} predicted {res['predicted_' + k]:.4f} real {res['real_' + k]:.4f}" for k in EDGES)
            + f"; one-step mean gap {res['one_step_draw']['gap_ms_mean']:.1f} ms, real {res['real']['gap_ms_mean']:.1f} ms; "
              f"above 10 ms {res['one_step_draw']['share_above_10ms']:.4f} / {res['real']['share_above_10ms']:.4f}; "
              f"above 100 ms {res['one_step_draw']['share_above_100ms']:.4f} / {res['real']['share_above_100ms']:.4f}")


def rollout_symbol(model, symbol, date, seed=0, context=None, tilt=0.0, n_windows=None, keep=None, long_bias=0.0, governor=False,
                   horizon=64):
    stream, windows = windows_of(symbol, date)
    if n_windows:
        windows = [windows[int(i)] for i in np.linspace(0, len(windows) - 1, n_windows)]
    day = api2.Day2(model, stream)
    out, info = api2.generate2(model, day, [w["g0"] for w in windows], n_messages=N_ROWS, seed=seed, context=context, time_tilt=tilt,
                               time_long_bias=long_bias, clock_governor=governor, clock_horizon=horizon)
    t0 = np.array([w["t0_ns"] for w in windows])
    res = compare(clock_stats(out["ts"], t0), real_clock(stream, windows))
    res.update({"symbol": symbol, "date": date, "seed": seed, "context_messages": info["context_messages"], "time_tilt": float(tilt), "time_long_bias": float(long_bias),
                "clock_governor": bool(governor), "governor_mean_tilt_by_quarter": info.get("governor_mean_tilt_by_quarter"),
                "rejected_draws": info["rejected_draws"], "draws": info["draws"], "forced_adds": info["repaired_messages_forced_add"],
                "sample_seconds": round(info["sample_seconds"], 1)})
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        np.savez(keep / f"{symbol}.npz", real_id=np.array([w["real_id"] for w in windows]), **out)
    return res


def cmd_rollout(a):
    torch.set_num_threads(4)
    model = load_model(a.ckpt, a.device)
    for sym in a.symbols:
        key = (f"{a.tag} {a.date} context {a.context or model.cfg.n_ctx // 2} tilt {a.tilt:g}" + (f" long_bias {a.long_bias:g}" if a.long_bias else "")
               + (" governor" + ("" if a.horizon == 64 else f" horizon {a.horizon}") if a.governor else "") + f" seed {a.seed}"
               + (f" windows {a.windows}" if a.windows else ""))
        res = rollout_symbol(model, sym, a.date, a.seed, a.context, a.tilt, a.windows,
                             keep=OUT / "clock" / key.replace(" ", "_") if a.keep else None, long_bias=a.long_bias, governor=a.governor,
                             horizon=a.horizon)
        res["clock_horizon"] = a.horizon if a.governor else None
        res.update({"checkpoint": str(a.ckpt), "script": "diag_clock.py rollout"})
        update_results_at(["clock", "rollouts", key, sym], res)
        g, r = res["generated"], res["real"]
        log(f"{key} {sym}: span median {g['span_s_median']:.2f} s against real {r['span_s_median']:.2f} s (ratio {res['span_ratio_of_medians']:.2f}; "
            f"per window {res['span_ratio_per_window_geometric_mean']:.2f}); mean gap {g['gap_ms_mean']:.1f} / {r['gap_ms_mean']:.1f} ms; "
            f"above 10 ms {g['share_above_10ms']:.3f} / {r['share_above_10ms']:.3f}; above 100 ms {g['share_above_100ms']:.3f} / {r['share_above_100ms']:.3f}; "
            f"first quarter {g['span_first_quarter_s_median']:.2f} / {r['span_first_quarter_s_median']:.2f} s, "
            f"last quarter {g['span_last_quarter_s_median']:.2f} / {r['span_last_quarter_s_median']:.2f} s")


def drift_symbol(model, symbol, mode, seed=0, tilt=0.0, long_bias=0.0):
    """One rollout per window with the model's own view of the clock recorded at every step:
    its probability that the next gap is 8.4 ms or longer (octave 24 or above, given the type it
    drew, first draw of each message), averaged over the windows, by position 1 .. 400.
      free        everything sampled (the sampler as it is)
      real_gaps   the time gap of every message is the REAL one of the same position; type, order,
                  price and size are sampled: the clock is real, the content is the model's
      real_rest   the other way round: the real messages, only their time gaps are sampled
    Rejections as in the sampler (the whole message is drawn again)."""
    stream, windows = windows_of(symbol, DATE)
    day = api2.Day2(model, stream)
    g0 = np.array([w["g0"] for w in windows])
    stp = api2.start_stepper(day, g0)
    z, B = day.z, len(g0)
    rngs = [np.random.default_rng([seed, int(p)]) for p in g0]
    mvocab = np.asarray(model.mpid_vocab)
    time_slots = (T2.S_DT_OCT, T2.S_DT_M1, T2.S_DT_M2)
    tilt_w = None if not (tilt or long_bias) else np.exp(tilt * np.arange(N_OCT) + long_bias * (np.arange(N_OCT) >= api2.LONG_OCTAVE))[None, :]
    p24, p28, n_first = np.zeros(N_ROWS), np.zeros(N_ROWS), np.zeros(N_ROWS)
    ts = np.zeros((B, N_ROWS), np.int64)
    types = np.zeros((N_ROWS, 7), np.int64)
    rejected = 0
    for m in range(N_ROWS):
        stp.begin()
        todo = np.arange(B)
        tries = np.zeros(B, np.int64)

        def choose(s, rows, probs):
            if s == T2.S_DT_OCT:
                f = tries[rows] == 0
                p24[m] += probs[f, 24:].sum(); p28[m] += probs[f, 28:].sum(); n_first[m] += f.sum()
            is_time = s in time_slots
            if (is_time and mode == "real_gaps") or (not is_time and mode == "real_rest"):
                return z["tok"][g0[rows] + m, s].astype(np.int64)
            if tilt_w is not None and s == T2.S_DT_OCT:
                probs = probs * tilt_w
            cdf = np.cumsum(probs, 1)
            u = np.array([rngs[j].random() for j in rows]) * cdf[:, -1]
            return np.minimum((cdf < u[:, None]).sum(1), probs.shape[1] - 1)

        def choose_raw(col, rows, bits):
            is_time = col == T.R_DT
            if (is_time and mode == "real_gaps") or (not is_time and mode == "real_rest"):
                return z["rawv"][g0[rows] + m, col]
            if col == T.R_SUB:
                return np.array([rngs[j].integers(1, 100) for j in rows], np.int64)
            if col == T.R_MPID:
                return np.array([mvocab[rngs[j].integers(0, len(mvocab))] for j in rows], np.int64)
            return np.array([rngs[j].integers(0, 1 << int(b)) for j, b in zip(rows, bits)], np.int64)

        while len(todo):
            dead = stp.run(todo, choose, choose_raw)
            bad = dead.copy()
            ok = np.flatnonzero(~dead)
            if len(ok):
                bad[ok] = stp.commit(todo[ok])
            tries[todo[bad]] += 1
            rejected += int(bad.sum())
            if (tries > 500).any():
                raise RuntimeError("no valid message found")
            todo = todo[bad]
        ts[:, m] = stp.strm[:, 0]
        types[m] = np.bincount(stp.tok[:, T2.S_TYPE], minlength=7)
        stp.advance()
    t0 = np.array([w["t0_ns"] for w in windows])
    res = compare(clock_stats(ts, t0), real_clock(stream, windows))
    q = N_ROWS // 4
    real_oct = z["tok"][g0[:, None] + np.arange(N_ROWS)[None, :], T2.S_DT_OCT]
    real_type = z["tok"][g0[:, None] + np.arange(N_ROWS)[None, :], T2.S_TYPE]
    res.update({"symbol": symbol, "mode": mode, "seed": seed, "time_tilt": float(tilt), "time_long_bias": float(long_bias), "rejected_draws": rejected,
                "predicted_share_at_or_above_8.4ms_by_quarter": [float(p24[i * q:(i + 1) * q].sum() / n_first[i * q:(i + 1) * q].sum()) for i in range(4)],
                "predicted_share_at_or_above_134ms_by_quarter": [float(p28[i * q:(i + 1) * q].sum() / n_first[i * q:(i + 1) * q].sum()) for i in range(4)],
                "real_share_at_or_above_8.4ms_by_quarter": [float((real_oct[:, i * q:(i + 1) * q] >= 24).mean()) for i in range(4)],
                "real_share_at_or_above_134ms_by_quarter": [float((real_oct[:, i * q:(i + 1) * q] >= 28).mean()) for i in range(4)],
                "predicted_share_at_or_above_8.4ms_first_20_messages": float(p24[:20].sum() / n_first[:20].sum()),
                "predicted_share_at_or_above_8.4ms_messages_21_to_64": float(p24[20:64].sum() / n_first[20:64].sum()),
                "generated_type_shares_by_quarter_AFDXECU": [[round(float(x), 4) for x in types[i * q:(i + 1) * q].sum(0) / types[i * q:(i + 1) * q].sum()] for i in range(4)],
                "real_type_shares_AFDXECU": [round(float(x), 4) for x in np.bincount(real_type.ravel(), minlength=7) / real_type.size],
                "predicted_share_at_or_above_8.4ms_by_position": [round(float(x), 4) for x in p24 / np.maximum(n_first, 1)]})
    return res


def cmd_drift(a):
    model = load_model(a.ckpt, a.device)
    for sym in a.symbols:
        for mode in a.modes:
            res = drift_symbol(model, sym, mode, a.seed, a.tilt, a.long_bias)
            res.update({"checkpoint": str(a.ckpt), "script": "diag_clock.py drift"})
            key = f"{a.tag} {mode}" + (f" tilt {a.tilt:g}" if a.tilt else "") + (f" long_bias {a.long_bias:g}" if a.long_bias else "")
            update_results_at(["clock", "drift", key, sym], res)
            g, r = res["generated"], res["real"]
            log(f"{key} {sym}: model's P(gap >= 8.4 ms) by quarter {[round(x, 3) for x in res['predicted_share_at_or_above_8.4ms_by_quarter']]} "
                f"(real {[round(x, 3) for x in res['real_share_at_or_above_8.4ms_by_quarter']]}); span ratio {res['span_ratio_of_medians']:.2f}; "
                f"quarter spans first {g['span_first_quarter_s_median']:.2f} / {r['span_first_quarter_s_median']:.2f}, last {g['span_last_quarter_s_median']:.2f} / {r['span_last_quarter_s_median']:.2f}; "
                f"types by quarter {res['generated_type_shares_by_quarter_AFDXECU'][0]} -> {res['generated_type_shares_by_quarter_AFDXECU'][3]} real {res['real_type_shares_AFDXECU']}")


def long_symbol(model, symbol, n_messages=4000, block=250, seed=0, context=None, n_windows=48, batch=None, cache_gb=1.0,
                keep=None):
    """Rollouts of n_messages from the scorecard's windows of one symbol on the validation day,
    against the real continuation of the same windows, by block of `block` messages.

    Windows: those of the scorecard whose real continuation of n_messages ends before 16:00 (so
    that the real side never runs into the close), `n_windows` of them spread evenly (all if
    there are fewer). The start state is the sampler's: the real book and the last `context`
    real messages in the attention window (default half the model's window).

    For block b (messages b * block + 1 .. (b + 1) * block of every rollout) the result has the
    market time the block spans, simulated and real, as the median and the mean over the
    windows, and three ratios simulated / real: of the medians (the measure of the README's
    part III), of the means, and the geometric mean of the per-window ratios. `cumulative_*` is
    the same for messages 1 .. (b + 1) * block. `window_is_own_output_after` says after how many
    generated messages the attention window holds no real message any more."""
    stream, windows = windows_of(symbol, DATE)
    ts = stream["ts"]
    close = 57_600 * 10**9
    usable = [w for w in windows if w["g0"] + n_messages <= len(ts) and ts[w["g0"] + n_messages - 1] < close]
    if not usable:
        raise SystemExit(f"{symbol}: no window of the scorecard has {n_messages} real messages after it before 16:00")
    if n_windows and len(usable) > n_windows:
        usable = [usable[int(i)] for i in np.linspace(0, len(usable) - 1, n_windows)]
    g0 = np.array([w["g0"] for w in usable])
    n_ctx = model.cfg.n_ctx
    c = n_ctx // 2 if context is None else int(context)
    day = api2.Day2(model, stream)
    if str(next(model.parameters()).device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    out, info = api2.generate2(model, day, g0, n_messages=n_messages, seed=seed, context=context, batch=batch, cache_gb=cache_gb,
                               progress=1000)
    gen = np.concatenate([ts[g0 - 1][:, None], out["ts"]], 1)                 # (W, n + 1): the clock before and after each message
    real = ts[(g0 - 1)[:, None] + np.arange(n_messages + 1)[None, :]]
    edges = np.arange(0, n_messages + 1, block)
    g_span, r_span = np.diff(gen[:, edges], axis=1) / 1e9, np.diff(real[:, edges], axis=1) / 1e9      # (W, blocks) seconds
    g_cum, r_cum = (gen[:, edges[1:]] - gen[:, :1]) / 1e9, (real[:, edges[1:]] - real[:, :1]) / 1e9

    def ratios(g, r):
        return {"ratio_of_medians": [float(x) for x in np.median(g, 0) / np.maximum(np.median(r, 0), 1e-9)],
                "ratio_of_means": [float(x) for x in g.mean(0) / np.maximum(r.mean(0), 1e-9)],
                "ratio_per_window_geometric_mean": [float(x) for x in np.exp(np.log(np.maximum(g, 1e-6) / np.maximum(r, 1e-6)).mean(0))]}

    # the window slides for the first time when it is full: the older half goes, and what stays is
    # the newer half; real messages are gone for good once n_ctx - c + n_ctx / 2 messages were generated
    first_slide = n_ctx - c
    gone = first_slide if c <= n_ctx // 2 else first_slide + n_ctx // 2
    res = {"symbol": symbol, "date": DATE, "seed": int(seed), "messages": int(n_messages), "block": int(block),
           "windows": int(len(g0)), "windows_of_the_scorecard": len(windows), "real_ids": [int(w["real_id"]) for w in usable],
           "n_ctx": int(n_ctx), "context_messages": int(c), "window_first_slides_after": int(first_slide),
           "window_is_own_output_after": int(gone),
           "block_end": [int(x) for x in edges[1:]],
           "simulated_block_seconds_median": [float(x) for x in np.median(g_span, 0)],
           "real_block_seconds_median": [float(x) for x in np.median(r_span, 0)],
           "simulated_block_seconds_mean": [float(x) for x in g_span.mean(0)],
           "real_block_seconds_mean": [float(x) for x in r_span.mean(0)],
           "by_block": ratios(g_span, r_span), "cumulative": ratios(g_cum, r_cum),
           "rollouts_whose_clock_passed_16h": int((gen[:, -1] > close).sum()),
           "rejected_draws": int(info["rejected_draws"]), "draws": int(info["draws"]),
           "forced_adds": int(info["repaired_messages_forced_add"]), "batch": int(info["batch"]),
           "sample_seconds": round(info["sample_seconds"], 1), "messages_per_second": round(info["messages_per_second"], 1),
           "device": info["device"],
           "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if info["device"].startswith("cuda") else None}
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        np.savez(keep / f"{symbol}.npz", real_id=np.array(res["real_ids"]), g0=g0, ts_before=ts[g0 - 1], ts_simulated=out["ts"],
                 ts_real=real[:, 1:])
    return res


def cmd_long(a):
    model = load_model(a.ckpt, a.device)
    c = a.context or model.cfg.n_ctx // 2
    key = f"{a.tag} messages {a.messages} block {a.block} context {c} seed {a.seed} windows {a.windows}"
    for sym in a.symbols:
        t0 = time.time()
        res = long_symbol(model, sym, a.messages, a.block, a.seed, a.context, a.windows, a.batch, a.cache_gb,
                          keep=OUT / "clock_long" / key.replace(" ", "_"))
        res.update({"checkpoint": str(a.ckpt), "script": "diag_clock.py long", "seconds": round(time.time() - t0, 1)})
        update_results_at(["clock", "long", key, sym], res)
        b = res["by_block"]["ratio_of_medians"]
        log(f"{key} {sym}: {res['windows']} windows, window of {res['n_ctx']} messages, {res['context_messages']} real at the start "
            f"(none left after {res['window_is_own_output_after']} generated); simulated / real market time by block of {a.block} "
            f"(ratio of medians): {' '.join(f'{x:.2f}' for x in b)}; first block {b[0]:.2f}, last block {b[-1]:.2f}, "
            f"whole rollout {res['cumulative']['ratio_of_medians'][-1]:.2f}; rejected draws {res['rejected_draws']} of {res['draws']}, "
            f"forced adds {res['forced_adds']}; {res['sample_seconds']:.0f} s of sampling ({res['messages_per_second']:.0f} messages per "
            f"second, batch {res['batch']}, {res['device']}), {res['seconds']:.0f} s in all")


def cmd_existing(a):
    import json

    from common import HERE
    lists = json.loads((HERE / "symbols.json").read_text())
    symbols = a.symbols or [s for g in ("A", "B") for s in lists[g]["symbols"]]
    for label in a.labels:
        ratios = []
        for sym in symbols:
            f = sym_root(sym) / "gen" / label / "rollouts.npz"
            if not f.exists():
                continue
            stream, windows = windows_of(sym, DATE)
            with np.load(f) as z:
                ts, rid = z["ts"], z["real_id"]
            by_id = {w["real_id"]: w for w in windows}
            ws = [by_id[int(r)] for r in rid]
            res = compare(clock_stats(ts[:, :N_ROWS], np.array([w["t0_ns"] for w in ws])), real_clock(stream, ws))
            res.update({"symbol": sym, "label": label, "script": "diag_clock.py existing"})
            update_results_at(["clock", "existing", label, sym], res)
            ratios.append(res["span_ratio_of_medians"])
            g, r = res["generated"], res["real"]
            log(f"{label} {sym}: span ratio {res['span_ratio_of_medians']:.2f}; mean gap {g['gap_ms_mean']:.1f} / {r['gap_ms_mean']:.1f} ms; "
                f"above 10 ms {g['share_above_10ms']:.3f} / {r['share_above_10ms']:.3f}; above 100 ms {g['share_above_100ms']:.3f} / {r['share_above_100ms']:.3f}; "
                f"first quarter {g['span_first_quarter_s_median']:.2f} / {r['span_first_quarter_s_median']:.2f}, last {g['span_last_quarter_s_median']:.2f} / {r['span_last_quarter_s_median']:.2f}")
        if ratios:
            gm = float(np.exp(np.mean(np.log(ratios))))
            update_results_at(["clock", "existing", label, "_all"], {"symbols": len(ratios), "span_ratio_geometric_mean": gm,
                                                                      "span_ratio_min": min(ratios), "span_ratio_max": max(ratios),
                                                                      "script": "diag_clock.py existing"})
            log(f"{label}: {len(ratios)} symbols, span ratio geometric mean {gm:.3f} ({min(ratios):.2f} to {max(ratios):.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib")
    c.add_argument("--ckpt", required=True); c.add_argument("--tag", required=True)
    c.add_argument("--symbols", nargs="+", default=[SYMBOL]); c.add_argument("--device", default="cpu")
    r = sub.add_parser("rollout")
    r.add_argument("--ckpt", required=True); r.add_argument("--tag", required=True)
    r.add_argument("--date", default=DATE); r.add_argument("--symbols", nargs="+", default=[SYMBOL])
    r.add_argument("--context", type=int, default=None); r.add_argument("--tilt", type=float, default=0.0)
    r.add_argument("--long-bias", type=float, default=0.0); r.add_argument("--governor", action="store_true")
    r.add_argument("--horizon", type=int, default=64, help="the governor's horizon in messages")
    r.add_argument("--seed", type=int, default=0); r.add_argument("--windows", type=int, default=None)
    r.add_argument("--device", default="cpu"); r.add_argument("--keep", action="store_true")
    d = sub.add_parser("drift")
    d.add_argument("--ckpt", required=True); d.add_argument("--tag", required=True)
    d.add_argument("--symbols", nargs="+", default=[SYMBOL]); d.add_argument("--modes", nargs="+", default=["free", "real_gaps", "real_rest"])
    d.add_argument("--seed", type=int, default=0); d.add_argument("--tilt", type=float, default=0.0); d.add_argument("--device", default="cpu")
    d.add_argument("--long-bias", type=float, default=0.0)
    e = sub.add_parser("existing")
    e.add_argument("--labels", nargs="+", required=True); e.add_argument("--symbols", nargs="+", default=None)
    g = sub.add_parser("long")
    g.add_argument("--ckpt", required=True); g.add_argument("--tag", required=True)
    g.add_argument("--symbols", nargs="+", default=["INTC", "AAPL", "SIRI"])
    g.add_argument("--messages", type=int, default=4000, help="generated messages per rollout")
    g.add_argument("--block", type=int, default=250, help="messages per block of the report")
    g.add_argument("--windows", type=int, default=48, help="windows per symbol, spread evenly over the scorecard's (0 = all)")
    g.add_argument("--context", type=int, default=None, help="real messages in the attention window at the start (default n_ctx / 2)")
    g.add_argument("--seed", type=int, default=0); g.add_argument("--device", default="cpu")
    g.add_argument("--batch", type=int, default=None); g.add_argument("--cache-gb", type=float, default=1.0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    {"calib": cmd_calib, "rollout": cmd_rollout, "existing": cmd_existing, "drift": cmd_drift, "long": cmd_long}[a.cmd](a)
