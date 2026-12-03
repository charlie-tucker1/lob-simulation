# Author: Claude Code, 2026-12-01
"""One side of the old-against-new comparison of tests/test_pace.py: runs with whichever `lobzip` the
PYTHONPATH names and writes arrays; the test starts it twice (the untouched package, this experiment's
copy) and compares the files bit for bit. The options of experiment 15 are all off here.

    python old_vs_new.py loss   --out F.npz --expect <package root>
    python old_vs_new.py sample --out F.npz --expect <package root>

loss:   the summed loss and the per-slot loss of fixed batches (CPU, float32) for an untrained small model
        (learned positions, v1 and v2), an untrained rotary model, and the trained 7.6M window-128 checkpoint;
        and three training steps of the resumable trainer on a small pool (the trained weights' checksum).
sample: api2.generate2 on a train day, 3 rollouts of 40 messages from the trained checkpoint (the 400-message
        sampler's path), and the long sampler's batch of two stocks (start_many + sample_long).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PACK_DIR = ROOT / "data" / "sim12" / "cloud"
CKPT = ROOT / "data" / "hf_ckpt" / "ladder_M_5d_2p.pt"
DAY = "2019-10-30"


def vocab():
    return np.array(json.loads((ROOT / "experiments/08_scale_up/assets/mpid_vocab.json").read_text())["codes"], np.int64)


def loss(out):
    from lobzip.nn import tokens as T, tokens2 as T2
    from lobzip.nn.model import Config, LobModel, load_model
    from lobzip.scale import wide
    s = {k: v[:40000].copy() for k, v in wide.Pack(DAY, PACK_DIR).read("AMZN").items()}
    z1 = T.tokenize(s, vocab())
    z2 = T2.from_v1(z1, T2.ALL, vocab())
    res = {}

    def batch(z, starts, n):
        rows = np.array(starts)[:, None] + np.arange(n + 1)[None, :]
        return tuple(torch.from_numpy(z[k][rows]) for k in ("tok", "ctx", "feat")), torch.from_numpy(rows).double()

    torch.manual_seed(0)
    m = LobModel(Config(n_ctx=64, d_model=64, n_layer=2, n_head=4, d_head=64, d_feat=4))
    (tok, ctx, feat), _ = batch(z1, [500, 30000], 64)
    res["v1_index_total"] = m(tok, ctx, feat, total_only=True).detach().numpy()
    res["v1_index_slots"] = m(tok, ctx, feat).detach().numpy()
    torch.manual_seed(1)
    m = LobModel(Config(n_ctx=64, d_model=64, n_layer=2, n_head=4, d_head=64, d_feat=4, schema="v2", variant="pcl", pos="count"))
    (tok, ctx, feat), pos = batch(z2, [500, 30000], 64)
    res["v2_count_total"] = m(tok, ctx, feat, total_only=True, extra={"pos": pos}).detach().numpy()
    res["v2_count_slots"] = m(tok, ctx, feat, extra={"pos": pos}).detach().numpy()
    res["v2_count_init"] = np.concatenate([p.detach().numpy().ravel()[:50] for p in m.parameters()])
    m = load_model(CKPT, "cpu")
    (tok, ctx, feat), pos = batch(z2, [1000, 20000, 39000], m.cfg.n_ctx)
    with torch.no_grad():
        res["trained_total"] = m(tok, ctx, feat, total_only=True, extra={"pos": pos}).numpy()
        res["trained_slots"] = m(tok, ctx, feat, extra={"pos": pos}).numpy()
    # the pool and the trainer
    from lobzip.scale import pool as P, widepool
    from lobzip.scale.trainer import train_resumable
    w = wide.PackWriter(DAY, Path("packs"))
    w.add("AMZN", s)
    w.close(note="test")
    meta = widepool.build_pool("p", [("AMZN", DAY)], Path("packs"), vocab(), workers=1, schema="v2", variant="pcl", log=lambda *x: None)
    res["pool_meta_keys"] = np.array(sorted(meta), dtype="U")
    res["pool_files"] = np.array(sorted(f.name for f in (P.POOLS / "p").iterdir()), dtype="U")
    td = P.PoolData("p", pos="count")
    torch.manual_seed(2)
    m = LobModel(Config(n_ctx=64, d_model=64, n_layer=2, n_head=4, d_head=64, d_feat=4, schema="v2", variant="pcl", pos="count"))
    curve = []
    done, info = train_resumable(m, td, 3, 4, 1e-3, Path("state.pt"), amp=False, log=lambda *x: None,
                                 check=lambda mm: float(sum(p.double().sum() for p in mm.parameters())), check_every=1)
    res["trained3_curve"] = np.array([c["val_bpm"] for c in info["curve"]] + [c["train_bpm"] for c in info["curve"]])
    res["trained3_weights"] = np.concatenate([p.detach().numpy().ravel()[:50] for p in m.parameters()])
    np.savez(out, **res)


def sample(out):
    from lobzip import book
    from lobzip.nn import api2
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    torch.set_num_threads(4)
    model = load_model(CKPT, "cpu")
    pack = wide.Pack(DAY, PACK_DIR)
    res = {}
    streams = {}
    for sym, n in (("AMZN", 30000), ("INTC", 30000)):
        streams[sym] = book.relabel_ids({k: v[:n].copy() for k, v in pack.read(sym).items()})
    day = api2.Day2(model, streams["AMZN"])
    rows, info = api2.generate2(model, day, [9000, 20000, 28000], n_messages=40, seed=0)
    for k, v in rows.items():
        res[f"g_{k}"] = v
    res["g_rejected"] = np.array([info["rejected_draws"], info["draws"]])
    rows, info = api2.generate2(model, api2.Day2(model, streams["AMZN"]), [20000], n_messages=30, seed=1, time_tilt=0.05)
    res["tilt_ts"] = rows["ts"]
    # the long sampler: the file of THIS package's side (the untouched one for the old side)
    here = Path(__file__).resolve().parent
    old_side = Path(api2.__file__).resolve().parents[2] == ROOT
    path = ROOT / "experiments/14_long_scorecard/cloud_sample_long.py" if old_side else here.parent / "sim" / "cloud_sample_long.py"
    spec = importlib.util.spec_from_file_location("csl", str(path))
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    c = model.cfg.n_ctx // 2
    prep = {s: C.prepare_symbol(api2, model, streams[s], [9000, 20000], c) for s in streams}
    jobs = [(s, j) for j in range(2) for s in streams]
    stp = C.start_many(model, prep, jobs)
    rngs = [np.random.default_rng([0, int(prep[s]["idx"][j])]) for s, j in jobs]
    o, info, n_valid, stopped = C.sample_long(api2, stp, 30, rngs)
    res["long_rows"] = o
    res["long_valid"] = n_valid
    np.savez(out, **res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["loss", "sample"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", required=True, help="the folder the lobzip package must come from")
    a = ap.parse_args()
    import lobzip
    assert Path(lobzip.__file__).resolve().parent == Path(a.expect).resolve() / "lobzip", lobzip.__file__
    torch.set_num_threads(4)
    {"loss": loss, "sample": sample}[a.what](a.out)
