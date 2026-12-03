"""Shared by the scripts of experiment 09: paths, the test-day guard, the GPU ledger."""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from lobzip import data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE / "runs"
RUNS.mkdir(exist_ok=True)
BIG = ROOT / "data" / "tok09"                    # everything large this experiment writes
BIG.mkdir(parents=True, exist_ok=True)
MODELS = BIG / "models"
MODELS.mkdir(exist_ok=True)
CODELEN = ROOT / "data" / "codelengths"          # per-message arrays of earlier experiments (read only)
LEDGER = HERE / "gpu_ledger.jsonl"
GPU_LOCK = ROOT / "data" / "gpu.lock"

VAL = data.VAL_DATE
DEV_DATES = tuple(data.TRAIN_DATES) + (data.VAL_DATE,)     # the only days this experiment reads
PAIRS96 = [(s, d) for d in DEV_DATES for s in data.PANEL]
PANEL3 = [(s, d) for d in data.TRAIN_DATES for s in data.PANEL]
WHOLE_DAY = ("AAPL", "AMZN", "QQQ", "INTC")      # symbols scored on the whole validation day
SIZE_S = dict(d_model=128, n_layer=4, n_head=4, d_head=128, d_feat=4)       # the S model of experiment 03
STEPS_1X = 1988                                  # 3 x 2,714,750 message-steps // 4096
BATCH, N_CTX, LR = 32, 128, 1e-3


def no_test_day(date):
    """Every loader of this experiment goes through here: the test day is never read."""
    if date not in DEV_DATES:
        raise ValueError(f"experiment 09 reads train and validation days only, not {date}")
    return date


def load_stream(symbol, date):
    return data.load_stream(symbol, no_test_day(date))


@contextmanager
def gpu_job(name, **extra):
    """Record wall time and peak VRAM of one GPU job in gpu_ledger.jsonl (written when the job
    ends, also when it fails)."""
    import torch
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        yield
    finally:
        rec = {"job": name, "sec": round(time.time() - t0, 1),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
               "at": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        with open(LEDGER, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("gpu job", rec, flush=True)


def ledger_seconds(stage=None):
    if not LEDGER.exists():
        return 0.0
    recs = [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]
    return sum(r["sec"] for r in recs if stage is None or r.get("stage") == stage)


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


# ----------------------------------------------------------------------------- the arms of stage A
# variant: the token cache (None = v1). cfg: what is added to the S model's Config. extra: the
# extra input arrays, by their names in pool9 / clocks ("pos_time" and "pos_volume" both reach the
# model as "pos").
_V2 = dict(schema="v2", variant="pcl")
ARMS = {
    "V0": dict(variant=None, cfg={}, extra=()),
    "V1": dict(variant="p", cfg=dict(schema="v2", variant="p"), extra=()),
    "V2": dict(variant="pcl", cfg=dict(_V2), extra=()),
    "V3": dict(variant="pcl", cfg=dict(_V2, ref_exact=True), extra=("refx",)),
    "V4": dict(variant="pcl", cfg=dict(_V2, ref_exact=True, n_clock=16), extra=("refx", "clock")),
    "V5t": dict(variant="pcl", cfg=dict(_V2, ref_exact=True, n_clock=16, pos="time"), extra=("refx", "clock", "pos_time")),
    "V5v": dict(variant="pcl", cfg=dict(_V2, ref_exact=True, n_clock=16, pos="volume"), extra=("refx", "clock", "pos_volume")),
    "V5c": dict(variant="pcl", cfg=dict(_V2, ref_exact=True, n_clock=16, pos="count"), extra=("refx", "clock", "pos_count")),
}
ARM_TEXT = {
    "V0": "v1 tokens (the tokenizer of experiment 03)",
    "V1": "V0 + pmove (test 1)",
    "V2": "V1 + pcache + lcache (tests 2 and 3)",
    "V3": "V2 + exact facts of the referenced order as inputs (test 4)",
    "V4": "V3 + 16 clock features (test 5a)",
    "V5t": "V4 with rotary positions by time instead of the learned index (test 5b)",
    "V5v": "V4 with rotary positions by traded volume instead of the learned index (test 5b)",
    "V5c": "V4 with rotary positions by message count: a control added after the first V5t result (not in the brief)",
}
BLOCK = 16384                                    # the panel sample: blocks 0, 4, 8, ... of 16,384 messages
SAMPLE_EVERY = 4
PANEL_SAMPLE_ROWS = 4_787_911                    # what experiments/06 gpu_score.py scored with EVERY = 4


def run_name(arm, seed):
    return f"{arm}_s{seed}"


def sample_mask(n):
    """Rows of a symbol-day of n messages that belong to the panel sample."""
    m = np.zeros(n, bool)
    for lo in range(0, n, SAMPLE_EVERY * BLOCK):
        m[lo:lo + BLOCK] = True
    return m


def model_extra_key(name):
    """The name under which a model receives an extra input array ("pos_time" -> "pos", "bar_dollar" -> "bar")."""
    return name.split("_")[0] if name.startswith(("pos_", "bar_")) else name

# Stage B: the arm the bar positions are added to (the best schema of stage A; set after stage A)
BAR_BASE = "V2"
