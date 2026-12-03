"""Shared by the scripts of the independent check of experiment 09: paths, the test-day guard, the GPU ledger."""
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                           # this folder is experiments/09_tokenization/check
sys.path.insert(0, str(ROOT))
from lobzip import data  # noqa: E402

RUNS = HERE / "runs"
RUNS.mkdir(exist_ok=True)
BIG = ROOT / "data" / "tok09b"                   # everything large this check writes
BIG.mkdir(parents=True, exist_ok=True)
E09 = ROOT / "experiments" / "09_tokenization"   # the experiment under test: read only
E08 = ROOT / "experiments" / "08_scale_up"       # read only
MODELS09 = ROOT / "data" / "tok09" / "models"    # the builder's checkpoints: read only
LEDGER = HERE / "gpu_ledger.jsonl"
AWK_DATE = "2019-10-30"                          # a train day
VAL = data.VAL_DATE
DEV_DATES = tuple(data.TRAIN_DATES) + (data.VAL_DATE,)
assert "2020-01-30" not in DEV_DATES


def no_test_day(date):
    """Every loader of this check goes through here: the test day is never read."""
    if date not in DEV_DATES:
        raise ValueError(f"the check reads train and validation days only, not {date}")
    return date


def load_stream(symbol, date):
    return data.load_stream(symbol, no_test_day(date))


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


@contextmanager
def gpu_job(name):
    """One line per GPU job in gpu_ledger.jsonl (wall time, peak memory)."""
    import torch
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        yield
    finally:
        rec = {"job": name, "sec": round(time.time() - t0, 1),
               "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
               "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(LEDGER, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("gpu job", rec, flush=True)
