"""CPU, one pass over the raw file of the TRAIN day 2019-10-30: the streams of experiment 08's 231
awkward symbols, written to data/tok09b/awkward (the pack experiment 08 wrote under data/wide/awkward
was no longer on disk when this check started). Same converter, same symbol list, other folder."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_b import AWK_DATE, BIG, E08, no_test_day
from lobzip.scale import wide

if __name__ == "__main__":
    sample = json.loads((E08 / "runs" / "awkward_sample.json").read_text())
    assert sample["date"] == AWK_DATE
    index = wide.convert_day(no_test_day(AWK_DATE), list(sample["sample"]), pack_dir=BIG / "awkward")
    print("absent:", index["absent"], "failed:", index["failed"])
