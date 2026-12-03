# Author: Claude Code, 2026-12-01
"""Streams of symbols OUTSIDE the 24-symbol panel on the validation day, for phase B of the
scorecard: one pass over the raw day file (read-only) with lobzip.scale.wide.

    ../../.venv/bin/python make_pack.py SYM [SYM ...]

Writes data/sim12/packs/streams_2019-12-30.{pack,json} (a pack as experiment 08 defines it:
`wide.Pack("2019-12-30", pack_dir).read(SYM)` is the stream, exactly what
lobzip.data.load_stream returns for a panel symbol). The candidate list is wider than what is
scored: the choice is made from the streams. CPU only.
"""
from __future__ import annotations

import sys

from lobzip.scale import wide

from common import DATE, OUT, log

if __name__ == "__main__":
    symbols = [s.upper() for s in sys.argv[1:]]
    index = wide.convert_day(DATE, symbols, pack_dir=OUT / "packs", log=log)
    log(f"absent {index['absent']}, failed {index['failed']}")
