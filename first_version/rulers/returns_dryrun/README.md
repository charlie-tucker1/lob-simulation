# Dry run of the `returns` repair (2026-11-24, after the scores were seen)

`dryrun.py` recomputes the one statistic `returns` for every scored simulator and every real-against-real day pair
through LOB-Bench's own `scoring.run_benchmark`, with the statistic marked `"discrete": True`. It was run from a
scratch directory with the LOB-Bench interpreter (`~/venvs/lobbench`); it reads `results/` and the exported books and changes nothing there.
`returns_discrete.json` is what it wrote (the script writes next to itself).

Measured:

- 52 score sets (42 simulators, 10 day pairs), 1,188 s in all, 22 to 24 s each.
- The L1 it gives equals the exact distance of `rulers/analyze.py` (`rulers/runs/returns_exact.json`) to the last digit in all 52.
- L1 changes in 16 of the 52: the 7 simulators and the 9 day pairs whose stored score had collapsed to one bin. In the
  other 36 it is unchanged to the last digit.
- The Wasserstein distance is unchanged in all 52.
- Real against real, median L1 of `returns`: 0.00005 as stored, 0.1381 repaired.

This was the evidence for the repair decision of 2026-12-01 (`rulers/returns_fix/`). No score file was
changed by it.
