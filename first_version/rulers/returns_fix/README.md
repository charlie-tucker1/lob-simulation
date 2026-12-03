# The `returns` repair (2026-12-01)

Charlie's decision of 2026-12-01, made after the scores were seen. The defect had been found on 2026-11-24
(`rulers/PREREG.md`, addendum).

- The fix is one line in `lobbench_runner/custom_scores.py`: `returns` is scored as a discrete statistic. Before, 46 % of
  test-day values were exactly 0, the pooled interquartile range was 0, and LOB-Bench's Freedman-Diaconis rule fell back to
  one bin, which gave a distance of about 0.00005 whatever the samples.
- `rescore.py` (LOB-Bench interpreter) recomputes that one statistic for the 42 scored simulators and the 10 real-day pairs
  through LOB-Bench's own `run_benchmark` and writes `returns_rescored.json`. It is the dry run of 2026-11-24
  (`rulers/returns_dryrun/`) run again with the repaired config.
- `apply.py` checks the new numbers equal the dry run's, writes the files whose `returns` L1 changed (each original is kept
  byte for byte as `scores.before-returns-fix.json`), rebuilds the between-day floor
  (`results/floor/between-day.before-returns-fix.json` keeps the original) and recomputes every simulator's floor-unit fields.
- Every other statistic is as scored. The analysis made before the repair is kept in `rulers/runs/before-returns-fix/`; the
  registered result is quoted from there.
