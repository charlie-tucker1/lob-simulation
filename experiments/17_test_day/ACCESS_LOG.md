# Experiment 17: every command that reads test-day data (2020-01-30)

Appended by `t17_run.sh` (function `access`) at the moment a command is started, and by hand for any command run
outside the driver. Times are EST from the laptop's clock. A cloud job reads the data on a rented machine, with the
bucket folder `test17/` as its only place for test-day files; a laptop command copies score files and facts of the
day (no market data, no rollouts) into `data/test17/test/`. Before the first line below, nothing of this experiment
had read the day.

| time | command |
|---|---|
| 2026-12-01 21:17:00 | cloud job 6b0f7f9b54072e8b71765212 (cpu-xl): t17_prep.sh DATE=2020-01-30 DAYDIR=test |
| 2026-12-01 21:18:04 | laptop, by hand: `hf jobs logs 6b0f7f9b54072e8b71765212` (progress lines of the prep job: download, pack, per-stock facts; no scores). From here on the driver also saves the log of every finished test-day job to data/test17/logs/job_<id>.log; the logs of scoring jobs hold one mean-L1 line per stock, and they are not opened before every label of the main list has been started (rule 1 of the preregistration) |
| 2026-12-01 21:24:57 | laptop, by hand: `hf buckets cp test17/test/prep.json` -> data/test17/test/prep.json (facts of the day per stock: messages, rows, starts, spreads; no scores) |
| 2026-12-01 21:25:06 | cloud job 6b0f81826c5d61fff194c6a2 (cpu-xl): t17_score.sh DAYDIR=test LABELS=real_next400 WORKERS=17 IN=real |
| 2026-12-01 21:25:07 | cloud job 6b0f818354072e8b717656e3 (cpu-xl): t17_score.sh DAYDIR=test LABELS=real_as_generated WORKERS=17 IN=real |
| 2026-12-01 21:25:08 | cloud job 6b0f81846c5d61fff194c6a4 (h200): t17_gpu.sh RUN=ladder_XL_5d_2p DATE=2020-01-30 DAYDIR=test CKPT=runs/ladder_XL_5d_2p/ladder_XL_5d_2p.pt BUNDLE=bundle TILT=0.069 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:08 | cloud job 6b0f818454072e8b717656e5 (h200): t17_gpu.sh RUN=ladder_XXL_5d_2p DATE=2020-01-30 DAYDIR=test CKPT=runs/ladder_XXL_5d_2p/ladder_XXL_5d_2p.pt BUNDLE=bundle TILT=0.056 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:08 | cloud job 6b0f81846c5d61fff194c6a6 (h200): t17_gpu.sh RUN=ctx2048_L_5d_2p DATE=2020-01-30 DAYDIR=test CKPT=runs/ctx2048_L_5d_2p/ctx2048_L_5d_2p.pt BUNDLE=bundle TILT=0.074 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:08 | cloud job 6b0f818454072e8b717656e7 (h200): t17_gpu.sh RUN=ladder_M_5d_2p DATE=2020-01-30 DAYDIR=test CKPT=runs/ladder_M_5d_2p/ladder_M_5d_2p.pt BUNDLE=bundle TILT=0.056 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:08 | cloud job 6b0f81846c5d61fff194c6ac (h200): t17_gpu.sh RUN=data_L_panel_eqsteps DATE=2020-01-30 DAYDIR=test CKPT=runs/data_L_panel_eqsteps/data_L_panel_eqsteps.pt BUNDLE=bundle TILT=0.046 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:08 | cloud job 6b0f81846c5d61fff194c6ae (h200): t17_gpu.sh RUN=dbn_L_old3d DATE=2020-01-30 DAYDIR=test CKPT=dbn/runs/dbn_L_old3d/dbn_L_old3d.pt BUNDLE=bundle_dbn TILT=0.049 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:08 | cloud job 6b0f818454072e8b717656e9 (h200): t17_gpu.sh RUN=ladder_L_5d_2p DATE=2020-01-30 DAYDIR=test CKPT=runs/ladder_L_5d_2p/ladder_L_5d_2p.pt BUNDLE=bundle TILT=0.044 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:09 | cloud job 6b0f81846c5d61fff194c6b0 (h200): t17_gpu.sh RUN=ctx2048_M_5d_2p DATE=2020-01-30 DAYDIR=test CKPT=runs/ctx2048_M_5d_2p/ctx2048_M_5d_2p.pt BUNDLE=bundle TILT=0.05 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:09 | cloud job 6b0f818454072e8b717656ed (h200): t17_gpu.sh RUN=ladder_H_5d_2p DATE=2020-01-30 DAYDIR=test CKPT=runs/ladder_H_5d_2p/ladder_H_5d_2p.pt BUNDLE=bundle TILT=0.061 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:25:09 | cloud job 6b0f818454072e8b717656eb (h200): t17_gpu.sh RUN=dbn_L_dec3d DATE=2020-01-30 DAYDIR=test CKPT=dbn/runs/dbn_L_dec3d/dbn_L_dec3d.pt BUNDLE=bundle_dbn TILT=0.045 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:28:35 | laptop, by hand: `hf jobs logs` of the ten sampling jobs, progress lines only (sampling speed, rejected draws; no scores) |
| 2026-12-01 21:38:57 | cloud job 6b0f84c06c5d61fff194cc5a (cpu-xl): t17_score.sh DAYDIR=test LABELS=data_L_panel_eqsteps_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:38:57 | cloud job 6b0f84c16c5d61fff194cc60 (cpu-xl): t17_score.sh DAYDIR=test LABELS=data_L_panel_eqsteps_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:38:57 | cloud job 6b0f84c16c5d61fff194cc64 (cpu-xl): t17_score.sh DAYDIR=test LABELS=data_L_panel_eqsteps_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:40:28 | cloud job 6b0f851c6c5d61fff194cd49 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_M_5d_2p_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:40:29 | cloud job 6b0f851d6c5d61fff194cd4b (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_M_5d_2p_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:40:29 | cloud job 6b0f851d54072e8b71765d86 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_M_5d_2p_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:40:30 | cloud job 6b0f851d54072e8b71765d88 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_M_5d_2p_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:40:59 | cloud job 6b0f853b6c5d61fff194cdce (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_old3d_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:40:59 | cloud job 6b0f853b54072e8b71765e1e (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_old3d_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:41:00 | cloud job 6b0f853c54072e8b71765e20 (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_old3d_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:41:00 | cloud job 6b0f853c54072e8b71765e2c (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_old3d_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:41:29 | cloud job 6b0f855954072e8b71765e70 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_L_5d_2p_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:41:29 | cloud job 6b0f85596c5d61fff194ce1c (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_L_5d_2p_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:41:30 | cloud job 6b0f855a54072e8b71765e74 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_L_5d_2p_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:41:30 | cloud job 6b0f855a6c5d61fff194ce20 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_L_5d_2p_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:42:00 | cloud job 6b0f857854072e8b71765eb0 (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_dec3d_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:42:01 | cloud job 6b0f85786c5d61fff194ce51 (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_dec3d_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:42:01 | cloud job 6b0f857954072e8b71765eb2 (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_dec3d_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:42:02 | cloud job 6b0f85796c5d61fff194ce53 (cpu-xl): t17_score.sh DAYDIR=test LABELS=dbn_L_dec3d_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:42:29 | cloud job 6b0f859554072e8b71765ed5 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XL_5d_2p_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:42:30 | cloud job 6b0f85956c5d61fff194ce7f (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XL_5d_2p_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:42:30 | cloud job 6b0f859654072e8b71765ed9 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XL_5d_2p_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:42:31 | cloud job 6b0f85966c5d61fff194ce81 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XL_5d_2p_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:42:31 | cloud job 6b0f85976c5d61fff194ce83 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ctx2048_M_5d_2p_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:42:31 | cloud job 6b0f859754072e8b71765edc (cpu-xl): t17_score.sh DAYDIR=test LABELS=ctx2048_M_5d_2p_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:42:32 | cloud job 6b0f85986c5d61fff194ce87 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ctx2048_M_5d_2p_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:42:33 | cloud job 6b0f859854072e8b71765ede (cpu-xl): t17_score.sh DAYDIR=test LABELS=ctx2048_M_5d_2p_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:43:09 | laptop, by hand: the saved log of the failed sampling job 6b0f81846c5d61fff194c6ac and `hf jobs logs` of three running sampling jobs (stage lines and errors). Seen in them, at 21:41: two of the secondary numbers (INTC bits per message of ladder_M_5d_2p and data_L_panel_eqsteps on the test day). No scorecard score of any label had been read |
| 2026-12-01 21:45:02 | cloud job 6b0f862e54072e8b7176602e (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XXL_5d_2p_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:45:02 | cloud job 6b0f862e54072e8b71766030 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XXL_5d_2p_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:45:03 | cloud job 6b0f862f6c5d61fff194cfce (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XXL_5d_2p_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:45:03 | cloud job 6b0f862f54072e8b71766032 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_XXL_5d_2p_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:49:37 | cloud job 6b0f87416c5d61fff194d1b2 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_H_5d_2p_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:49:38 | cloud job 6b0f874154072e8b7176626f (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_H_5d_2p_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:49:38 | cloud job 6b0f874254072e8b71766271 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_H_5d_2p_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 21:49:39 | cloud job 6b0f87426c5d61fff194d1b4 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ladder_H_5d_2p_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 21:50:54 | cloud job 6b0f878e54072e8b717662f2 (h200): t17_gpu.sh RUN=data_L_panel_eqsteps DATE=2020-01-30 DAYDIR=test CKPT=runs/data_L_panel_eqsteps/data_L_panel_eqsteps.pt BUNDLE=bundle TILT=0.046 CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 21:54:29 | cloud job 6b0f88656c5d61fff194d3fa (h200), started by hand (deviation D1): t17_gpu.sh RUN=data_L_panel_eqsteps DATE=2020-01-30 DAYDIR=test CKPT=runs/data_L_panel_eqsteps/data_L_panel_eqsteps.pt BUNDLE=bundle TILT=0.046 CACHE_GB=16 VARIANTS=tiltfit_seed1 BITS=1 SYMBOLS=INTC MSFT AAPL AMZN BKNG SPY QQQ SIRI NIO TLT C ROKU ADBE COG PTON VIAC |
| 2026-12-01 22:01:06 | cloud job 6b0f89f254072e8b71766908 (cpu-xl): t17_score.sh DAYDIR=test LABELS=data_L_panel_eqsteps_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 22:10:26 | cloud job 6b0f8c226c5d61fff194dcb1 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ctx2048_L_5d_2p_seed1 WORKERS=17 IN=out |
| 2026-12-01 22:10:27 | cloud job 6b0f8c2354072e8b71766e19 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ctx2048_L_5d_2p_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 22:10:27 | cloud job 6b0f8c236c5d61fff194dcb4 (cpu-xl): t17_score.sh DAYDIR=test LABELS=ctx2048_L_5d_2p_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 22:10:57 | cloud job 6b0f8c416c5d61fff194dd07 (cpu-xl), started by hand with the driver's arguments (the driver's bucket listing for this label hung for 11 minutes and was killed by pid): t17_score.sh DAYDIR=test LABELS=ctx2048_L_5d_2p_seed0 WORKERS=17 IN=out |
| 2026-12-01 22:24:07 | from here on the test-day scores are read: `t17_run.sh pull test` and `t17_table.py` (all 42 labels are scored and in the bucket) |
| 2026-12-01 22:24:07 | laptop: hf buckets sync test17/test/{scores,bits} and cp prep.json -> data/test17/test/ (score files, facts of the day; no rollouts, no market data) |
| 2026-12-01 22:25:23 | laptop: hf buckets sync test17/test/{scores,bits} and cp prep.json -> data/test17/test/ (score files, facts of the day; no rollouts, no market data) |
| 2026-12-01 22:44:06 | cloud job 6b0f940654072e8b71768424 (h200): t17_gpu.sh RUN=std_L_c2048_dec8 DATE=2020-01-30 DAYDIR=test CKPT=runs/std_L_c2048_dec8/std_L_c2048_dec8.pt BUNDLE=bundle TILT=bucket CACHE_GB=16 VARIANTS=seed0 seed1 tiltfit_seed0 tiltfit_seed1 BITS=1 |
| 2026-12-01 23:03:59 | cloud job 6b0f98af54072e8b71768fc3 (cpu-xl): t17_score.sh DAYDIR=test LABELS=std_L_c2048_dec8_seed0 WORKERS=17 IN=out |
| 2026-12-01 23:04:00 | cloud job 6b0f98b054072e8b71768fc5 (cpu-xl): t17_score.sh DAYDIR=test LABELS=std_L_c2048_dec8_seed1 WORKERS=17 IN=out |
| 2026-12-01 23:04:00 | cloud job 6b0f98b06c5d61fff194fd33 (cpu-xl): t17_score.sh DAYDIR=test LABELS=std_L_c2048_dec8_tiltfit_seed0 WORKERS=17 IN=out |
| 2026-12-01 23:04:01 | cloud job 6b0f98b06c5d61fff194fd35 (cpu-xl): t17_score.sh DAYDIR=test LABELS=std_L_c2048_dec8_tiltfit_seed1 WORKERS=17 IN=out |
| 2026-12-01 23:15:49 | laptop: hf buckets sync test17/test/{scores,bits} and cp prep.json -> data/test17/test/ (score files, facts of the day; no rollouts, no market data) |
