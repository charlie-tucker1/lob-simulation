# 16 demo: a real order book and a simulated one, from the same starting moment

## Question

What does one scored rollout look like next to what really happened?

## What was done

`make_demo.py` draws two order books side by side for Intel (INTC) on the validation day 2019-12-30. Both
start from the same real book at 10:52:26.199. The left panel applies the next 400 real messages. The
right panel applies the 400 messages a model generated from that moment, through the matching engine. One
frame is one message on each side. Each panel shows the resting sell orders (orange) and buy orders (blue)
at the best prices, the mid-price path, the clock time, the seconds since the start and the message count.

Nothing is sampled for the animation. It replays one rollout that the scorecard of experiment 12 scored:
label `ctx2048_L_5d_2p_seed0`, the 31.2 million parameter model with the window of 2,048 messages, as
trained (no clock repair).

The window was chosen by a rule fixed beforehand, not by eye. For each of the 200 scored INTC windows the
clock ratio is the simulated time of the 400 messages over the real time. The window shown is the one whose
ratio is closest to the median of the 200 (`demo.json`, `selection`).

## Results

All from `demo.json`.

- After 400 messages the real market has taken 6.07 seconds and the simulation 3.41 seconds: 0.56 of the
  real time (`window.real_elapsed_s`, `window.sim_elapsed_s`, `window.sim_over_real`).
- Over the 200 windows the median clock ratio is 0.56. A quarter of the windows are below 0.29 and a
  quarter above 1.03 (`ratio_over_the_200_windows`: `median`, `q1`, `q3`).
- The simulated book stays a valid book in every frame: no crossed, locked or one-sided book and no clock
  step backwards in 401 frames per panel (`checks.4_no_crossed_book`).
- The drawing was checked against the scored files: the start book equals the real book, the real panel's
  rows equal the first version's segment files, the simulated panel's rows equal the files the scorecard
  scored, and every drawn frame was read back and compared (`checks`).

One window is an illustration. The results are the folders that score thousands of windows (experiments
12 and 14). The two panels are not meant to match message for message: the right side is one possible
continuation.

![last frame](demo_last_frame.png)

`demo.json` also records the same window sampled with the clock repair (key `repaired`: 26.47 simulated
seconds, 4.36 of the real time). That animation is not stored here.

## Files

| file | what it is |
|---|---|
| `demo.gif` | the animation: 467 frames at 15 per second, 31 seconds, loops (1.9 MB) |
| `demo_first_frame.png`, `demo_last_frame.png` | the first and the last frame |
| `demo.json` | the window, the selection rule, the clock ratios of the 200 windows, the checks, what each frame shows |
| `make_demo.py` | selects the window, runs the checks, draws the frames, encodes the animation |

## Run

Nothing here runs from the stored files alone: the animation is the stored result. Rebuilding it needs

- the rollouts of the label: `rollouts.npz` and `sample.json` as `cloud_sample.py` of experiment 12 wrote
  them, copied to `experiments/16_demo/scratch/rollouts/ctx2048_L_5d_2p_seed0/`;
- the real stream of INTC on 2019-12-30 (the raw Nasdaq file parsed by `lobzip`) and INTC's segment files
  of the first version (`first_version/data/segments/2019-12-30/`), as experiment 12 needs them;
- `experiments/12_sim_scorecard/` (`common.py`, `convert.py`, `lobster.py`) and `lobzip/`;
- matplotlib, Pillow and `ffmpeg`.

```
python experiments/16_demo/make_demo.py               # demo.gif, demo.mp4, the two stills, demo.json
python experiments/16_demo/make_demo.py --repaired    # also the same window with the clock repair
```
