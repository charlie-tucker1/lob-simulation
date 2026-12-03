# 09_tokenization: settling the token schema before the large run

Written 2026-11-19. This file was started BEFORE the first GPU run of the experiment
(17:50 local time): the section "Decision rules, fixed in advance" below was written then and has not
been edited since. Everything after it was added as results came in.

## Decision rules, fixed in advance (written 2026-11-19 17:50, before any GPU run)

The question: `research/06-tokenization-schemes.md` proposes three lossless changes to the token
alphabet (tests 1 to 3), one change of inputs (test 4) and clock inputs (test 5). The tokenizer is frozen
into the large run, so each change gets a rule now and is judged by it whatever comes out.

**Recipe, the same for every arm.** The S model of experiment 03 (128 wide, 4 layers, window 128,
inputs (c)); 1,988 steps of 32 windows x 128 messages from the three train days of all 24 symbols;
AdamW, peak learning rate 1e-3, 100 warm-up steps, cosine decay to a tenth; the weights after the last
step are kept (no validation check during training). A seed sets the initial weights and the window
sampler, so arms with the same seed train on the same windows. The test day is never read.

**Arms.** V0 = the v1 tokens. V1 = V0 + `pmove`. V2 = V1 + `pcache` + `lcache`. V3 = V2 + exact facts
of the referenced order as inputs. V4 = V3 + clock features. V5t / V5v = V4 with positions by time /
by traded volume instead of the learned message index.

**Measurement.** Frozen weights, ideal codelength, validation day 2019-12-30. The panel sample is the
4,787,911 messages that `experiments/06_universality_scaling/gpu_score.py` scores with EVERY = 4 (blocks
0, 4, 8, ... of 16,384 messages of each of the 24 symbols). All figures in the rules are bits per message
of that panel sample; a class figure is the bits of one field on the messages of the class, divided by
ALL messages of the sample. The classes are defined from the v1 tokens, the same for every arm:
replaces (type U); far adds (an add whose v1 `poff` is 253 or 254); deep references (v1 `lesc` active).
An effect is the mean over seeds of the seed-paired difference between two arms.

| Test | Arms compared | NEGATIVE if |
|---|---|---|
| 1, `pmove` | V1 against V0 | price bits on replaces fall by less than 0.10 bpm, OR the total moves by less than 0.03 bpm |
| 2, `pcache` | V2 against V1 | price bits on far adds fall by less than 0.05 bpm |
| 3, `lcache` | V2 against V1 | ref bits on deep references fall by less than 0.04 bpm |
| 4, exact reference inputs | V3 against V2 | size bits move by less than 0.03 bpm |
| 5a, clock features | V4 against V3 | the total moves by less than 0.03 bpm |
| 5b, clock positions | V5t, V5v against V4 | the total moves by less than 0.03 bpm |

The survey's note adds for test 2 "or AMZN's price bits on far adds stay above 1.8 bits per AMZN
message (now 2.21)"; that figure is reported next to the rule but the rule is the row above.

**What counts as real.** Three seeds for V0 and for the best arm, at least two wherever a difference is
called real. A difference between two arms is called real only if every seed-paired difference has the
same sign AND the mean difference is larger than the seed spread (largest minus smallest value over
seeds) of the same quantity in either arm. Anything else is reported as "not distinguishable from seed
noise", with the numbers. One run against one run is said to be so.

**Also reported whatever the outcome:** every field of every arm, so that a gain in one field paid for
by a loss in another is visible; the four whole-day symbols (AAPL, AMZN, QQQ, INTC).

(End of the part written in advance.)
