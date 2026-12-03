# Engine replay over the whole day 2020-01-30 (reporting gate, directive §15.2)

K = 15. Seeded from the first trimmed book row; re-seeded from the real row after each mismatch.

## Real deletes mapped to level reductions (`lobfid.simulate.engine_message`)

- messages replayed: 1517199
- replace pairs (delete + add at one timestamp sharing one book row; compared after the add only): 84297
- rows compared: 1432902
- rows whose 40 ints equal the itch-book row: 1428546 (99.6960%)
- rows with a top-10 mismatch: 4356
- engine speed, measured, one book, CPython: 57382.7 messages/s over 26.44 s

Mismatch classes (each is defined in SPEC S-11):

- deepest_visible_level_only: 4356
- depth_beyond_the_seed_snapshot: 0
- execution_not_at_engine_touch: 0
- level_unknown_to_engine: 0
- beyond_K_message: 0
- off_grid_price: 0
- other: 0

First level (0 = touch) at which the two rows differ:

- level 9: 4356

Mismatch rows by the message's event type:

- type 1: 6
- type 2: 0
- type 3: 1410
- type 4: 2940

Engine counters over the day:

- cancel_at_empty: 4700
- cancel_clipped: 51
- offset_beyond_k: 66732

## Real type-3 rows fed to the engine unchanged, first 10,000 messages (the reading in `tests/test_book.py`)

- rows with a top-10 mismatch: 4721 of 10000

