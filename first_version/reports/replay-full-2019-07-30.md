# Engine replay over the whole day 2019-07-30 (reporting gate, directive §15.2)

K = 15. Seeded from the first trimmed book row; re-seeded from the real row after each mismatch.

## Real deletes mapped to level reductions (`lobfid.simulate.engine_message`)

- messages replayed: 691653
- replace pairs (delete + add at one timestamp sharing one book row; compared after the add only): 28993
- rows compared: 662660
- rows whose 40 ints equal the itch-book row: 661640 (99.8461%)
- rows with a top-10 mismatch: 1020
- engine speed, measured, one book, CPython: 57541.8 messages/s over 12.02 s

Mismatch classes (each is defined in SPEC S-11):

- deepest_visible_level_only: 1020
- depth_beyond_the_seed_snapshot: 0
- execution_not_at_engine_touch: 0
- level_unknown_to_engine: 0
- beyond_K_message: 0
- off_grid_price: 0
- other: 0

First level (0 = touch) at which the two rows differ:

- level 9: 1020

Mismatch rows by the message's event type:

- type 1: 2
- type 2: 0
- type 3: 152
- type 4: 866

Engine counters over the day:

- cancel_at_empty: 2613
- cancel_clipped: 38
- offset_beyond_k: 24889

## Real type-3 rows fed to the engine unchanged, first 10,000 messages (the reading in `tests/test_book.py`)

- rows with a top-10 mismatch: 4377 of 10000

