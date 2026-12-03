"""lobzip.scale: universality and scaling (experiment 06_universality_scaling).

    pool.py      PoolData: many tokenized symbol-days as three memory-mapped arrays, so that a
                 training job on the pooled panel starts in a second instead of copying 12 GB
    trainer.py   train_resumable: the training recipe of lobzip.nn.train.train, cut into short
                 jobs that save their full state and continue from it
    merged.py    the counting ladder (lobzip.budget) run over the MERGED stream of a whole
                 panel-day: global time gap, which symbol, then the message; all compiled code
                 of this subpackage lives in that one file
    cross.py     (nearly) frozen cross-codelengths with the counting ladder's cells
    law.py       the scaling-law fit and its uncertainty

See experiments/06_universality_scaling/README.md for what was measured with it.
"""
