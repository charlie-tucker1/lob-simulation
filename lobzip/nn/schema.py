"""Token schemas: which slots a model predicts, in decoding order.

    "v1"   lobzip.nn.tokens    19 slots. Frozen: the caches under data/nn_tokens, the checkpoints of
                               experiments 03 and 06 and the stored codelength arrays are v1.
    "v2"   lobzip.nn.tokens2   23 slots: v1 plus lcache, pmove, pcache, pcents (experiment 09).

A model names its schema in `Config.schema` (default "v1"). Nothing here is compiled.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import tokens as T


@dataclass(frozen=True)
class Schema:
    name: str
    slot_names: tuple
    vocab: tuple            # classes per slot
    slot_group: tuple       # reporting group of each slot (index into tokens.GROUPS)

    @property
    def n_slots(self):
        return len(self.vocab)

    def slot(self, name):
        """Column of the slot called `name`."""
        return self.slot_names.index(name)


V1 = Schema("v1", tuple(T.SLOT_NAMES), tuple(T.VOCAB), tuple(T.SLOT_GROUP))
_BY_NAME = {"v1": V1}


def get(name):
    if name not in _BY_NAME:
        if name != "v2":
            raise ValueError(f"unknown token schema {name!r} (known: v1, v2)")
        from . import tokens2 as T2
        _BY_NAME["v2"] = Schema("v2", tuple(T2.SLOT_NAMES), tuple(T2.VOCAB), tuple(T2.SLOT_GROUP))
    return _BY_NAME[name]


def of_width(n_slots):
    """The schema whose token rows have `n_slots` columns."""
    for name in ("v1", "v2"):
        if get(name).n_slots == n_slots:
            return get(name)
    raise ValueError(f"no token schema has {n_slots} slots")
