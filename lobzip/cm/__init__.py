"""lobzip.cm: a context-mixing (PAQ / lpaq style) lossless codec for order-book message streams.

    mix.py     the machinery: hashed context cells, gated logistic mixers, SSE, binarisations
    model.py   the message model: decisions per message and their contexts; the one kernel
               that encodes, decodes, counts bits and generates
    codec.py   compress / decompress / codelengths / prime, the State object and file format
    gen.py     generation: decode random bytes from any state; continuations of a real stream

See experiments/02_lobzip_cm/README.md for what was measured with it.
"""
from .codec import (DEFAULTS, HEADER, State, codelengths, compress, decompress, field_bits, load_state,
                    new_state, prime, reset_day, save_state, solo_bits, stream_crc)
from .model import FIELD_NAMES, GROUPS
from . import gen, mix, model
