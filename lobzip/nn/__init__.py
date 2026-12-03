"""lobzip.nn: a neural sequence model of the order-flow language, used as a compressor.

    from lobzip.nn import load_model, codelengths, generate

See experiments/03_neural/README.md for what was measured with it.
"""


def load_model(path, device=None):
    from .api import load_model as f
    return f(path, device)


def codelengths(model, stream, **kw):
    from .api import codelengths as f
    return f(model, stream, **kw)


def generate(model, prime_stream, n_messages, n_parallel=1, seed=0, **kw):
    from .api import generate as f
    return f(model, prime_stream, n_messages, n_parallel, seed, **kw)
