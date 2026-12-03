"""lobzip: shared foundation for the LOB-as-compression project.

    lobzip.data      the symbol panel, ITCH conversion, per symbol-day message streams
    lobzip.book      an order-by-order (L3) book engine in numba, canonical events, book features
    lobzip.ac        a binary arithmetic coder in numba with adaptive building blocks
    lobzip.validate  the comparison of the book with the INTC LOBSTER files
    lobzip.toycodec  a complete minimal codec built from the three modules above (a template)
    lobzip._jit      the numba decorators `hot` and `alloc`

See lobzip/README.md for the API and BENCHMARK.md for the benchmark definition.
"""
