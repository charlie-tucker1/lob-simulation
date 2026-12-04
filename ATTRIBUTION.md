# ATTRIBUTION

## External components

Nothing external is copied into this repository.

| Component | Source | Role |
|---|---|---|
| Nasdaq TotalView-ITCH 5.0 sample days | `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/` | The real data. Not redistributed. File names and sizes: `first_version/ATTRIBUTION.md` |
| December 2019 days | Databento (market-data vendor) | Eight more days in the same feed, converted by `experiments/13_dbn_days/`. Not redistributed |
| LOB-Bench | `https://github.com/peernagy/lob_bench` (Nagy et al., ICML 2025, arXiv 2502.09172), commit `276baf3039bf7630b555891b9d04ad49a92b3356` | The distributional scores of every scorecard. Cloned by the reader; called through `first_version/lobbench_runner/` |
| itch-book 0.2.1 | PyPI `itch-book` | The ITCH parser |
| PyTorch, NumPy, Numba and the other packages | pinned in `requirements.txt` and `first_version/env/` | Libraries |
| gzip, bzip2, xz, zstd, 7z | system tools | The standard compressors of `experiments/01_where_the_bits_go/`, named with their settings in its tables |

## Ideas taken from the literature

| Idea | Source | Where it is used |
|---|---|---|
| Tokenizing order-book messages for an autoregressive model | Nagy et al., ICAIF 2023 (arXiv 2309.00638) | The first version's five tokens are a simplification of it. The second version's 23-slot scheme is this project's own (`experiments/09_tokenization/`) |
| Context mixing | The PAQ and lpaq family of compressors | The codec `lobzip/cm/` follows that design; its counting models use the Krichevsky-Trofimov estimator |
| Zero-intelligence order flow | Smith, Farmer, Gillemot and Krishnamurthy 2003; Daniels et al.; Cont, Stoikov and Talreja 2010 (not re-verified) | The first version's baseline |
| Finite scalar quantization | arXiv 2309.15505 | `experiments/11_fsq_tokenizer/`; `lobzip/nn/fsq.py` describes the method from memory |
| A flow-matching head on a causal transformer for market data | Jane Street blog, "Can you use autoregressive diffusion to generate market data?" | The flow-matching test in `first_version/`. The post was read once; no code or number was taken from it |
