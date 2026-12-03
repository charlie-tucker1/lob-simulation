# env/: the two Python environments of the first version

| Environment | Python | Holds | Files |
|---|---|---|---|
| `lobfid` | 3.12 | PyTorch, numpy, pandas, pyarrow, scipy, matplotlib, pillow, itch-book 0.2.1, pytest, hypothesis | `requirements-lobfid.txt`, `lock-lobfid.txt` |
| `lobbench` | 3.11 | the requirements of LOB-Bench without its three JAX lines | `requirements-lobbench.txt`, `lock-lobbench.txt` |

Everything runs in `lobfid` except LOB-Bench, which runs in `lobbench` against a clone under `external/`. The code looks
for the interpreters at `~/venvs/lobfid/bin/python` and `~/venvs/lobbench/bin/python` (`lobfid/bench.py` also accepts
`.venv-lobbench/` in this folder; `reproduce.sh` reads `LOBFID_PYTHON`).

```
python3.12 -m venv ~/venvs/lobfid
~/venvs/lobfid/bin/pip install torch            # the build for the machine's CUDA version; the lock file has torch 2.14.1+cu130
~/venvs/lobfid/bin/pip install -r env/requirements-lobfid.txt

python3.11 -m venv ~/venvs/lobbench
~/venvs/lobbench/bin/pip install -r env/requirements-lobbench.txt

git clone https://github.com/peernagy/lob_bench external/lob_bench
git -C external/lob_bench checkout 276baf3039bf7630b555891b9d04ad49a92b3356
```

The lock files are frozen from the two environments as they were used. `smoke_gpu.py` prints the device, the
time of a matrix product and the peak memory of one forward and backward pass of a toy transformer. Only PyTorch's
own attention (`scaled_dot_product_attention`) is used; no extra attention or quantization package is needed.

## Deviations from the pins of LOB-Bench (recorded 2026-10-27)

The clone's `requirements.txt` cannot be installed as pinned on Python 3.11 with numpy 2.2.4: `matplotlib==3.8.0`
declares `numpy<2`, and `statsmodels==0.14.0` and `scikit_learn==1.3.0` install but fail at import (wheels built
against numpy 1.x). They were loosened one at a time: `matplotlib>=3.9,<4`, `statsmodels>=0.14.2,<0.15`,
`scikit-learn>=1.5,<2`. After that `import scoring, metrics, data_loading, partitioning, eval` succeeds. The exact
versions are in `lock-lobbench.txt`.

`scipy`, `matplotlib` and `pillow` are in `requirements-lobfid.txt` because `lobfid/analysis.py` (Spearman, the figure)
and `lobfid/demo.py` (frames) import them.
