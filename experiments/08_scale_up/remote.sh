#!/bin/bash
# What a Hugging Face Job runs: bring the code from the mounted bucket to local disk, install
# the pinned packages, then hand over to job.py.
#
#   bash /mnt/b/code/experiments/08_scale_up/remote.sh SUBCOMMAND [job.py arguments ...]
#
# The bucket is expected at /mnt/b (BUCKET_DIR) and the fast local disk at /work (WORK_DIR);
# both can be changed with -e on the `hf jobs run` line. Code runs from local disk because
# Python and numba write their caches next to the source files.
set -euo pipefail
B="${BUCKET_DIR:-/mnt/b}"
W="${WORK_DIR:-/work}"
echo "=== machine"; nproc; free -g | head -2; df -h "$B" / /tmp 2>/dev/null || true
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "no nvidia-smi (CPU machine)"
command -v gcc >/dev/null && gcc --version | head -1 || echo "no gcc: torch.compile will not work in this image"

mkdir -p "$W"
rm -rf "$W/code"
cp -r "$B/code" "$W/code"
echo "=== packages"
python -m pip install --quiet --disable-pip-version-check uv==0.11.14
uv pip install --system --quiet --index-strategy unsafe-best-match -r "$W/code/experiments/08_scale_up/${REQUIREMENTS:-requirements.txt}"
python -c "import torch, numpy, numba, itch_book; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'numba', numba.__version__, 'itch-book', itch_book.__version__)"

cmd="$1"; shift
echo "=== job.py $cmd $*"
exec python "$W/code/experiments/08_scale_up/job.py" "$cmd" --bucket "$B" --work "$W" "$@"
