"""numba decorators for lobzip.cm, with a cache guard that also covers this subpackage.

lobzip._jit stamps every cached function with a hash of lobzip/*.py, so an edit to the
foundation recompiles everything. That hash does not include lobzip/cm/*.py, and numba itself
only looks at the one file a function is defined in. A kernel in cm/model.py has cm/mix.py's
machine code compiled into it, so without this guard an edit to mix.py would leave a stale
model.py kernel in the cache (see lobzip/README.md, "the hot decorator").

The locator below claims only the files of this codec (lobzip/cm, its experiment folder, its
tests) and stamps them with (own file, lobzip hash, hash of lobzip/cm/*.py). Files of other
experiments are left to lobzip._jit's locator, so nothing they have cached is invalidated.
"""
import hashlib
from pathlib import Path

from numba import njit
from numba.core import caching

from lobzip import _jit as _base

_PKG = Path(__file__).resolve().parent
_ROOT = _PKG.parent.parent
_OURS = (_PKG, _ROOT / "experiments" / "02_lobzip_cm")


def _source_hash() -> str:
    h = hashlib.sha256()
    for path in sorted(_PKG.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


CM_HASH = _source_hash()


class CmCacheLocator(caching.InTreeCacheLocator):
    """numba's in-tree locator with the lobzip and lobzip.cm source hashes in the stamp."""

    def get_source_stamp(self):
        return (super().get_source_stamp(), _base.SOURCE_HASH, CM_HASH)

    @classmethod
    def from_function(cls, py_func, py_file):
        try:
            path = Path(py_file).resolve()
            ours = any(path.is_relative_to(d) for d in _OURS) or (
                path.parent == _ROOT / "tests" and path.name.startswith("test_cm"))
        except (OSError, ValueError):
            ours = False
        if not ours:
            return None
        return super().from_function(py_func, py_file)


_classes = caching.CacheImpl._locator_classes
if not any(c.__name__ == "CmCacheLocator" for c in _classes):
    _classes.insert(0, CmCacheLocator)

hot = njit(cache=True, _nrt=False)      # no reference counting: may not create or return arrays
alloc = njit(cache=True, _nrt=True)     # ordinary numba: for the kernels that own arrays
