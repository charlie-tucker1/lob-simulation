"""The two numba decorators used across lobzip, and the guard that keeps numba's cache honest.

numba reference-counts array arguments: a function that receives arrays does an atomic
increment and decrement per array per call unless the optimiser can prove them redundant, and
with loops or early returns it usually cannot. For a helper called once per bit or per message
that costs more than the helper's real work (measured: 17 ns per coded bit versus 1 to 4 ns).

`hot` turns the reference counting off for a function. Such a function may read and write the
arrays it is given but may not create or return arrays. `alloc` is the ordinary setting, for
functions that allocate (new_book, grow_book, the kernels that own a book).

If you write your own per-message helper that takes arrays, decorate it the same way:

    from lobzip._jit import hot

    @hot
    def my_context(b, i): ...

`_nrt` is a private numba option (present in numba 0.68). If a future numba drops it, replace
`hot` by plain njit(cache=True): everything still works, only slower.

The cache guard
---------------
`cache=True` stores compiled machine code on disk, and numba decides whether a stored function
is still valid by looking at the ONE source file the function is defined in. It does not look
at the files of the functions it calls. A kernel in experiments/x/run.py that calls
lobzip.book.book_add has book_add's machine code compiled into it, so after an edit to book.py
the stored kernel would keep running the OLD book_add, silently (measured on 2026-11-17 with a
two-file example: the caller kept returning the old result until its cache files were deleted).

To close that hole this module registers a cache locator with numba for every Python file
under the project root. Its freshness stamp is (hash of the function's own file, hash of all
of lobzip/*.py), so any change anywhere in lobzip invalidates every stored function in the
project and it is recompiled on next use. Limits: it covers only files under the project root
(not .venv), only functions decorated after lobzip._jit was imported (import lobzip first, as
every script here does), and it relies on numba.core.caching.CacheImpl._locator_classes; if
that hook is missing a warning is printed and you must delete the __pycache__ folders by hand
after editing lobzip. `CACHE_GUARD` says whether the guard is active.
"""
import hashlib
import warnings
from pathlib import Path

from numba import njit

_PKG = Path(__file__).resolve().parent
_ROOT = _PKG.parent


def _source_hash() -> str:
    """One hash over the text of every module of the package."""
    h = hashlib.sha256()
    for path in sorted(_PKG.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


SOURCE_HASH = _source_hash()


def _install_cache_guard() -> bool:
    try:
        from numba.core import caching

        class LobzipCacheLocator(caching.InTreeCacheLocator):
            """numba's ordinary in-tree locator, with lobzip's source hash added to the stamp."""

            def get_source_stamp(self):
                return (super().get_source_stamp(), SOURCE_HASH)

            @classmethod
            def from_function(cls, py_func, py_file):
                try:
                    path = Path(py_file).resolve()
                    ours = path.is_relative_to(_ROOT) and not path.is_relative_to(_ROOT / ".venv")
                except (OSError, ValueError):
                    ours = False
                if not ours:
                    return None                  # numba falls through to its own locators
                return super().from_function(py_func, py_file)

        classes = caching.CacheImpl._locator_classes
        if not any(c.__name__ == "LobzipCacheLocator" for c in classes):
            classes.insert(0, LobzipCacheLocator)
        return True
    except Exception as exc:                     # noqa: BLE001  (a numba without this hook)
        warnings.warn("lobzip: could not install the numba cache guard (" + repr(exc) + "). After "
                      "editing any file of lobzip, delete the __pycache__ folders of lobzip, "
                      "tests and experiments, or stale compiled code will keep running.")
        return False


CACHE_GUARD = _install_cache_guard()

hot = njit(cache=True, _nrt=False)
alloc = njit(cache=True, _nrt=True)
