"""Keep compiled callers in sync with the kernels and constants they use."""

from hashlib import sha256
from pathlib import Path

from numba import njit
from numba.core.caching import FunctionCache

# Numba can embed helpers and layout constants from other modules in a caller.
_KERNEL_SOURCES = {
    "spectral/layout.py",
    "spectral/pointwise.py",
    "spectral/static_metric.py",
    "spectral/static_tensors.py",
    "spectral/warped.py",
}


def _source_digests():
    """Fingerprint the full package for benchmarks and the kernels for compilation."""
    root = Path(__file__).parent
    package = sha256()
    kernels = sha256()
    for source in sorted(root.rglob("*.py")):
        name = source.relative_to(root).as_posix()
        entry = name.encode() + b"\0" + source.read_bytes()
        package.update(entry)
        if name in _KERNEL_SOURCES:
            kernels.update(entry)
    return package.hexdigest(), kernels.digest()


KERNEL_SOURCE_DIGEST, _KERNEL_DIGEST = _source_digests()


class _KernelCache(FunctionCache):
    """Extend Numba's per-function key without changing its cache directory."""

    def _index_key(self, sig, codegen):
        return super()._index_key(sig, codegen), _KERNEL_DIGEST


def kernel(**options):
    """Compile a kernel with the shared dependency digest, unless JIT is disabled."""

    def decorate(function):
        dispatcher = njit(**options)(function)
        if dispatcher is not function:
            # Numba's enable_caching() always installs the default FunctionCache.
            dispatcher._cache = _KernelCache(function)
        return dispatcher

    return decorate
