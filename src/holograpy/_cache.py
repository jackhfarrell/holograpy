import os
import re
from hashlib import sha256
from pathlib import Path

import numba
from numba.misc.appdirs import AppDirs

USER_CACHE_DIR = Path(AppDirs("holograpy", appauthor=False).user_cache_dir)


def _configure_kernel_cache():
    """Select a Numba cache keyed by the package sources.

    :returns: SHA-256 digest identifying the compiled kernels.
    """
    # Changing a kernel also invalidates the cached code that calls it
    digest = sha256()
    root = Path(__file__).parent
    sources = (*root.rglob("*.py"), *root.rglob("*.cpp"))
    for source in sorted(sources):
        name = source.relative_to(root).as_posix()
        digest.update(name.encode() + b"\0" + source.read_bytes())
    fingerprint = digest.hexdigest()
    requested = os.environ.get("NUMBA_CACHE_DIR") or numba.config.CACHE_DIR
    base = Path(requested) if requested else USER_CACHE_DIR / "numba"
    if re.fullmatch(r"holograpy-[0-9a-f]{64}", base.name):
        base = base.parent
    os.environ["NUMBA_CACHE_DIR"] = str(base / f"holograpy-{fingerprint}")
    numba.config.reload_config()
    return fingerprint


KERNEL_SOURCE_DIGEST = _configure_kernel_cache()
