import json
import os
import subprocess
import sys
from pathlib import Path


def test_nested_kernel_change_invalidates_cached_caller(tmp_path):
    package = tmp_path / "holograpy"
    package.mkdir()
    source = Path(__file__).parents[1] / "src" / "holograpy" / "_cache.py"
    (package / "_cache.py").write_text(source.read_text())
    (package / "__init__.py").write_text("from . import _cache\n")
    spectral = package / "spectral"
    spectral.mkdir()
    (spectral / "__init__.py").touch()
    dependency = spectral / "dependency.py"
    dependency.write_text(
        "from numba import njit\n@njit(cache=True)\ndef value(x):\n    return x + 1\n"
    )
    caller = package / "caller.py"
    caller.write_text(
        "from numba import njit\nfrom .spectral.dependency import value\n"
        "@njit(cache=True)\ndef evaluate(x):\n    return 2 * value(x)\n"
    )
    stamp = caller.stat().st_mtime_ns
    environment = dict(
        os.environ,
        PYTHONPATH=str(tmp_path),
        NUMBA_CACHE_DIR=str(tmp_path / "cache"),
        NUMBA_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def evaluate():
        command = (
            "import json, os; from holograpy.caller import evaluate; "
            "print(json.dumps(dict(value=evaluate(3), cache=os.environ['NUMBA_CACHE_DIR'])))"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", command],
            env=environment,
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout.splitlines()[-1])

    first = evaluate()
    dependency.write_text(dependency.read_text().replace("x + 1", "x + 2"))
    second = evaluate()
    assert caller.stat().st_mtime_ns == stamp
    assert first["value"] == 8
    assert second["value"] == 10
    assert first["cache"] != second["cache"]
    assert Path(first["cache"]).parent == tmp_path / "cache"
    assert Path(second["cache"]).parent == tmp_path / "cache"
