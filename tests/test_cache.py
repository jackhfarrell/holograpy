import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile


def test_nested_kernel_change_invalidates_cached_caller(tmp_path):
    package = tmp_path / "holograpy"
    spectral = package / "spectral"
    spectral.mkdir(parents=True)
    source = Path(__file__).parents[1] / "src" / "holograpy" / "_cache.py"
    copyfile(source, package / "_cache.py")
    init = package / "__init__.py"
    init.write_text("from ._cache import KERNEL_SOURCE_DIGEST\n")
    (spectral / "__init__.py").touch()
    dependency = spectral / "static_metric.py"
    dependency.write_text(
        "from .._cache import kernel\n@kernel()\ndef value(x):\n    return x + 1\n"
    )
    caller = spectral / "pointwise.py"
    caller.write_text(
        "from .._cache import kernel\nfrom .static_metric import value\n"
        "@kernel()\ndef evaluate(x):\n    return 2 * value(x)\n"
    )
    environment = dict(
        os.environ,
        PYTHONPATH=str(tmp_path),
        NUMBA_CACHE_DIR=str(tmp_path / "cache"),
        NUMBA_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def evaluate():
        command = """
import json
import os
import numba

base = os.environ["NUMBA_CACHE_DIR"]
from holograpy import KERNEL_SOURCE_DIGEST
from holograpy.spectral.pointwise import evaluate

assert os.environ["NUMBA_CACHE_DIR"] == numba.config.CACHE_DIR == base
value = evaluate(3)
stats = evaluate.stats
print(json.dumps(dict(value=value, digest=KERNEL_SOURCE_DIGEST,
                      hits=sum(stats.cache_hits.values()), path=stats.cache_path)))
"""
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
    assert first["value"] == 8 and first["hits"] == 0
    assert Path(first["path"]).is_relative_to(tmp_path / "cache")

    init.write_text(init.read_text() + "# Unrelated package edit\n")
    warm = evaluate()
    assert warm["digest"] != first["digest"]
    assert warm["value"] == 8 and warm["hits"] == 1

    dependency.write_text(dependency.read_text().replace("x + 1", "x + 2"))
    changed = evaluate()
    assert changed["value"] == 10 and changed["hits"] == 0
