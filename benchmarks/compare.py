"""Compare two directories produced by run.py, including every saved profile."""

import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from run import CASES


def metrics(row):
    samples = row["samples"]
    counts = samples[-1]["counts"]
    return (
        median(s["seconds"] for s in samples),
        max(s["peak_mib"] for s in samples),
        row.get("newton", 0),
        row.get("krylov", counts.get("gmres", 0) + counts.get("cg", 0)),
        counts.get("jvp", 0),
    )


def compare(before, after):
    print("case              seconds          change    MiB       Newton  Krylov  JVP   profile")
    cases = CASES
    if (before / "continuation.json").exists() or (after / "continuation.json").exists():
        cases += ("continuation",)
    for case in cases:
        rows = [json.loads((p / f"{case}.json").read_text()) for p in (before, after)]
        if not all(row["passed"] for row in rows):
            raise ValueError(f"{case} failed acceptance")
        (t0, m0, *n0), (t1, m1, *n1) = map(metrics, rows)
        counts = "  ".join(f"{a:2d}/{b:<2d}" for a, b in zip(n0, n1))
        error = ""
        if "history" not in rows[0]:
            with np.load(before / f"{case}.npz") as a, np.load(after / f"{case}.npz") as b:
                if a.files != b.files or any(a[k].shape != b[k].shape for k in a):
                    raise ValueError(f"{case} profile shapes differ")
                error = max(np.max(abs(b[k] - a[k])) / np.max(abs(a[k])) for k in a)
                error = f"{error:.3g}"
        print(
            f"{case:15s} {t0:7.4f}/{t1:7.4f}  {t1 / t0 - 1:+7.1%}  "
            f"{m0:4.0f}/{m1:4.0f}  {counts}  {error}"
        )


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
