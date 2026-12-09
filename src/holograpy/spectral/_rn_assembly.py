"""Load the optional C++ bulk assembly kernel from an explicitly built library."""

from ctypes import CDLL, c_int, c_int64
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


def _pack_stencils(stencils):
    # The C ABI uses offsets for ragged rows and stores the first weights before the second
    counts = [len(indices) for indices, _, _ in stencils]
    offsets = np.empty(len(stencils) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    indices, first, second = zip(*stencils)
    columns = np.concatenate(indices, dtype=np.int64)
    weights = np.stack((np.concatenate(first), np.concatenate(second)))
    return offsets, columns, weights


def assemble_bulk_polynomial(library, coefficients, radial, transverse, fields):
    """Yield bulk coefficients A0, A1, A2 for A(k) = A0 + ik A1 - k² A2.

    Coefficients have shape (nr - 1, 8, 8, 10), and fields masks equation-field
    pairs. Python replaces the boundary and patch interface rows afterwards. Unsupported
    coefficients or nonfinite stencil weights yield three None values for Python assembly.
    The explicitly built library is loaded from library, and load or symbol errors propagate.
    """
    # The clean RN background has no mixed principal derivatives, which this kernel omits
    if (
        coefficients.ndim != 4
        or np.any(coefficients[..., 7:])
        or not np.isfinite(coefficients).all()
    ):
        yield from (None,) * 3
        return

    radial = _pack_stencils(radial)
    transverse = _pack_stencils(transverse)
    if not (np.isfinite(radial[2]).all() and np.isfinite(transverse[2]).all()):
        yield from (None,) * 3
        return

    native = CDLL(str(Path(library).expanduser().resolve()))
    assemble = native.holograpy_assemble_rn_bulk
    indices = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    values = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    field_mask = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    assemble.argtypes = (
        c_int64,
        c_int64,
        c_int,
        values,
        field_mask,
        indices,
        indices,
        values,
        indices,
        indices,
        values,
        indices,
        indices,
        values,
    )
    assemble.restype = None

    nr, ny = len(radial[0]) - 1, len(transverse[0]) - 1
    size = 8 * nr * ny
    coefficients = np.ascontiguousarray(coefficients, dtype=np.float64)
    fields = np.asarray(fields, dtype=np.uint8)
    entries_per_term = (nr - 1) * ny * np.count_nonzero(fields)
    # Each enabled pair contributes at most one center and both stencil widths for A0,
    # while A1 and A2 have at most one center entry per pair
    stencil_width = 1 + np.diff(radial[0]).max() + np.diff(transverse[0]).max()
    for power in range(3):
        maximum_entries = entries_per_term * (stencil_width if power == 0 else 1)
        offsets = np.empty(size + 1, dtype=np.int64)
        columns = np.empty(maximum_entries, dtype=np.int64)
        data = np.empty(maximum_entries, dtype=np.float64)
        assemble(nr, ny, power, coefficients, fields, *radial, *transverse, offsets, columns, data)
        count = offsets[-1]
        matrix = csr_matrix((data[:count], columns[:count], offsets), shape=(size, size))
        yield matrix.astype(np.complex128, copy=False)
