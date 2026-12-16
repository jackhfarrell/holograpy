"""Periodic differentiation and Fourier-separated strip solves."""

from functools import partial

import numpy as np
from scipy.fft import irfft, rfft
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu


def differentiate(values, wave, first, second=None):
    """Differentiate along x without mixing the two parts of a complex step."""
    if np.iscomplexobj(values):
        differentiate(values.real, wave, first.real, None if second is None else second.real)
        differentiate(values.imag, wave, first.imag, None if second is None else second.imag)
        return
    modes = rfft(values, axis=1)
    first[:] = irfft(1j * wave * modes, n=values.shape[1], axis=1)
    if second is not None:
        second[:] = irfft(-(wave**2) * modes, n=values.shape[1], axis=1)


def dense_inverse(matrix):
    """Factor a real strip once for repeated solves."""
    return partial(lu_solve, lu_factor(matrix), check_finite=False)


def sparse_inverse(matrix, scale=None):
    """Factor a strip with optional row equilibration."""
    if 30 * matrix.nnz > np.iinfo(np.int32).max:
        raise MemoryError("SuperLU workspace estimate exceeds the 32-bit index limit")
    if scale is not None:
        matrix = matrix.multiply(scale[:, None])
    complex_factor = np.iscomplexobj(matrix.data)
    factor = splu(matrix.tocsc())

    def solve(rhs):
        if scale is not None:
            rhs = rhs * scale
        if complex_factor:
            return factor.solve(rhs)
        # A real SuperLU factor accepts both quadratures as two real right-hand sides
        parts = factor.solve(np.column_stack((rhs.real, rhs.imag)))
        return parts[:, 0] + 1j * parts[:, 1]

    return solve


def solve_modes(values, axis, inverses):
    """Solve one strip per nonnegative frequency on an odd periodic grid."""
    samples = np.moveaxis(values, axis, 0)
    modes = rfft(samples, axis=0)
    for mode, solve in zip(modes, inverses, strict=True):
        mode[:] = solve(mode.ravel()).reshape(mode.shape)
    return np.moveaxis(irfft(modes, n=len(samples), axis=0), 0, axis)
