"""Periodic differentiation and Fourier-separated strip solves."""

from functools import partial
from itertools import groupby

import numpy as np
from scipy.fft import irfft, rfft
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu


def differentiate(values, wave, first, second=None):
    """Differentiate along x without mixing the two parts of a complex step.

    :param values: Samples with the periodic coordinate on axis one.
    :param wave: Nonnegative angular frequencies for the real transform.
    :param first: Destination for the first derivative.
    :param second: Optional destination for the second derivative.
    """
    if np.iscomplexobj(values):
        differentiate(values.real, wave, first.real, None if second is None else second.real)
        differentiate(values.imag, wave, first.imag, None if second is None else second.imag)
        return
    modes = rfft(values, axis=1)
    first[:] = irfft(1j * wave * modes, n=values.shape[1], axis=1)
    if second is not None:
        second[:] = irfft(-(wave**2) * modes, n=values.shape[1], axis=1)


def dense_inverse(matrix):
    """Factor a dense real strip and return a callable for repeated LU solves."""
    return partial(lu_solve, lu_factor(matrix), check_finite=False)


def sparse_inverse(matrix, scale=None):
    """Factor a strip with optional row equilibration.

    :param matrix: Sparse strip operator.
    :param scale: Optional multiplier for each equation row.
    :returns: Callable applying the sparse LU factors to columns of data.
    :raises MemoryError: If the estimated factorization exceeds the SuperLU index limit.
    """
    if 30 * matrix.nnz > np.iinfo(np.int32).max:
        raise MemoryError("SuperLU workspace estimate exceeds the 32-bit index limit")
    if scale is not None:
        matrix = matrix.multiply(scale[:, None])
    complex_factor = np.iscomplexobj(matrix.data)
    factor = splu(matrix.tocsc())

    def solve(rhs):
        """Apply the stored LU factors to a Fourier block."""
        if scale is not None:
            rhs = rhs * scale[:, None]
        if complex_factor:
            return factor.solve(rhs)
        # A real SuperLU factor accepts both quadratures as two real right-hand sides
        parts = factor.solve(np.column_stack((rhs.real, rhs.imag)))
        return parts[:, : rhs.shape[1]] + 1j * parts[:, rhs.shape[1] :]

    return solve


def solve_modes(values, axis, inverses):
    """Solve one strip per nonnegative frequency on an odd periodic grid.

    :param values: Real strip data in physical space.
    :param axis: Axis of the periodic coordinate.
    :param inverses: One solve callable per nonnegative frequency.
    :returns: Real solution with the original axis order.
    :raises ValueError: If the inverse count differs from the number of Fourier modes.
    """
    samples = np.moveaxis(values, axis, 0)
    modes = rfft(samples, axis=0)
    if len(modes) != len(inverses):
        raise ValueError("Each nonnegative Fourier mode needs an inverse")
    # Adjacent high harmonics sharing a strip factor become columns of a single solve
    first = 0
    for solve, group in groupby(inverses):
        count = len(list(group))
        block = modes[first : first + count]
        rhs = block.reshape(count, -1).T
        block[:] = solve(rhs).T.reshape(block.shape)
        first += count
    return np.moveaxis(irfft(modes, n=len(samples), axis=0), 0, axis)


def projection(target, source, length, maximum_mode):
    """Real Fourier projection on odd grids, using the periodic Dirichlet kernel.

    :param target: Longitudinal coordinates to evaluate.
    :param source: Uniform periodic sample positions.
    :param length: Longitudinal period.
    :param maximum_mode: Highest retained Fourier harmonic.
    :returns: Matrix mapping source samples to the target grid.
    """
    phase = (target[:, None] - source) / length
    phase -= np.rint(phase)
    n = 2 * maximum_mode + 1
    return (n / len(source)) * np.sinc(n * phase) / np.sinc(phase)
