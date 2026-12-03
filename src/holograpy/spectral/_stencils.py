"""Differentiate local polynomials on clustered grids.

These short stencils approximate the spectral derivatives in the preconditioner.
"""

from math import factorial

import numpy as np


def _stencil_indices(size, index, count=9):
    count = min(count, size)
    start = min(max(index - count // 2, 0), size - count)
    return np.arange(start, start + count)


def _stencil_weights(nodes, point, derivative):
    # Scale the small node separations before solving the moment equations
    scale = np.max(np.abs(nodes - point))
    offsets = (nodes - point) / scale
    powers = np.arange(len(nodes))
    moments = np.zeros(len(nodes))
    moments[derivative] = factorial(derivative)
    return np.linalg.solve(offsets[None, :] ** powers[:, None], moments) / scale**derivative
