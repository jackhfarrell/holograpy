"""Multiply within each patch and skip the off-patch zeros."""

import numpy as np
from numba import njit, prange


def bounds(patches, count, offset=0):
    """For each active point, return the half-open interval of its patch,
    subtracting offset from indices on the full grid.
    """
    result = np.empty((count, 2), np.int64)
    for patch in patches:
        lo, hi = patch.start - offset, patch.stop - offset
        result[lo:hi] = lo, hi
    return result


@njit(cache=True, parallel=True)
def radial_jets(values, V, R, RR, bounds, value_out, first_out, second_out):
    """Apply V, R and RR to each patch to get the field and its first two radial
    derivatives, which are still Chebyshev coefficients in y.
    """
    nr, nx, ny = values.shape
    for ir in prange(nr):
        lo, hi = bounds[ir]
        for ix in range(nx):
            for iy in range(ny):
                v = 0 * values[0, 0, 0]
                d = 0 * values[0, 0, 0]
                dd = 0 * values[0, 0, 0]
                for k in range(lo, hi):
                    a = values[k, ix, iy]
                    v += V[ir, k] * a
                    d += R[ir, k] * a
                    dd += RR[ir, k] * a
                value_out[ir, ix, iy], first_out[ir, ix, iy], second_out[ir, ix, iy] = v, d, dd


@njit(cache=True, parallel=True)
def transverse_jets(
    value, first, second, W, Y, YY, bounds, nodal, out_dy, out_dyy, out_dr, out_dry, out_drr
):
    """Evaluate the remaining y coefficients to get nodal values and the five
    derivatives in r and y, including the mixed derivative.
    """
    nr, nx, ny = value.shape
    for ir in prange(nr):
        for ix in range(nx):
            for iy in range(ny):
                lo, hi = bounds[iy]
                v = 0 * value[0, 0, 0]
                dy = 0 * value[0, 0, 0]
                dyy = 0 * value[0, 0, 0]
                dr = 0 * value[0, 0, 0]
                dry = 0 * value[0, 0, 0]
                drr = 0 * value[0, 0, 0]
                for k in range(lo, hi):
                    a, b, c = value[ir, ix, k], first[ir, ix, k], second[ir, ix, k]
                    v += W[iy, k] * a
                    dy += Y[iy, k] * a
                    dyy += YY[iy, k] * a
                    dr += W[iy, k] * b
                    dry += Y[iy, k] * b
                    drr += W[iy, k] * c
                nodal[ir, ix, iy] = v
                out_dy[ir, ix, iy] = dy
                out_dyy[ir, ix, iy] = dyy
                out_dr[ir, ix, iy] = dr
                out_dry[ir, ix, iy] = dry
                out_drr[ir, ix, iy] = drr


@njit(cache=True, parallel=True)
def radial_apply(values, matrix, bounds, out):
    """Multiply along r, using only coefficients in the same patch."""
    nr, nx, ny = values.shape
    for ir in prange(nr):
        lo, hi = bounds[ir]
        for ix in range(nx):
            for iy in range(ny):
                value = 0 * values[0, 0, 0]
                for k in range(lo, hi):
                    value += matrix[ir, k] * values[k, ix, iy]
                out[ir, ix, iy] = value


@njit(cache=True, parallel=True)
def transverse_apply(values, matrix, bounds, out):
    """Multiply along y, using only coefficients in the same patch."""
    nr, nx, ny = values.shape
    for ir in prange(nr):
        for ix in range(nx):
            for iy in range(ny):
                lo, hi = bounds[iy]
                value = 0 * values[0, 0, 0]
                for k in range(lo, hi):
                    value += matrix[iy, k] * values[ir, ix, k]
                out[ir, ix, iy] = value
