"""Build physical metric derivatives without temporary arrays over the grid.

We use (t,x,r,y), z=zh*(1-r²) and Y=h(x)y, with fields (theta,lZ,lX,lY,U,F,B,lV), and
evaluate only for 0<r<1. Each scalar stores its value, four first derivatives and sixteen
second derivatives.
"""

from typing import NamedTuple

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange


class MetricJets(NamedTuple):
    """Metric and electric derivatives at the flattened active points."""

    metric: np.ndarray
    first: np.ndarray
    second: np.ndarray
    potential_first: np.ndarray
    potential_second: np.ndarray
    volume: np.ndarray

    @classmethod
    def workspace(cls, count, dtype=float, *, static=False):
        """Allocate the metric and electric derivatives, storing only the spatial second
        derivatives of the metric when static=True.
        """
        return cls(
            np.empty((count, 4, 4), dtype),
            np.empty((count, 4, 4, 4), dtype),
            np.empty((count, 3 if static else 4, 3 if static else 4, 4, 4), dtype),
            np.empty((count, 4, 4), dtype),
            np.empty((count, 4, 4, 4), dtype),
            np.empty(count, dtype),
        )


class MetricJetScratch(NamedTuple):
    """One set of scalar derivative buffers per Numba thread."""

    jets: np.ndarray

    @classmethod
    def workspace(cls, dtype=float):
        """Allocate one scalar derivative array per Numba thread."""
        return cls(np.empty((get_num_threads(), 30, 21), dtype))


@njit(cache=True, parallel=True)
def static_metric_jets(
    radius,
    transverse,
    height,
    slope,
    height_second,
    height_third,
    values,
    derivatives,
    radial_start,
    zh,
    Q2,
    mu,
    L,
    out,
    scratch,
    geometry=None,
):
    """Evaluate metric derivatives from the nodal fields.

    The derivative array has shape (8,9,nr,nx,ny), with components in dr, dx, dy, drr, dxx,
    dyy, drx, dry, dxy order, and radial_start is the first radial index to evaluate. Each
    call overwrites out and scratch.
    """
    for point in prange(len(out.volume)):
        _metric_point(
            point,
            radius,
            transverse,
            height,
            slope,
            height_second,
            height_third,
            values,
            derivatives,
            radial_start,
            zh,
            Q2,
            mu,
            L,
            out,
            scratch,
            -1,
            geometry,
        )


@njit(cache=True)
def _metric_point(
    point,
    radius,
    transverse,
    height,
    slope,
    height_second,
    height_third,
    values,
    derivatives,
    radial_start,
    zh,
    Q2,
    mu,
    L,
    out,
    scratch,
    output_point=-1,
    geometry=None,
    background_values=None,
    background_derivatives=None,
    complex_step=1e-30,
):
    destination = np.int64(point) if output_point < 0 else np.int64(output_point)
    ny, nx = len(transverse), len(height)
    ir = point // (nx * ny) + radial_start
    ix, iy = (point // ny) % nx, point % ny
    jets = scratch.jets[get_thread_id()]
    jets.fill(0)
    for field in range(8):
        jet, derivative = jets[field], derivatives[field]
        jet[0] = values[field, ir, ix, iy]
        jet[2] = derivative[1, ir, ix, iy]
        jet[3] = derivative[0, ir, ix, iy]
        jet[4] = derivative[2, ir, ix, iy]
        jet[10] = derivative[4, ir, ix, iy]
        jet[15] = derivative[3, ir, ix, iy]
        jet[20] = derivative[5, ir, ix, iy]
        jet[11] = jet[14] = derivative[6, ir, ix, iy]
        jet[12] = jet[18] = derivative[8, ir, ix, iy]
        jet[16] = jet[19] = derivative[7, ir, ix, iy]
        if background_values is not None:
            # Keep real background and direction arrays separate until the point calculation
            for component in range(21):
                jet[component] *= 1j * complex_step
            jet[0] += background_values[field, ir, ix, iy]
            base = background_derivatives[field]
            jet[2] += base[1, ir, ix, iy]
            jet[3] += base[0, ir, ix, iy]
            jet[4] += base[2, ir, ix, iy]
            jet[10] += base[4, ir, ix, iy]
            jet[15] += base[3, ir, ix, iy]
            jet[20] += base[5, ir, ix, iy]
            jet[11] += base[6, ir, ix, iy]
            jet[14] += base[6, ir, ix, iy]
            jet[12] += base[8, ir, ix, iy]
            jet[18] += base[8, ir, ix, iy]
            jet[16] += base[7, ir, ix, iy]
            jet[19] += base[7, ir, ix, iy]

    r, y, h, dh = jets[8], jets[9], jets[10], jets[11]
    r[0], r[3] = radius[ir], 1
    y[0], y[4] = transverse[iy], 1
    h[0], h[2], h[10] = height[ix], slope[ix], height_second[ix]
    dh[0], dh[2], dh[10] = slope[ix], height_second[ix], height_third[ix]
    if geometry is not None:
        for component in range(21):
            h[component] = geometry[0, ir, ix, component]
            dh[component] = geometry[1, ir, ix, component]
    r2, s, fhat = jets[12], jets[13], jets[14]
    Z, X, Y, time = jets[15], jets[16], jets[17], jets[18]
    wall, radial_x, radial_y = jets[19], jets[20], jets[21]
    conformal, potential = jets[22], jets[23]
    a, b, c, d, e, f = jets[24], jets[25], jets[26], jets[27], jets[28], jets[29]

    _multiply(r, r, r2)
    _scale(r2, -1, s)
    s[0] += 1
    _multiply(s, s, a)
    _multiply(a, s, b)
    _scale(b, -Q2, fhat)
    _add(fhat, a, fhat)
    _add(fhat, s, fhat)
    fhat[0] += 1
    _exponential(jets[1], Z)
    _exponential(jets[2], X)
    _exponential(jets[3], Y)
    _multiply(r2, jets[0], a)
    _exponential(a, time)
    _multiply(dh, y, a)
    _add(a, jets[6], wall)
    if geometry is not None and geometry.shape[0] > 3:
        _add(wall, geometry[3, ir, ix], wall)
    _multiply(r, jets[4], radial_x)
    if geometry is None:
        _multiply(r, jets[5], radial_y)
    else:
        _multiply(geometry[2, ir, ix], y, a)
        if geometry.shape[0] > 3:
            _add(a, geometry[4, ir, ix], a)
        _add(jets[5], a, a)
        _multiply(r, a, radial_y)
    _multiply(s, s, a)
    _reciprocal(a, b)
    _scale(b, (L / zh) ** 2, conformal)
    _exponential(jets[7], a)
    _multiply(r2, a, b)
    _scale(b, mu, potential)

    g, dg, ddg = out.metric[destination], out.first[destination], out.second[destination]
    g.fill(0)
    dg.fill(0)
    ddg.fill(0)
    _multiply(r2, fhat, a)
    _multiply(a, Z, b)
    _multiply(b, time, c)
    _multiply(c, conformal, d)
    _store(d, -1, g, dg, ddg, 0, 0)

    _multiply(wall, wall, a)
    _multiply(Y, a, b)
    _add(X, b, c)
    _multiply(conformal, c, d)
    _store(d, 1, g, dg, ddg, 1, 1)

    _reciprocal(fhat, a)
    _multiply(Z, a, b)
    _scale(b, 4 * zh**2, c)
    _multiply(radial_x, radial_x, d)
    _multiply(X, d, e)
    _add(c, e, c)
    _multiply(radial_y, radial_y, d)
    _multiply(Y, d, e)
    _add(c, e, c)
    _multiply(conformal, c, f)
    _store(f, 1, g, dg, ddg, 2, 2)

    _multiply(h, h, a)
    _multiply(Y, a, b)
    _multiply(conformal, b, c)
    _store(c, 1, g, dg, ddg, 3, 3)

    _multiply(X, radial_x, a)
    _multiply(Y, wall, b)
    _multiply(b, radial_y, c)
    _add(a, c, d)
    _multiply(conformal, d, e)
    _store(e, 1, g, dg, ddg, 1, 2)

    _multiply(Y, h, a)
    _multiply(a, wall, b)
    _multiply(conformal, b, c)
    _store(c, 1, g, dg, ddg, 1, 3)
    _multiply(a, radial_y, b)
    _multiply(conformal, b, c)
    _store(c, 1, g, dg, ddg, 2, 3)

    Afirst, Asecond = out.potential_first[destination], out.potential_second[destination]
    Afirst.fill(0)
    Asecond.fill(0)
    for k in range(4):
        Afirst[k, 0] = potential[1 + k]
        for j in range(4):
            Asecond[k, j, 0] = potential[5 + 4 * k + j]
    # The triangular spatial frame drops both shears from the determinant
    out.volume[destination] = (
        2 * zh * r[0] * conformal[0] ** 2 * Z[0] * h[0] * np.sqrt(X[0] * Y[0] * time[0])
    )


@njit(cache=True)
def _multiply(a, b, out):
    # Write products separately so second derivatives can still use the original first derivatives
    out[0] = a[0] * b[0]
    for k in range(4):
        out[1 + k] = a[1 + k] * b[0] + a[0] * b[1 + k]
        for j in range(4):
            index = 5 + 4 * k + j
            out[index] = (
                a[index] * b[0] + a[1 + k] * b[1 + j] + a[1 + j] * b[1 + k] + a[0] * b[index]
            )


@njit(cache=True)
def _add(a, b, out):
    for k in range(21):
        out[k] = a[k] + b[k]


@njit(cache=True)
def _scale(a, factor, out):
    for k in range(21):
        out[k] = factor * a[k]


@njit(cache=True)
def _exponential(a, out):
    value = np.exp(a[0])
    out[0] = value
    for k in range(4):
        out[1 + k] = value * a[1 + k]
        for j in range(4):
            index = 5 + 4 * k + j
            out[index] = value * (a[index] + a[1 + k] * a[1 + j])


@njit(cache=True)
def _reciprocal(a, out):
    value = 1 / a[0]
    squared = value * value
    twice_cubed = 2 * squared * value
    out[0] = value
    for k in range(4):
        out[1 + k] = -squared * a[1 + k]
        for j in range(4):
            index = 5 + 4 * k + j
            out[index] = twice_cubed * a[1 + k] * a[1 + j] - squared * a[index]


@njit(cache=True)
def _store(jet, factor, metric, first, second, a, b):
    metric[a, b] = metric[b, a] = factor * jet[0]
    for k in range(4):
        first[k, a, b] = first[k, b, a] = factor * jet[1 + k]
    offset = 4 - second.shape[0]
    for k in range(second.shape[0]):
        for j in range(second.shape[1]):
            second[k, j, a, b] = second[k, j, b, a] = (
                factor * jet[5 + 4 * (k + offset) + j + offset]
            )
