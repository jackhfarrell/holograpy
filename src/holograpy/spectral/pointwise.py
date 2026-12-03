"""Compute metric derivatives and harmonic contractions at each point."""

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from .static_metric import MetricJets, MetricJetScratch, _metric_point, static_metric_jets
from .static_tensors import (
    StaticScratch,
    StaticTensors,
    _static_point_harmonic,
    _static_point_reduced,
    static_tensors,
)
from .warped import fill_reference


def reference_radial(grid, reference, parameters):
    """Evaluate the planar RN connection and its radial derivatives at the interior radial
    nodes.
    """
    radius = grid.r[grid.interior]
    nr = len(radius)
    values = np.zeros((8, nr, 1, 1))
    derivatives = np.zeros((8, 9, nr, 1, 1))
    jets = MetricJets.workspace(nr, static=True)
    tensors = StaticTensors.workspace(nr)
    connection = np.zeros((nr, 4, 4, 4))
    first = np.zeros((nr, 4, 4, 4, 4))
    static_metric_jets(
        radius,
        np.zeros(1),
        np.ones(1),
        np.zeros(1),
        np.zeros(1),
        np.zeros(1),
        values,
        derivatives,
        0,
        reference.zh,
        reference.Q2,
        parameters.mu,
        parameters.L,
        jets,
        MetricJetScratch.workspace(),
    )
    static_tensors(
        *jets[:5],
        jets.volume,
        connection,
        first,
        parameters.L,
        parameters.kappa2 / parameters.gF2,
        tensors,
        StaticScratch.workspace(),
        first,
    )
    return tensors.connection.copy(), first


def reference_workspace(dtype=float):
    """Allocate space for the connection and its first derivatives on each thread."""
    workers = get_num_threads()
    return np.empty((workers, 4, 4, 4), dtype), np.empty((workers, 4, 4, 4, 4), dtype)


@njit(cache=True)
def mapped_reference(radial, radial_first, ir, h, dh, ddh, dddh, y, gamma, first):
    """Write the RN connection and its first derivatives in the coordinates Y=h(x)y.

    The connection picks up a second derivative of the map, so its derivative needs the
    third derivative of h.
    """
    gamma.fill(0)
    first.fill(0)
    a, b, c, d, e = (
        radial[ir, 0, 0, 2],
        radial[ir, 1, 1, 2],
        radial[ir, 2, 1, 1],
        radial[ir, 2, 0, 0],
        radial[ir, 2, 2, 2],
    )
    aa, bb, cc, dd, ee = (
        radial_first[ir, 2, 0, 0, 2],
        radial_first[ir, 2, 1, 1, 2],
        radial_first[ir, 2, 2, 1, 1],
        radial_first[ir, 2, 2, 0, 0],
        radial_first[ir, 2, 2, 2, 2],
    )
    q = dh * y
    gamma[0, 0, 2] = gamma[0, 2, 0] = a
    gamma[1, 1, 2] = gamma[1, 2, 1] = b
    gamma[3, 3, 2] = gamma[3, 2, 3] = b
    gamma[2, 0, 0], gamma[2, 2, 2] = d, e
    gamma[2, 1, 1], gamma[2, 3, 3] = c * (1 + q * q), c * h * h
    gamma[2, 1, 3] = gamma[2, 3, 1] = c * h * q
    gamma[3, 1, 1] = ddh * y / h
    gamma[3, 1, 3] = gamma[3, 3, 1] = dh / h
    first[2, 0, 0, 2] = first[2, 0, 2, 0] = aa
    first[2, 1, 1, 2] = first[2, 1, 2, 1] = bb
    first[2, 3, 3, 2] = first[2, 3, 2, 3] = bb
    first[2, 2, 0, 0], first[2, 2, 2, 2] = dd, ee
    first[2, 2, 1, 1], first[2, 2, 3, 3] = cc * (1 + q * q), cc * h * h
    first[2, 2, 1, 3] = first[2, 2, 3, 1] = cc * h * q
    first[1, 2, 1, 1] = 2 * c * q * ddh * y
    first[1, 2, 1, 3] = first[1, 2, 3, 1] = c * (dh * q + h * ddh * y)
    first[1, 2, 3, 3] = 2 * c * h * dh
    first[3, 2, 1, 1] = 2 * c * q * dh
    first[3, 2, 1, 3] = first[3, 2, 3, 1] = c * h * dh
    first[1, 3, 1, 1] = y * (dddh / h - ddh * dh / (h * h))
    first[3, 3, 1, 1] = ddh / h
    first[1, 3, 1, 3] = first[1, 3, 3, 1] = ddh / h - (dh / h) ** 2


@njit(cache=True, parallel=True)
def evaluate_points(
    radius,
    transverse,
    height,
    slope,
    second,
    third,
    nodal,
    derivatives,
    radial_start,
    zh,
    Q2,
    mu,
    L,
    coupling,
    jets,
    jet_scratch,
    tensors,
    tensor_scratch,
    radial_reference,
    radial_first,
    reference,
    reference_first,
    metric_out,
    first_out,
    potential_out,
    volume_out,
    geometry=None,
    reference_polynomial=None,
    harmonic=False,
):
    """Compute the tensors at each point, keeping the metric and its derivatives for the
    independent checks.

    Each worker reuses its own temporary arrays, and the Einstein equations use
    coupling = kappa2/gF2.
    """
    nx, ny = len(height), len(transverse)
    for point in prange(len(tensors.maxwell)):
        worker = get_thread_id()
        ir = point // (nx * ny)
        ix, iy = (point // ny) % nx, point % ny
        _metric_point(
            point,
            radius,
            transverse,
            height,
            slope,
            second,
            third,
            nodal,
            derivatives,
            radial_start,
            zh,
            Q2,
            mu,
            L,
            jets,
            jet_scratch,
            worker,
            geometry,
        )
        if reference_polynomial is not None:
            fill_reference(
                reference_polynomial,
                ir,
                ix,
                transverse[iy],
                reference[worker],
                reference_first[worker],
            )
        else:
            mapped_reference(
                radial_reference,
                radial_first,
                ir,
                height[ix],
                slope[ix],
                second[ix],
                third[ix],
                transverse[iy],
                reference[worker],
                reference_first[worker],
            )
        if harmonic:
            _static_point_harmonic(
                point,
                *jets[:5],
                jets.volume,
                reference,
                reference_first,
                L,
                coupling,
                tensors,
                tensor_scratch,
                worker,
                worker,
            )
        else:
            _static_point_reduced(
                point,
                *jets[:5],
                jets.volume,
                reference,
                reference_first,
                L,
                coupling,
                tensors,
                tensor_scratch,
                worker,
                worker,
            )
        metric_out[point] = jets.metric[worker]
        first_out[point] = jets.first[worker]
        potential_out[point] = jets.potential_first[worker]
        volume_out[point] = jets.volume[worker]


@njit(cache=True, parallel=True)
def evaluate_residual(
    radius,
    transverse,
    height,
    slope,
    second,
    third,
    nodal,
    derivatives,
    radial_start,
    zh,
    Q2,
    mu,
    L,
    coupling,
    jets,
    jet_scratch,
    tensors,
    tensor_scratch,
    radial_reference,
    radial_first,
    reference,
    reference_first,
    half,
    rows,
    geometry=None,
    reference_polynomial=None,
    background_values=None,
    background_derivatives=None,
    complex_step=1e-30,
):
    """Write the equations straight into the Newton rows so that we never store the full
    metric and curvature at every point.

    For a split Jacobian product, the real background and its derivatives are supplied
    separately from the perturbation.
    """
    nx, ny = len(height), len(transverse)
    nr = nodal.shape[1]
    for point in prange((nr - 1) * nx * ny):
        worker = get_thread_id()
        ir = point // (nx * ny)
        ix, iy = (point // ny) % nx, point % ny
        _metric_point(
            point,
            radius,
            transverse,
            height,
            slope,
            second,
            third,
            nodal,
            derivatives,
            radial_start,
            zh,
            Q2,
            mu,
            L,
            jets,
            jet_scratch,
            worker,
            geometry,
            background_values,
            background_derivatives,
            complex_step,
        )
        if reference_polynomial is not None:
            fill_reference(
                reference_polynomial,
                ir,
                ix,
                transverse[iy],
                reference[worker],
                reference_first[worker],
            )
        else:
            mapped_reference(
                radial_reference,
                radial_first,
                ir,
                height[ix],
                slope[ix],
                second[ix],
                third[ix],
                transverse[iy],
                reference[worker],
                reference_first[worker],
            )
        _static_point_harmonic(
            worker,
            *jets[:5],
            jets.volume,
            reference,
            reference_first,
            L,
            coupling,
            tensors,
            tensor_scratch,
            worker,
            worker,
        )
        r = radius[ir]
        s = 1 - r * r
        z = zh * s
        for field, (a, b) in enumerate(((0, 0), (2, 2), (1, 1), (3, 3), (2, 1), (2, 3), (1, 3))):
            weight = z * z
            if field == 0:
                weight /= r * r
            elif field == 1:
                weight = s * s
            elif field == 4 or field == 5:
                weight = zh * s * s / r
            rows[field, ir, ix, iy] = weight * tensors.einstein[worker, a, b]
        rows[7, ir, ix, iy] = zh * zh / r * tensors.maxwell[worker]
        if iy == 0 or iy == ny - 1:
            if half and iy == 0:
                for field in range(8):
                    scale = 1 / zh if field == 4 or field == 5 else 1.0
                    value = (
                        nodal[field, ir, ix, iy]
                        if field == 5 or field == 6
                        else derivatives[field, 2, ir, ix, iy]
                    )
                    if background_values is not None:
                        base = (
                            background_values[field, ir, ix, iy]
                            if field == 5 or field == 6
                            else background_derivatives[field, 2, ir, ix, iy]
                        )
                        rows[field, ir, ix, iy] = scale * (base + 1j * complex_step * value)
                    else:
                        rows[field, ir, ix, iy] = scale * value
            else:
                normal = (-1 if iy == 0 else 1) / np.sqrt(tensors.inverse[worker, 3, 3])
                gamma = tensors.connection[worker]
                rows[0, ir, ix, iy] = -z / (r * r) * normal * gamma[3, 0, 0]
                rows[1, ir, ix, iy] = -z / (zh * zh) * normal * gamma[3, 2, 2]
                rows[2, ir, ix, iy] = -z * normal * gamma[3, 1, 1]
                rows[3, ir, ix, iy] = L * L / (zh * s * s) * tensors.deturck[worker, 3]
                rows[4, ir, ix, iy] = -z / (zh * r) * normal * gamma[3, 2, 1]
                rows[5, ir, ix, iy] = nodal[5, ir, ix, iy] / zh
                rows[6, ir, ix, iy] = nodal[6, ir, ix, iy]
                if background_values is not None:
                    rows[5, ir, ix, iy] = (
                        background_values[5, ir, ix, iy] + 1j * complex_step * nodal[5, ir, ix, iy]
                    ) / zh
                    rows[6, ir, ix, iy] = (
                        background_values[6, ir, ix, iy] + 1j * complex_step * nodal[6, ir, ix, iy]
                    )
                flux = 0 * normal
                for a in range(1, 4):
                    flux += tensors.inverse[worker, 3, a] * jets.potential_first[worker, a, 0]
                rows[7, ir, ix, iy] = (
                    L**3 * zh * zh / z**3 * normal * tensors.inverse[worker, 0, 0] * flux
                )
    for field in range(8):
        scale = 1 / zh if field == 4 or field == 5 else 1.0
        for ix in range(nx):
            for iy in range(ny):
                rows[field, -1, ix, iy] = scale * nodal[field, -1, ix, iy]
                if background_values is not None:
                    rows[field, -1, ix, iy] = scale * (
                        background_values[field, -1, ix, iy]
                        + 1j * complex_step * nodal[field, -1, ix, iy]
                    )
