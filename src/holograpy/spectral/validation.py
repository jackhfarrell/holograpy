"""Check every physical point while keeping only a few radial rows in memory."""

from types import SimpleNamespace

import numpy as np

from ._bulk import DisplacementBulk
from .equilibrium import Fields
from .grid import make_grid, transfer_fields
from .horizon import audit as horizon_audit
from .pointwise import evaluate_points
from .static_tensors import StaticTensors


def _defects(grid, p, first, tensors, g, potential, volume, wall_stress):
    """Measure each component in an orthonormal frame before taking maxima."""
    shape = volume.shape
    E = tensors.einstein.reshape(*shape, 4, 4)
    inverse = tensors.inverse.reshape(*shape, 4, 4)
    connection = tensors.connection.reshape(*shape, 4, 4, 4)
    deturck = tensors.deturck.reshape(*shape, 4)
    frame = np.zeros_like(g)
    frame[..., 0, 0] = 1 / np.sqrt(-g[..., 0, 0])
    frame[..., 1:, 1:] = np.linalg.inv(np.linalg.cholesky(g[..., 1:, 1:]))
    original = frame @ E @ frame.swapaxes(-1, -2)
    norms = p.L**2 * np.max(abs(original), axis=(-2, -1))
    xi = p.L * np.sqrt(np.maximum(0, np.einsum("...a,...ab,...b->...", deturck, g, deturck)))
    field_scale = max(abs(p.mu), p.T)
    maxwell = (
        p.L**2 * np.sqrt(-g[..., 0, 0]) * abs(tensors.maxwell.reshape(shape)) / volume / field_scale
    )
    wall_error, insulation = 0.0, 0.0
    for j in (0, -1):
        h = g[:, :, j, :3, :3]
        basis = np.zeros_like(h)
        basis[..., 0, 0] = 1 / np.sqrt(-h[..., 0, 0])
        basis[..., 1:, 1:] = np.linalg.inv(np.linalg.cholesky(h[..., 1:, 1:]))
        normal = 1 / np.sqrt(inverse[:, :, j, 3, 3])
        K = -normal[..., None, None] * connection[:, :, j, 3, :3, :3]
        if j in wall_stress:
            K = (-K if j == 0 else K) - wall_stress[j]
        proper = basis @ K @ basis.swapaxes(-1, -2)
        wall_error = max(wall_error, float(p.L * np.max(abs(proper))))
        flux = np.sum(inverse[:, :, j, 3, 1:] * potential[:, :, j, 1:, 0], axis=-1)
        flux *= normal * inverse[:, :, j, 0, 0]
        insulation = max(
            insulation, float(np.max(p.L * np.sqrt(-h[..., 0, 0]) * abs(flux) / field_scale))
        )
    peak = np.unravel_index(np.argmax(norms), norms.shape)
    gauge_peak = np.unravel_index(np.argmax(xi), xi.shape)
    return dict(
        einstein_max=float(norms.max()),
        deturck_max=float(xi.max()),
        maxwell_max=float(maxwell.max()),
        junction_max=wall_error,
        insulation_max=insulation,
        einstein_peak=[
            float(grid.r[first + peak[0]]),
            float(grid.x[peak[1]]),
            float(grid.y[peak[2]]),
        ],
        deturck_peak=[
            float(grid.r[first + gauge_peak[0]]),
            float(grid.x[gauge_peak[1]]),
            float(grid.y[gauge_peak[2]]),
        ],
    )


def refined_grid(grid, *, increment=4):
    """Raise the order on every patch and refine the Fourier grid."""
    c = grid.full_channel
    return make_grid(
        tuple(n + increment for n in c.radial_intervals),
        c.radial_breaks,
        tuple(n + increment for n in c.transverse_intervals),
        c.transverse_breaks,
        2 * len(grid.x) - 1,
        length=grid.length,
        width=grid.width,
        half=grid.half,
        width_cosines=grid.width_cosines,
        width_sines=grid.width_sines,
        warp_roughness=grid.warp_roughness,
        center_cosines=grid.center_cosines,
        center_sines=grid.center_sines,
    )


def background_accepted(report, *, equation=1e-3, gauge=1e-4):
    """Require the bulk and horizon checks to pass on both grids.

    The DeTurck vector has its own tolerance, gauge, while the other defects use equation.
    """
    for key in ("solved", "dense", "horizon", "dense_horizon"):
        if key not in report:
            return False
        row = report[key]
        for name in ("einstein_max", "junction_max"):
            if not np.isfinite(row[name]) or row[name] > equation:
                return False
        if not np.isfinite(row["deturck_max"]) or row["deturck_max"] > gauge:
            return False
        for name in ("maxwell_max", "insulation_max"):
            if name in row and (not np.isfinite(row[name]) or row[name] > equation):
                return False
    return True


def physical_diagnostics(problem, fields, *, radial_rows=4):
    """Evaluate the original field equations a few radial rows at a time."""
    grid, p = problem.grid, problem.parameters
    operator = DisplacementBulk(grid, p, linearization=False)
    w = operator.differentiate_fields(fields.bulk)
    start, stop, _ = grid.interior.indices(len(grid.r))
    stresses = {}
    if p.kw:
        from .wall_axion import wall_solutions

        stresses = {j: wall.covariant_stress for j, wall in wall_solutions(problem, fields)}
    report = {}
    for first in range(start, stop, radial_rows):
        last = min(stop, first + radial_rows)
        shape = (last - first, len(grid.x), len(grid.y))
        count = int(np.prod(shape))
        tensors = StaticTensors.workspace(count)
        metric = np.empty((count, 4, 4))
        potential = np.empty((count, 4, 4))
        volume = np.empty(count)
        polynomial = operator.reference_polynomial
        if polynomial is not None:
            polynomial = polynomial._replace(
                values=polynomial.values[:, first:last],
                dx=polynomial.dx[:, first:last],
                dr=polynomial.dr[:, first:last],
            )
        evaluate_points(
            grid.r,
            grid.y,
            grid.h,
            grid.dh,
            operator.height_second,
            operator.height_third,
            w.nodal,
            w.derivative_values,
            first,
            operator.reference.zh,
            operator.reference.Q2,
            p.mu,
            p.L,
            p.kappa2 / p.gF2,
            w.flat,
            w.jet_scratch,
            tensors,
            operator.real_scratch,
            operator.radial_reference[first:last],
            operator.radial_first[first:last],
            *operator.reference_work,
            metric,
            potential,
            volume,
            operator.geometry,
            polynomial,
        )
        row = _defects(
            grid,
            p,
            first,
            tensors,
            metric.reshape(*shape, 4, 4),
            potential.reshape(*shape, 4, 4),
            volume.reshape(shape),
            {j: a[first:last] for j, a in stresses.items()},
        )
        if not report:
            report = row
        else:
            for key, value in row.items():
                if key.endswith("_peak"):
                    continue
                if value > report[key]:
                    report[key] = value
                    peak = key.removesuffix("_max") + "_peak"
                    if peak in row:
                        report[peak] = row[peak]
        del tensors, metric, potential, volume
    return report


def diagnose(problem, fields):
    """Check the bulk and horizon equations on the solve grid and between its nodes."""
    report = dict(
        solved=physical_diagnostics(problem, fields, radial_rows=2),
        horizon=horizon_audit(problem, fields),
    )
    modes = np.fft.rfft(fields.bulk, axis=2)
    report["fourier_relative_tail"] = float(
        np.max(abs(modes[:, :, -2:])) / max(np.max(abs(modes)), 1e-30)
    )
    del modes
    grid = refined_grid(problem.grid, increment=3)
    values = Fields(transfer_fields(problem.grid, fields.bulk, grid))
    independent = SimpleNamespace(
        grid=grid, parameters=problem.parameters, reference=problem.reference
    )
    report["dense"] = physical_diagnostics(independent, values, radial_rows=2)
    report["dense_horizon"] = horizon_audit(independent, values)
    report["accepted_background"] = background_accepted(report)
    return report
