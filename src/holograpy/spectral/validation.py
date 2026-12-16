"""Check every physical point while keeping only a few radial rows in memory."""

import numpy as np
from scipy import fft

from ._bulk import allocate_derivative_panel, differentiate_radial_patch
from .equilibrium import Fields
from .grid import make_grid, transfer_fields
from .horizon import audit as horizon_audit
from .pointwise import EquilibriumGeometry, PhysicalTensors, evaluate_equilibrium_panel
from .reference import BackgroundData


def _physical_defects(grid, parameters, first, tensors, shape, wall_stress):
    """Measure each component in an orthonormal frame before taking maxima.

    :param grid: Modal equilibrium grid.
    :param parameters: Physical sources and couplings.
    :param first: Global radial index of the first row.
    :param tensors: Ungauged physical tensors on the current batch.
    :param shape: Batch dimensions in (r, x, y) order.
    :param wall_stress: Covariant scalar stresses keyed by wall index.
    :returns: Dimensionless maxima and locations of the Einstein and gauge peaks.
    """
    metric = tensors.metric.reshape(*shape, 4, 4)
    potential = tensors.electric.reshape(*shape, 4)
    volume = tensors.volume.reshape(shape)
    einstein_tensor = tensors.einstein.reshape(*shape, 4, 4)
    inverse = tensors.inverse.reshape(*shape, 4, 4)
    connection = tensors.connection.reshape(*shape, 4, 4, 4)
    deturck = tensors.deturck.reshape(*shape, 4)
    frame = np.zeros_like(metric)
    frame[..., 0, 0] = 1 / np.sqrt(-metric[..., 0, 0])
    frame[..., 1:, 1:] = np.linalg.inv(np.linalg.cholesky(metric[..., 1:, 1:]))
    original = frame @ einstein_tensor @ frame.swapaxes(-1, -2)
    norms = parameters.L**2 * np.max(abs(original), axis=(-2, -1))
    deturck_norm = parameters.L * np.sqrt(
        np.maximum(0, np.einsum("...a,...ab,...b->...", deturck, metric, deturck))
    )
    field_scale = max(abs(parameters.mu), parameters.T)
    maxwell = (
        parameters.L**2
        * np.sqrt(-metric[..., 0, 0])
        * abs(tensors.maxwell.reshape(shape))
        / volume
        / field_scale
    )
    wall_error, insulation = 0.0, 0.0
    for side in (0, -1):
        wall_metric = metric[:, :, side, :3, :3]
        basis = np.zeros_like(wall_metric)
        basis[..., 0, 0] = 1 / np.sqrt(-wall_metric[..., 0, 0])
        basis[..., 1:, 1:] = np.linalg.inv(np.linalg.cholesky(wall_metric[..., 1:, 1:]))
        normal = 1 / np.sqrt(inverse[:, :, side, 3, 3])
        extrinsic_curvature = -normal[..., None, None] * connection[:, :, side, 3, :3, :3]
        if side in wall_stress:
            extrinsic_curvature = (
                -extrinsic_curvature if side == 0 else extrinsic_curvature
            ) - wall_stress[side]
        proper = basis @ extrinsic_curvature @ basis.swapaxes(-1, -2)
        wall_error = max(wall_error, float(parameters.L * np.max(abs(proper))))
        flux = np.sum(inverse[:, :, side, 3, 1:] * potential[:, :, side, 1:], axis=-1)
        flux *= normal * inverse[:, :, side, 0, 0]
        insulation = max(
            insulation,
            float(
                np.max(parameters.L * np.sqrt(-wall_metric[..., 0, 0]) * abs(flux) / field_scale)
            ),
        )
    peak = np.unravel_index(np.argmax(norms), norms.shape)
    gauge_peak = np.unravel_index(np.argmax(deturck_norm), deturck_norm.shape)
    return dict(
        einstein_max=float(norms.max()),
        deturck_max=float(deturck_norm.max()),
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
    """Raise the order on every patch and refine the Fourier grid.

    :param grid: Modal equilibrium grid.
    :param increment: Polynomial order added to each patch.
    :returns: Grid with the same geometry and more collocation points.
    """
    return make_grid(
        tuple(n + increment for n in grid.radial.orders),
        grid.radial.breaks,
        tuple(n + increment for n in grid.transverse_orders),
        grid.transverse_breaks,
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

    :param report: Diagnostics on the original and enriched grids.
    :param equation: Bound on the field and boundary defects.
    :param gauge: Bound on the DeTurck norm.
    :returns: True when every required check is present, finite and within tolerance.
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
    """Evaluate the original field equations a few radial rows at a time.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :param radial_rows: Maximum number of radial rows per tensor batch.
    :returns: Largest bulk and wall defects with locations of the Einstein and gauge peaks.
    """
    grid, parameters = problem.grid, problem.parameters
    geometry = EquilibriumGeometry.from_problem(problem)
    # Keep the compiled row type fixed, without materializing any Newton residuals
    no_rows = np.empty((0, 0, 0, 0))
    patches = grid.radial.patches
    nx, ny = len(grid.x), len(grid.y)
    storage = allocate_derivative_panel(grid)
    stresses = {}
    if parameters.kw:
        from .wall_axion import wall_solutions

        stresses = {side: wall.covariant_stress for side, wall in wall_solutions(problem, fields)}
    report = {}
    for panel in patches:
        derivatives = differentiate_radial_patch(grid, fields.bulk, panel, storage)
        stop = min(panel.stop, len(grid.r) - 1)
        for first in range(panel.start, stop, radial_rows):
            last = min(stop, first + radial_rows)
            shape = (last - first, nx, ny)
            tensors = PhysicalTensors.allocate((last - first) * nx * ny)
            indices = np.arange(first - panel.start, last - panel.start)
            evaluate_equilibrium_panel(
                geometry, derivatives, None, panel.start, indices, np.arange(ny), no_rows, tensors
            )
            panel_defects = _physical_defects(
                grid,
                parameters,
                first,
                tensors,
                shape,
                {side: stress[first:last] for side, stress in stresses.items()},
            )
            if not report:
                report = panel_defects
            else:
                for key, value in panel_defects.items():
                    if key.endswith("_peak"):
                        continue
                    if not np.isfinite(value) or value > report[key]:
                        report[key] = value
                        peak = key.removesuffix("_max") + "_peak"
                        if peak in panel_defects:
                            report[peak] = panel_defects[peak]
            del tensors
    return report


def diagnose(problem, fields):
    """Check the bulk and horizon equations on the solve grid and between its nodes.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :returns: Bulk and horizon diagnostics on both grids and the combined physical decision.
    """
    report = dict(
        solved=physical_diagnostics(problem, fields, radial_rows=2),
        horizon=horizon_audit(problem, fields),
    )
    modes = fft.rfft(fields.bulk, axis=2)
    report["fourier_relative_tail"] = float(
        np.max(abs(modes[:, :, -2:])) / max(np.max(abs(modes)), 1e-30)
    )
    del modes
    grid = refined_grid(problem.grid, increment=3)
    values = Fields(transfer_fields(problem.grid, fields.bulk, grid))
    independent = BackgroundData(grid, problem.parameters, problem.reference)
    report["dense"] = physical_diagnostics(independent, values, radial_rows=2)
    report["dense_horizon"] = horizon_audit(independent, values)
    report["accepted_background"] = background_accepted(report)
    return report
