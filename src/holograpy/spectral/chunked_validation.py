"""Check every physical point while keeping only a few radial rows in memory."""

import gc
from types import SimpleNamespace

import numpy as np

from ._bulk import DisplacementBulk
from ._tensor_reference import BulkState
from .equilibrium import Fields
from .grid import transfer_fields
from .horizon import audit as horizon_audit
from .pointwise import evaluate_points
from .static_tensors import StaticTensors
from .validation import background_accepted, physical_diagnostics, refined_grid


def physical_diagnostics_chunked(problem, fields, *, radial_rows=4, profiles=False):
    """Find the largest orthonormal component of each residual, including the patch
    interfaces.

    We process radial_rows at a time, and profiles=True keeps the maxima for each patch.
    """
    if radial_rows < 1:
        raise ValueError("Use at least one radial row per tensor block")
    grid, p = problem.grid, problem.parameters
    operator = DisplacementBulk(grid, p, linearization=False, streaming=True)
    w = operator.differentiate_fields(fields.bulk)
    start, stop, _ = grid.interior.indices(len(grid.r))
    stresses = {}
    if p.kw:
        from .wall_axion import wall_solutions

        stresses = {j: wall.covariant_stress for j, wall in wall_solutions(problem, fields)}
    report = {}
    radial_error = np.zeros(len(grid.r)) if profiles else None
    transverse_error = np.zeros(len(grid.y)) if profiles else None
    for first in range(start, stop, radial_rows):
        last = min(stop, first + radial_rows)
        shape = (last - first, len(grid.x), len(grid.y))
        count = int(np.prod(shape))
        tensors = StaticTensors.workspace(count)
        metric = np.empty((count, 4, 4))
        derivative = np.empty((count, 4, 4, 4))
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
            derivative,
            potential,
            volume,
            operator.geometry,
            polynomial,
        )
        state = BulkState(
            metric.reshape(*shape, 4, 4),
            tensors.inverse.reshape(*shape, 4, 4),
            derivative.reshape(*shape, 4, 4, 4),
            tensors.connection.reshape(*shape, 4, 4, 4),
            tensors.deturck.reshape(*shape, 4),
            tensors.einstein.reshape(*shape, 4, 4),
            tensors.deturck_term.reshape(*shape, 4, 4),
            tensors.maxwell.reshape(shape),
            potential.reshape(*shape, 4, 4),
        )
        chunk = SimpleNamespace(
            parameters=p,
            grid=SimpleNamespace(r=grid.r[first:last], x=grid.x, y=grid.y),
            physical_state=lambda _, current=state: current,
            diagnostic_volume=volume.reshape(shape),
        )
        stress_rows = {j: a[first:last] for j, a in stresses.items()}
        row = physical_diagnostics(chunk, None, wall_stress=stress_rows)
        if profiles:
            # Compare defects across patches in a local orthonormal frame
            frame = np.zeros_like(state.metric)
            frame[..., 0, 0] = 1 / np.sqrt(-state.metric[..., 0, 0])
            frame[..., 1:, 1:] = np.linalg.inv(np.linalg.cholesky(state.metric[..., 1:, 1:]))
            proper = frame @ state.einstein @ frame.swapaxes(-1, -2)
            errors = p.L**2 * np.max(abs(proper), axis=(-2, -1))
            radial_error[first:last] = np.max(errors, axis=(1, 2))
            np.maximum(transverse_error, np.max(errors, axis=(0, 1)), out=transverse_error)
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
        del chunk, state, tensors, metric, derivative, potential, volume
    if profiles:
        report["radial_einstein"] = [
            float(np.max(radial_error[p.start - 1 : p.stop - 1]))
            for p in grid.channel.radial_patches
        ]
        report["transverse_einstein"] = [
            float(np.max(transverse_error[p])) for p in grid.channel.transverse_patches
        ]
    return report


def diagnose_chunked(problem, fields, *, dense=True, radial_rows=4, profiles=False):
    """Check the bulk and horizon equations a few radial rows at a time.

    With dense=True, we repeat the checks on a finer grid before deciding whether to accept
    the background, and profiles=True retains the residuals by patch on the solve grid.
    """
    report = dict(
        solved=physical_diagnostics_chunked(
            problem, fields, radial_rows=radial_rows, profiles=profiles
        ),
        horizon=horizon_audit(problem, fields),
    )
    modes = np.fft.rfft(fields.bulk, axis=2)
    report["fourier_relative_tail"] = float(
        np.max(abs(modes[:, :, -2:])) / max(np.max(abs(modes)), 1e-30)
    )
    del modes
    gc.collect()
    # Sampling the same fields between nodes tests what the collocation solve can miss
    if dense:
        grid = refined_grid(problem.grid, increment=3)
        values = Fields(transfer_fields(problem.grid, fields.bulk, grid))
        independent = SimpleNamespace(
            grid=grid, parameters=problem.parameters, reference=problem.reference
        )
        report["dense"] = physical_diagnostics_chunked(independent, values, radial_rows=radial_rows)
        report["dense_horizon"] = horizon_audit(independent, values)
    report["accepted_background"] = background_accepted(report)
    return report
