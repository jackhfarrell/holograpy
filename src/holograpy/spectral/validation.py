"""Check the original equations independently of the rows used in Newton."""

import numpy as np

from .equilibrium import ChannelProblem, Fields
from .grid import make_grid, transfer_fields
from .horizon import audit as horizon_audit


def physical_diagnostics(problem, fields, *, wall_stress=None):
    """Measure the largest component of each defect in an orthonormal frame, so that
    components of opposite sign cannot cancel.

    If wall_stress is omitted, we compute the scalar stress on each wall from the fields.
    """
    state, p = problem.physical_state(fields), problem.parameters
    g, E = state.metric, state.einstein
    frame = np.zeros_like(g)
    frame[..., 0, 0] = 1 / np.sqrt(-g[..., 0, 0])
    frame[..., 1:, 1:] = np.linalg.inv(np.linalg.cholesky(g[..., 1:, 1:]))
    original = frame @ E @ frame.swapaxes(-1, -2)
    norms = p.L**2 * np.max(abs(original), axis=(-2, -1))
    xi = p.L * np.sqrt(
        np.maximum(0, np.einsum("...a,...ab,...b->...", state.deturck, g, state.deturck))
    )
    volume = problem.diagnostic_volume
    field_scale = max(abs(p.mu), p.T)
    maxwell = p.L**2 * np.sqrt(-g[..., 0, 0]) * abs(state.maxwell) / volume / field_scale
    wall_error, insulation = 0.0, 0.0
    if wall_stress is None and p.kw:
        from .wall_axion import wall_solutions

        wall_stress = {j: wall.covariant_stress[:-1] for j, wall in wall_solutions(problem, fields)}
    for j in (0, -1):
        h = g[:, :, j, :3, :3]
        basis = np.zeros_like(h)
        basis[..., 0, 0] = 1 / np.sqrt(-h[..., 0, 0])
        basis[..., 1:, 1:] = np.linalg.inv(np.linalg.cholesky(h[..., 1:, 1:]))
        normal = 1 / np.sqrt(state.inverse[:, :, j, 3, 3])
        K = -normal[..., None, None] * state.connection[:, :, j, 3, :3, :3]
        if wall_stress is not None and j in wall_stress:
            K = (-K if j == 0 else K) - wall_stress[j]
        proper = basis @ K @ basis.swapaxes(-1, -2)
        wall_error = max(wall_error, float(p.L * np.max(abs(proper))))
        flux = np.sum(
            state.inverse[:, :, j, 3, 1:] * state.potential_first[:, :, j, 1:, 0], axis=-1
        )
        flux *= normal * state.inverse[:, :, j, 0, 0]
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
            float(problem.grid.r[peak[0]]),
            float(problem.grid.x[peak[1]]),
            float(problem.grid.y[peak[2]]),
        ],
        deturck_peak=[
            float(problem.grid.r[gauge_peak[0]]),
            float(problem.grid.x[gauge_peak[1]]),
            float(problem.grid.y[gauge_peak[2]]),
        ],
    )


def refined_grid(grid, *, increment=4, longitudinal=True, bisect=False):
    """Raise the polynomial order on every patch without changing the walls.

    By default, we also refine in x, and bisect splits the patches near the corners as well.
    """
    c = grid.channel
    ro, rb = list(c.radial_intervals), list(c.radial_breaks)
    transverse = grid.full_channel
    yo, yb = list(transverse.transverse_intervals), list(transverse.transverse_breaks)
    if bisect:
        middle = rb[-1] - (rb[-1] - rb[-2]) / 10
        rb.insert(-1, middle)
        ro.append(ro[-1])
        for side in (len(yb) - 2, 0):
            middle = (
                yb[side] + (yb[side + 1] - yb[side]) / 10
                if side == 0
                else yb[side + 1] - (yb[side + 1] - yb[side]) / 10
            )
            yb.insert(side + 1, middle)
            yo.insert(side + 1, yo[side])
        ro[0] += 8
        for k in range(len(yo)):
            if yb[k] <= 0 <= yb[k + 1]:
                yo[k] += 4
    ro = tuple(n + increment for n in ro)
    yo = tuple(n + increment for n in yo)
    return make_grid(
        ro,
        tuple(rb),
        yo,
        tuple(yb),
        2 * len(grid.x) - 1 if longitudinal else len(grid.x),
        length=grid.length,
        width=grid.width,
        half=grid.half,
        width_cosines=getattr(grid, "width_cosines", ()),
        width_sines=getattr(grid, "width_sines", ()),
        warp_roughness=getattr(grid, "warp_roughness", False),
        center_cosines=getattr(grid, "center_cosines", ()),
        center_sines=getattr(grid, "center_sines", ()),
    )


def diagnose(problem, fields, *, dense=True):
    """Check the original equations in the bulk and at the regular horizon.
    With dense=True, we interpolate the same fields onto a finer grid and
    repeat both checks there without solving again.
    """
    report = dict(
        solved=physical_diagnostics(problem, fields), horizon=horizon_audit(problem, fields)
    )
    modes = np.fft.rfft(fields.bulk, axis=2)
    report["fourier_relative_tail"] = float(
        np.max(abs(modes[:, :, -2:])) / max(float(np.max(abs(modes))), 1e-30)
    )
    if dense:
        independent = refined_grid(problem.grid, increment=3)
        coefficients = transfer_fields(problem.grid, fields.bulk, independent)
        dense_problem = ChannelProblem(independent, problem.parameters, linearization=False)
        report["dense"] = physical_diagnostics(dense_problem, Fields(coefficients))
        report["dense_horizon"] = horizon_audit(dense_problem, Fields(coefficients))
    report["accepted_background"] = background_accepted(report)
    return report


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
