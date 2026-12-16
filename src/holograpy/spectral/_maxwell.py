"""Recover the neutral boundary current with a stream on (rho,x,y), rho=r².

The current (Psi_y,-Psi_x) is conserved by construction, so, once Psi is held constant on
each wall and zero boundary F_xy fixes the radial dual flux, the only remaining bulk
equation is the Bianchi identity.
"""

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.special import roots_legendre

from . import layout
from ._stencils import _stencil_indices, _stencil_weights
from .fourier import dense_inverse, projection, solve_modes, sparse_inverse
from .grid import PeriodicGrid
from .linalg import LinearResult, operator, right_gmres


class BoundaryCurrentResult(NamedTuple):
    """Boundary current and checks on the horizon, bulk and flux."""

    rho: np.ndarray
    x: np.ndarray
    y: np.ndarray
    stream: np.ndarray
    horizon_stream: np.ndarray
    horizon_current: np.ndarray
    boundary_current: np.ndarray
    cartesian_current: np.ndarray
    section_current: np.ndarray
    field_per_unit_current: float
    horizon_info: int
    bulk_info: int
    horizon_residual_norm: float
    horizon_residual_tolerance: float
    bulk_residual_norm: float
    bulk_residual_tolerance: float
    horizon_loop_variation: float
    horizon_loop_tolerance: float
    horizon_curl_norm: float
    horizon_curl_tolerance: float
    uv_flux_norm: float
    wall_error: float
    wall_leakage: float
    continuity_norm: float
    continuity_tolerance: float
    current_variation: float
    bulk_pde_norm: float
    converged: bool


class _NeutralHorizon(NamedTuple):
    """Driven stream and electric field checks, with the unit-current solve."""

    stream: np.ndarray
    correction: np.ndarray
    current: np.ndarray
    section_current: float
    field_per_unit_current: float
    loop_variation: float
    curl_norm: float
    curl_tolerance: float
    solve: LinearResult


class _NeutralBulk(NamedTuple):
    """Nonuniform stream, with residuals evaluated after adding the horizon data."""

    correction: np.ndarray
    residual_norm: float
    pde_norm: float
    tolerance: float
    info: int


def solve_neutral_boundary_current(
    problem,
    fields,
    *,
    radial_intervals=None,
    transverse_intervals=None,
    longitudinal_points=None,
    drive=1.0,
    rtol=1e-9,
    atol=1e-11,
    restart=160,
    maxiter=12,
):
    """Recover the boundary current from the neutral horizon stream.

    :param problem: Neutral equilibrium, including the channel map and couplings.
    :param fields: Modal coefficients of the equilibrium.
    :param radial_intervals: Number of Lobatto intervals in squared radius.
    :param transverse_intervals: Number of intervals across the full channel.
    :param longitudinal_points: Odd number of longitudinal grid points.
    :param drive: Mean longitudinal electric field over one period.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param restart: Krylov directions per GMRES cycle.
    :param maxiter: Maximum GMRES cycles per solve.
    :returns: Driven streams, currents and independent conservation checks.
    :raises ValueError: If the equilibrium has nonzero chemical potential.
    """
    if problem.parameters.mu != 0:
        raise ValueError("At finite density the current couples to the metric. Use driven_current")
    grid, bulk = _transport_geometry(
        problem, fields, radial_intervals, transverse_intervals, longitudinal_points
    )
    coefficients = _maxwell_coefficients(problem, grid, bulk)
    options = dict(rtol=rtol, atol=atol, restart=restart, maxiter=maxiter)
    horizon = _solve_neutral_horizon(problem, grid, bulk, coefficients, drive=drive, **options)
    response = BulkStreamProblem(grid, coefficients)
    solution = _solve_neutral_bulk(response, problem.reference, horizon, **options)
    return _evaluate_neutral_current(response, horizon, solution)


def _evaluate_neutral_current(response, horizon, solution):
    """Reconstruct the current and check charge conservation independently of GMRES.

    :param response: Maxwell operator defining the transport grid and dual flux.
    :param horizon: Driven solution fixing the stream jump at every radius.
    :param solution: Bulk solution with the linear transverse stream removed.
    :returns: Physical and mapped currents, including wall, flux and continuity errors.
    """
    grid = response.grid
    gradient = _transport_gradient(
        grid, solution.correction, linear_y=horizon.section_current / grid.width
    )
    _, stream_x, stream_y = gradient
    radial_flux = response.flux(gradient)[0]
    boundary_current, cartesian_current = _reconstruct_boundary_current(
        grid, stream_x[-1], stream_y[-1]
    )
    section_current = stream_y @ grid.integration_weights
    continuity = grid.Dx @ boundary_current[0] + boundary_current[1] @ grid.Dy.T
    current_variation = float(np.ptp(section_current))
    wall_error = float(np.max(abs(solution.correction[:, :, [0, -1]])))
    wall_leakage = float(np.max(abs(stream_x[:, :, [0, -1]])))
    uv_flux_norm = float(np.max(abs(radial_flux[-1])))
    continuity_norm = float(np.max(abs(continuity)))
    loop_tolerance = grid.width * horizon.curl_tolerance
    continuity_tolerance = solution.tolerance / min(grid.length, grid.width)
    converged = bool(
        horizon.solve.converged
        and solution.info == 0
        and solution.residual_norm <= solution.tolerance
        and uv_flux_norm <= solution.tolerance
        and wall_error <= solution.tolerance
        and wall_leakage <= continuity_tolerance * grid.width
        and solution.pde_norm <= solution.tolerance
        and horizon.loop_variation <= loop_tolerance
        and horizon.curl_norm <= horizon.curl_tolerance
        and continuity_norm <= continuity_tolerance
        and current_variation <= grid.width * solution.tolerance
    )
    linear_stream = (grid.y - grid.y[0]) / grid.width
    return BoundaryCurrentResult(
        rho=grid.rho,
        x=grid.x,
        y=grid.y,
        stream=solution.correction + horizon.section_current * linear_stream,
        horizon_stream=horizon.stream,
        horizon_current=horizon.current,
        boundary_current=boundary_current,
        cartesian_current=cartesian_current,
        section_current=section_current,
        field_per_unit_current=horizon.field_per_unit_current,
        horizon_info=int(not horizon.solve.converged),
        bulk_info=solution.info,
        horizon_residual_norm=horizon.solve.residual_norm,
        horizon_residual_tolerance=horizon.solve.tolerance,
        bulk_residual_norm=solution.residual_norm,
        bulk_residual_tolerance=solution.tolerance,
        horizon_loop_variation=horizon.loop_variation,
        horizon_loop_tolerance=loop_tolerance,
        horizon_curl_norm=horizon.curl_norm,
        horizon_curl_tolerance=horizon.curl_tolerance,
        uv_flux_norm=uv_flux_norm,
        wall_error=wall_error,
        wall_leakage=wall_leakage,
        continuity_norm=continuity_norm,
        continuity_tolerance=continuity_tolerance,
        current_variation=current_variation,
        bulk_pde_norm=solution.pde_norm,
        converged=converged,
    )


def _solve_neutral_horizon(
    problem, grid, bulk, coefficients, *, drive, rtol, atol, restart, maxiter
):
    """Solve at unit stream jump, then match the electric period to the drive.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param grid: Nodal transport grid in (rho, x, y).
    :param bulk: Equilibrium fields sampled on the transport grid.
    :param coefficients: Regular Maxwell coefficients on the same grid.
    :param drive: Mean longitudinal electric field.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param restart: Krylov directions per GMRES cycle.
    :param maxiter: Maximum GMRES cycles per solve.
    :returns: The driven horizon response, with the linear part kept separate
        so that the bulk solve can differentiate it analytically.
    """
    nx, ny = len(grid.x), len(grid.y)
    width_scale = grid.h[:, None]
    tilt = grid.dh[:, None] * grid.y[None, :] + bulk[layout.B, 0]
    tilt += grid.dcenter[:, None]
    anisotropy = (bulk[layout.LOG_X, 0] - bulk[layout.LOG_Y, 0]) / 2
    ratio, inverse_ratio = np.exp(anisotropy), np.exp(-anisotropy)
    yy_correction = (np.expm1(anisotropy) + inverse_ratio * tilt**2) / width_scale

    horizon = HorizonStreamProblem(grid, coefficients)
    # Split off the exact stream so its second derivative stays free of roundoff
    horizon_scale = problem.reference.zh / (3 - problem.reference.Q2)
    horizon_source = -horizon_scale * (grid.Dx @ (inverse_ratio * tilt)) / grid.width
    horizon_source += (
        horizon_scale / grid.width * ((yy_correction - yy_correction[:, ny // 2, None]) @ grid.Dy.T)
    )
    horizon_source[:, [0, -1]] = 0
    horizon_rhs = -horizon_source.ravel()
    horizon_inverse = _HorizonPreconditioner(grid, horizon_scale)
    horizon_result = right_gmres(
        operator(nx * ny, horizon.apply_into),
        horizon_rhs,
        operator(nx * ny, horizon_inverse.apply_into),
        restart=restart,
        cycles=maxiter,
        rtol=rtol,
        atol=atol,
    )
    horizon_correction = horizon_result.solution.reshape(nx, ny)
    horizon_unit = (grid.y - grid.y[0]) / grid.width + horizon_correction

    current_correction_x = horizon_correction @ grid.Dy.T
    current_unit = np.array((1 / grid.width + current_correction_x, -grid.Dx @ horizon_correction))
    # Differentiate the small correction before roundoff in the metric ratios can swamp it
    ex_correction = problem.parameters.gF2 * (
        yy_correction / grid.width
        + (ratio + inverse_ratio * tilt**2) * current_correction_x / width_scale
        + inverse_ratio * tilt * current_unit[1]
    )
    ex_unit = problem.parameters.gF2 / (width_scale * grid.width) + ex_correction
    ey_unit = (
        problem.parameters.gF2
        * inverse_ratio
        * (tilt * current_unit[0] + width_scale * current_unit[1])
    )
    field_per_unit_current = float(np.mean(ex_unit))
    section_current = drive / field_per_unit_current
    horizon_stream = section_current * horizon_unit
    horizon_current = section_current * current_unit
    horizon_loop_variation = float(np.ptp(np.mean(ex_unit, axis=0)) * abs(section_current))
    horizon_curl_norm = float(
        np.max(
            abs(grid.Dx @ ey_unit - (ex_correction - ex_correction[:, ny // 2, None]) @ grid.Dy.T)
        )
        * abs(section_current)
    )

    curl_tolerance = (
        (3 - problem.reference.Q2)
        / problem.reference.zh
        * problem.parameters.gF2
        * abs(section_current)
        * horizon_result.tolerance
    )
    return _NeutralHorizon(
        horizon_stream,
        section_current * horizon_correction,
        horizon_current,
        section_current,
        field_per_unit_current,
        horizon_loop_variation,
        horizon_curl_norm,
        curl_tolerance,
        horizon_result,
    )


def _solve_neutral_bulk(response, reference, horizon, *, rtol, atol, restart, maxiter):
    """Extend the nonuniform part of the horizon stream through the bulk.

    :param response: Maxwell operator on the transport grid.
    :param reference: Planar brane used to precondition the bulk solve.
    :param horizon: Driven horizon data, including the prescribed stream jump.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param restart: Krylov directions per GMRES cycle.
    :param maxiter: Maximum GMRES cycles per solve.
    :returns: Stream correction and residual norms, with the original tolerance.
    """
    grid = response.grid
    initial = np.broadcast_to(horizon.correction, response.shape)
    linear_y = horizon.section_current / grid.width
    bulk_rhs = -response.rows(initial, horizon.correction, linear_y=linear_y).ravel()
    preconditioner = _RNPreconditioner(grid, reference.zh, reference.Q2)
    matrix = operator(initial.size, response.apply_into)
    inverse = operator(initial.size, preconditioner.apply_into)
    bulk_result = right_gmres(
        matrix,
        bulk_rhs,
        inverse,
        restart=restart,
        cycles=maxiter,
        rtol=rtol,
        atol=atol,
    )
    bulk_info = 0 if bulk_result.converged else 1
    stream_correction = initial + bulk_result.solution.reshape(initial.shape)
    bulk_tolerance = bulk_result.tolerance
    bulk_residual = response.rows(stream_correction, horizon.correction, linear_y=linear_y)
    bulk_residual_norm = float(np.linalg.norm(bulk_residual))
    for _ in range(2):
        if bulk_residual_norm <= bulk_tolerance:
            break
        previous_norm = bulk_residual_norm
        corrected = right_gmres(
            matrix,
            -bulk_residual.ravel(),
            inverse,
            restart=restart,
            cycles=maxiter,
            rtol=rtol / 10,
            atol=atol / 10,
        )
        stream_correction += corrected.solution.reshape(initial.shape)
        bulk_info = 0 if corrected.converged else 1
        bulk_residual = response.rows(stream_correction, horizon.correction, linear_y=linear_y)
        bulk_residual_norm = float(np.linalg.norm(bulk_residual))
        if bulk_residual_norm >= previous_norm:
            break
    interior_norm = float(np.max(abs(bulk_residual[1:-1, :, 1:-1])))
    return _NeutralBulk(
        stream_correction, bulk_residual_norm, interior_norm, bulk_tolerance, bulk_info
    )


class _MaxwellCoefficients(NamedTuple):
    A: np.ndarray
    Bx: np.ndarray
    By: np.ndarray
    Cxx: np.ndarray
    Cxy: np.ndarray
    Cyy: np.ndarray


def _transport_geometry(
    problem,
    fields,
    radial_intervals,
    transverse_intervals,
    longitudinal_points,
    *,
    target_grid=None,
):
    """Sample the modal equilibrium on a nodal transport grid.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :param radial_intervals: Number of Lobatto intervals in squared radius.
    :param transverse_intervals: Number of intervals across the full channel.
    :param longitudinal_points: Odd number of longitudinal grid points.
    :param target_grid: Optional sampling points, with radial positions in rho.
    :returns: The grid with the boundary map and the interpolated fields.
    :raises ValueError: If the interpolated channel closes on the transport grid.
    """
    source = problem.grid
    target = target_grid
    if target is None:
        nr = radial_intervals
        ny = transverse_intervals
        nx = longitudinal_points
        if nr is None:
            nr = max(24, max(source.radial.orders))
        if ny is None:
            ny = max(24, 2 * max(source.transverse.orders))
        if nx is None:
            nx = len(source.x)
        target = PeriodicGrid.periodic(nr, nx, ny, source.length, source.width)
    # Older horizon quadratures supply their squared radii under the name r
    rho = target.rho if hasattr(target, "rho") else target.r
    projector = projection(
        target.x, source.x, source.length, min(len(source.x), len(target.x)) // 2
    )
    target.center = projector @ source.center
    displacement = projector @ (source.h - 1)
    target.h = 1 + displacement
    if target_grid is None and np.any(target.h <= 0):
        raise ValueError("h(x) must return positive values on the periodic grid")
    target.dh = target.Dx @ displacement
    target.dcenter = target.Dx @ target.center
    # Interpolate within each patch to avoid crossing duplicate nodes
    radial_interpolation = source.radial.interpolate(rho)
    target_eta = abs(target.logical_y) if source.half else target.logical_y
    transverse_interpolation = source.transverse.interpolate(target_eta)
    radial = radial_interpolation @ fields.bulk.reshape(layout.FIELD_COUNT, len(source.r), -1)
    longitudinal = projector @ radial.reshape(
        layout.FIELD_COUNT, len(rho), len(source.x), len(source.y)
    )
    transverse = longitudinal @ transverse_interpolation.T
    if source.half:
        transverse[layout.REFLECTION_ODD_FIELDS, ...] *= np.sign(target.logical_y)[
            None, None, None, :
        ]
    if source.warp_roughness:
        from .warped import wall_profile_jets

        geometry = wall_profile_jets(source, problem.reference.zh, radius=np.sqrt(rho), x=target.x)
        width, width_x, width_r_over_r, _, center_x, center_r_over_r = geometry[..., 0]
        # Express the one-form dY+B dx+rF dr using the boundary map at every depth
        ratio = (target.h / width)[..., None]
        transverse[layout.LOG_Y] += 2 * np.log(width / target.h)[..., None]
        transverse[layout.F] = ratio * (
            transverse[layout.F] + center_r_over_r[..., None] + width_r_over_r[..., None] * target.y
        )
        transverse[layout.B] = ratio * (
            transverse[layout.B] + center_x[..., None] + width_x[..., None] * target.y
        )
        transverse[layout.B] -= target.dcenter[:, None] + target.dh[:, None] * target.y
    return target, np.ascontiguousarray(transverse)


def _horizon_charge_flux(problem, grid, bulk):
    """Return the radial electric flux density in the mapped horizon coordinates.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param grid: Nodal transport grid in (rho, x, y).
    :param bulk: Equilibrium fields sampled on the transport grid.
    :returns: Electric charge per coordinate area at each horizon point.
    """
    parameters = problem.parameters
    log_z, log_x, log_y, log_v = (
        bulk[index, 0] for index in (layout.LOG_Z, layout.LOG_X, layout.LOG_Y, layout.LOG_V)
    )
    reference_density = parameters.mu / (parameters.gF2 * problem.reference.zh)
    return reference_density * grid.h[:, None] * np.exp((log_x + log_y) / 2 + log_v - log_z)


def _mean_charge_density(problem, fields):
    """Integrate the horizon flux separately on each transverse patch.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :returns: Total charge divided by the projected channel area.
    """
    if problem.parameters.mu == 0:
        return 0.0

    grid = problem.grid
    edges = np.asarray(grid.transverse.breaks) * (grid.width / 2)
    midpoints = (edges[:-1] + edges[1:]) / 2
    half_widths = np.diff(edges)[:, None] / 2
    nodes, weights = roots_legendre(16)
    y = (midpoints[:, None] + half_widths * nodes).ravel()
    quadrature = (half_widths * weights).ravel()
    sample = SimpleNamespace(
        x=grid.x, Dx=grid.Dx, rho=np.array([0.0]), y=y, logical_y=2 * y / grid.width
    )
    horizon, bulk = _transport_geometry(problem, fields, 1, 1, len(grid.x), target_grid=sample)
    flux = _horizon_charge_flux(problem, horizon, bulk)
    reflection_factor = 2 if grid.half else 1
    return float((flux.mean(axis=0) @ quadrature) * reflection_factor / grid.width)


def _maxwell_coefficients(problem, grid, bulk):
    """Form the regular coefficients of the spatial Maxwell operator.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param grid: Nodal transport grid in (rho, x, y).
    :param bulk: Equilibrium fields sampled on the transport grid.
    :returns: Radial, mixed and tangential entries of the flux map.
    """
    # The four-dimensional Maxwell conformal factor cancels in K=√gamma gamma^-1/N
    # A=2r Krr, B_i=Kri, C_ij=r Kij/2 stay finite in rho at the horizon
    rho = grid.rho[:, None, None]
    zh = problem.reference.zh
    fhat = problem.reference.fhat(np.sqrt(rho))
    theta, log_Z, log_X, log_Y, U, F, B = bulk[: layout.METRIC_COUNT]
    X, Y, Z = np.exp(log_X), np.exp(log_Y), np.exp(log_Z)
    width_scale = grid.h[None, :, None]
    tilt = grid.dh[None, :, None] * grid.y[None, None, :] + B
    tilt += grid.dcenter[None, :, None]
    radial_metric = 4 * zh**2 * Z / fhat
    volume_weight = 2 * zh * width_scale * np.sqrt(X * Y) / (fhat * np.exp(rho * theta / 2))
    A = 2 * volume_weight / radial_metric
    Bx = -volume_weight * U / radial_metric
    By = volume_weight * (tilt * U - F) / (radial_metric * width_scale)
    Cxx = volume_weight / 2 * (1 / X + rho * U**2 / radial_metric)
    Cxy = (
        volume_weight
        / 2
        * (-tilt / (width_scale * X) - rho * U * (tilt * U - F) / (radial_metric * width_scale))
    )
    Cyy = (
        volume_weight
        / 2
        * (
            1 / (width_scale**2 * Y)
            + tilt**2 / (width_scale**2 * X)
            + rho * (tilt * U - F) ** 2 / (radial_metric * width_scale**2)
        )
    )
    return _MaxwellCoefficients(A, Bx, By, Cxx, Cxy, Cyy)


def _transport_gradient(grid, values, *, linear_y=0.0):
    """Differentiate the varying part of a stream on the nodal grid.

    :param grid: Transport grid in (rho, x, y).
    :param values: Stream with its linear transverse part removed.
    :param linear_y: Constant transverse slope to restore after differentiation.
    :returns: The three partial derivatives in (rho, x, y) order.
    """
    return (
        (grid.D_rho @ values.reshape(len(grid.rho), -1)).reshape(values.shape),
        grid.Dx @ values,
        values @ grid.Dy.T + linear_y,
    )


def _reconstruct_boundary_current(grid, stream_x, stream_y):
    """Push the conserved density (psi_y, -psi_x) forward to Cartesian space.

    :param grid: Transport grid carrying the boundary width and centerline.
    :param stream_x: Longitudinal derivative at the AdS boundary.
    :param stream_y: Transverse derivative, including the imposed slope.
    :returns: Mapped and Cartesian components, preserving any leading stream axis.
    """
    tilt = grid.dcenter[:, None] + grid.dh[:, None] * grid.y
    current_x = stream_y / grid.h[:, None]
    return np.stack((stream_y, -stream_x), axis=-3), np.stack(
        (current_x, -stream_x + tilt * current_x), axis=-3
    )


class BulkStreamProblem:
    """Maxwell stream on the fixed geometry, also used for the charged twist flux."""

    def __init__(self, grid, coefficients):
        """Assemble the flux map with the horizon powers of rho included."""
        self.grid = grid
        self.shape = coefficients.A.shape
        self.rho = rho = grid.rho[:, None, None]
        self.coefficients = (
            (coefficients.A, coefficients.Bx, coefficients.By),
            (rho * coefficients.Bx, coefficients.Cxx, coefficients.Cxy),
            (rho * coefficients.By, coefficients.Cxy, coefficients.Cyy),
        )

    def flux(self, gradient):
        """Apply the regularized spatial Hodge star to a one-form.

        :param gradient: Covariant components in (rho, x, y) order.
        :returns: Radial and tangential flux components in (rho, x, y) order.
        """
        gradient_rho, gradient_x, gradient_y = gradient
        return tuple(
            weight_rho * gradient_rho + weight_x * gradient_x + weight_y * gradient_y
            for weight_rho, weight_x, weight_y in self.coefficients
        )

    def scaled_divergence(self, flux):
        """Remove constant offsets before differentiating a nearly uniform flux.

        :param flux: Radial, longitudinal and transverse fluxes.
        :returns: Divergence with the radial derivative weighted by rho.
        """
        grid = self.grid
        radial_flux, flux_x, flux_y = flux
        flux_derivative_rho = grid.D_rho @ (radial_flux - radial_flux[:1]).reshape(
            len(grid.rho), -1
        )
        midplane = len(grid.y) // 2
        return (
            self.rho * flux_derivative_rho.reshape(self.shape)
            + grid.Dx @ (flux_x - flux_x[:, :1])
            + (flux_y - flux_y[..., midplane, None]) @ grid.Dy.T
        )

    def rows(self, stream, horizon=0.0, *, linear_y=0.0):
        """Impose the horizon stream, zero AdS magnetic field and fixed wall values.

        :param stream: Sampled stream without its uniform transverse slope.
        :param horizon: Prescribed horizon trace of the nonuniform part.
        :param linear_y: Uniform slope carrying the imposed section current.
        :returns: Bulk divergence with the boundary conditions replacing the exterior rows.
        """
        flux = self.flux(_transport_gradient(self.grid, stream, linear_y=linear_y))
        rows = self.scaled_divergence(flux)
        rows[0] = stream[0] - horizon
        rows[-1] = flux[0][-1]
        rows[..., [0, -1]] = stream[..., [0, -1]]
        return rows

    def apply_into(self, values, out):
        """Write the bulk Maxwell rows for a trial stream with homogeneous boundary data."""
        out[:] = self.rows(values.reshape(self.shape)).ravel()


class HorizonStreamProblem:
    """At rho=0 only the transverse block of the Maxwell divergence survives."""

    def __init__(self, grid, coefficients):
        """Select the horizon block of the Maxwell operator."""
        self.grid, self.coefficients = grid, coefficients

    def apply_into(self, values, out):
        """Write the horizon divergence and fixed wall rows for a trial stream."""
        grid, coefficients = self.grid, self.coefficients
        stream = values.reshape(len(grid.x), len(grid.y))
        stream_x, stream_y = grid.Dx @ stream, stream @ grid.Dy.T
        flux_x = coefficients.Cxx[0] * stream_x + coefficients.Cxy[0] * stream_y
        flux_y = coefficients.Cxy[0] * stream_x + coefficients.Cyy[0] * stream_y
        rows = out.reshape(stream.shape)
        rows[:] = grid.Dx @ flux_x + flux_y @ grid.Dy.T
        rows[:, [0, -1]] = stream[:, [0, -1]]


class _HorizonPreconditioner:
    """Invert the RN horizon Laplacian by mode with fixed wall values."""

    def __init__(self, grid, scale):
        """Factor the planar horizon Laplacian at every longitudinal frequency."""
        self.shape = (len(grid.x), len(grid.y))
        ny = len(grid.y)
        self.inverses = []
        for mode in range(len(grid.x) // 2 + 1):
            wave = 2 * np.pi * mode / grid.length
            matrix = scale * (grid.Dy @ grid.Dy - wave**2 * np.eye(ny))
            matrix[[0, -1]] = 0
            matrix[0, 0] = matrix[-1, -1] = 1
            self.inverses.append(dense_inverse(matrix))

    def apply_into(self, values, out):
        """Write the horizon correction from the Fourier strip solves."""
        out[:] = solve_modes(values.reshape(self.shape), 0, self.inverses).ravel()


class _RNPreconditioner:
    """Invert a finite-difference RN approximation for each Fourier mode."""

    def __init__(self, grid, zh, Q2):
        """Factor the sparse planar approximation for all Fourier modes.

        :param grid: Nodal transport grid in (rho, x, y).
        :param zh: Horizon depth of the reference brane.
        :param Q2: Squared dimensionless charge of the reference brane.
        """
        nrho, nx, ny = len(grid.rho), len(grid.x), len(grid.y)
        self.shape = (nrho, nx, ny)
        rho = grid.rho
        s = 1 - rho
        fhat = 1 + s + s**2 - Q2 * s**3
        radial = diags(rho / zh) @ _finite_difference_matrix(rho, 2)
        transverse = _finite_difference_matrix(grid.y, 2)
        interior = np.ones((nrho, ny))
        interior[[0, -1]] = 0
        interior[:, [0, -1]] = 0
        active = diags(interior.ravel())
        weight = diags((interior * (zh / fhat[:, None])).ravel())
        # The wall values take precedence at the two corners of the AdS boundary
        boundary_rows = np.zeros_like(interior)
        boundary_rows[-1, 1:-1] = 1
        boundary = diags(boundary_rows.ravel()) @ kron(
            _finite_difference_matrix(rho, 1) / zh, eye(ny)
        )
        boundary += diags((1 - interior - boundary_rows).ravel())
        base = boundary + active @ kron(radial, eye(ny)) + weight @ kron(eye(nrho), transverse)
        waves = 2 * np.pi * np.arange(nx // 2 + 1) / grid.length
        self.inverses = [sparse_inverse(base - k**2 * weight) for k in waves]

    def apply_into(self, values, out):
        """Write the bulk correction from the planar inverse in Fourier space."""
        out[:] = solve_modes(values.reshape(self.shape), 1, self.inverses).ravel()


def _finite_difference_matrix(nodes, order):
    """Approximate a derivative on a nonuniform axis.

    :param nodes: Ordered coordinates of the collocation nodes.
    :param order: Derivative order.
    :returns: Sparse differentiation matrix with one local stencil per row.
    """
    rows = np.zeros((len(nodes), len(nodes)))
    for i, point in enumerate(nodes):
        indices = _stencil_indices(len(nodes), i, count=5)
        rows[i, indices] = _stencil_weights(nodes[indices], point, order)
    return csr_matrix(rows)
