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

from ._periodic import _periodic_projection
from ._stencils import _stencil_indices, _stencil_weights
from .fourier import dense_inverse, solve_modes, sparse_inverse
from .grid import PeriodicGrid
from .linalg import operator, right_gmres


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
    """Solve the neutral Maxwell equations for the boundary current at applied field
    E_x=drive.

    The section current is the integral across the width at each radial and longitudinal
    point, and each GMRES cycle uses up to restart directions. The caller checks the
    equilibrium background separately.
    """
    if problem.parameters.mu != 0:
        raise ValueError("At finite density the current couples to the metric. Use driven_current")
    grid, bulk = _transport_geometry(
        problem, fields, radial_intervals, transverse_intervals, longitudinal_points
    )
    coeff = _coefficients(problem, grid, bulk)
    nrho, nx, ny = coeff.A.shape
    h = grid.h[:, None]
    tilt = grid.dh[:, None] * grid.y[None, :] + bulk[6, 0]
    tilt += grid.dcenter[:, None]
    anisotropy = (bulk[2, 0] - bulk[3, 0]) / 2
    ratio, inverse_ratio = np.exp(anisotropy), np.exp(-anisotropy)
    yy_correction = (np.expm1(anisotropy) + inverse_ratio * tilt**2) / h

    horizon = HorizonStreamProblem(grid, coeff)
    linear_stream = np.broadcast_to((grid.y - grid.y[0]) / grid.width, (nx, ny)).copy()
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
    horizon_info = 0 if horizon_result.converged else 1
    horizon_correction = horizon_result.solution.reshape(nx, ny)
    horizon_unit = linear_stream + horizon_correction
    horizon_residual_norm = horizon_result.residual_norm
    horizon_tolerance = horizon_result.tolerance

    current_correction_x = horizon_correction @ grid.Dy.T
    current_unit = np.array((1 / grid.width + current_correction_x, -grid.Dx @ horizon_correction))
    # Differentiate the small correction before roundoff in the metric ratios can swamp it
    ex_correction = problem.parameters.gF2 * (
        yy_correction / grid.width
        + (ratio + inverse_ratio * tilt**2) * current_correction_x / h
        + inverse_ratio * tilt * current_unit[1]
    )
    ex_unit = problem.parameters.gF2 / (h * grid.width) + ex_correction
    ey_unit = (
        problem.parameters.gF2 * inverse_ratio * (tilt * current_unit[0] + h * current_unit[1])
    )
    field_per_unit_current = float(np.mean(ex_unit))
    scale = drive / field_per_unit_current
    horizon_stream = scale * horizon_unit
    horizon_current = scale * current_unit
    horizon_loop_variation = float(np.ptp(np.mean(ex_unit, axis=0)) * abs(scale))
    horizon_curl_norm = float(
        np.max(
            abs(grid.Dx @ ey_unit - (ex_correction - ex_correction[:, ny // 2, None]) @ grid.Dy.T)
        )
        * abs(scale)
    )

    horizon_correction = scale * horizon_correction
    initial = np.broadcast_to(horizon_correction[None], (nrho, nx, ny)).copy()
    linear_y = scale / grid.width
    response = BulkStreamProblem(grid, coeff)
    bulk_rhs = -response.rows(initial, horizon_correction, 0.0, linear_y=linear_y).ravel()
    preconditioner = _RNPreconditioner(grid, problem.reference.zh, problem.reference.Q2)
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
    bulk_residual = response.rows(
        stream_correction, horizon_correction, 0.0, linear_y=linear_y
    ).copy()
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
        np.copyto(
            bulk_residual,
            response.rows(stream_correction, horizon_correction, 0.0, linear_y=linear_y),
        )
        bulk_residual_norm = float(np.linalg.norm(bulk_residual))
        if bulk_residual_norm >= previous_norm:
            break
    pr, px, py = _gradients(grid, stream_correction, linear_y=linear_y)
    qr = coeff.A * pr + coeff.Bx * px + coeff.By * py
    boundary_current = np.array((py[-1], -px[-1]))
    h, dh, y = grid.h[:, None], grid.dh[:, None], grid.y[None, :]
    cartesian_current = np.array(
        (
            boundary_current[0] / h,
            ((dh * y + grid.dcenter[:, None]) * boundary_current[0] + h * boundary_current[1]) / h,
        )
    )
    section_current = py @ grid.integration_weights
    continuity = grid.Dx @ boundary_current[0] + boundary_current[1] @ grid.Dy.T
    current_variation = float(np.ptp(section_current))
    wall_error = float(np.max(abs(stream_correction[:, :, [0, -1]])))
    wall_leakage = float(np.max(abs(px[:, :, [0, -1]])))
    uv_flux_norm = float(np.max(abs(qr[-1])))
    continuity_norm = float(np.max(abs(continuity)))
    bulk_pde = _bulk_equation(grid, coeff, stream_correction, linear_y=linear_y)
    bulk_pde_norm = float(np.max(abs(bulk_pde[1:-1, :, 1:-1])))
    curl_tolerance = (
        (3 - problem.reference.Q2)
        / problem.reference.zh
        * problem.parameters.gF2
        * abs(scale)
        * horizon_tolerance
    )
    loop_tolerance = grid.width * curl_tolerance
    continuity_tolerance = bulk_tolerance / min(grid.length, grid.width)
    converged = bool(
        horizon_info == 0
        and bulk_info == 0
        and horizon_residual_norm <= horizon_tolerance
        and bulk_residual_norm <= bulk_tolerance
        and uv_flux_norm <= bulk_tolerance
        and wall_error <= bulk_tolerance
        and wall_leakage <= continuity_tolerance * grid.width
        and bulk_pde_norm <= bulk_tolerance
        and horizon_loop_variation <= loop_tolerance
        and horizon_curl_norm <= curl_tolerance
        and continuity_norm <= continuity_tolerance
        and current_variation <= grid.width * bulk_tolerance
    )
    return BoundaryCurrentResult(
        grid.r,
        grid.x,
        grid.y,
        stream_correction + scale * linear_stream[None],
        horizon_stream,
        horizon_current,
        boundary_current,
        cartesian_current,
        section_current,
        field_per_unit_current,
        horizon_info,
        bulk_info,
        horizon_residual_norm,
        horizon_tolerance,
        bulk_residual_norm,
        bulk_tolerance,
        horizon_loop_variation,
        loop_tolerance,
        horizon_curl_norm,
        curl_tolerance,
        uv_flux_norm,
        wall_error,
        wall_leakage,
        continuity_norm,
        continuity_tolerance,
        current_variation,
        bulk_pde_norm,
        converged,
    )


class _Coefficients(NamedTuple):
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
    source = problem.grid
    target = target_grid
    if target is None:
        nr = radial_intervals
        ny = transverse_intervals
        nx = longitudinal_points
        if nr is None:
            nr = max(24, max(source.channel.radial_intervals))
        if ny is None:
            ny = max(24, 2 * max(source.channel.transverse_intervals))
        if nx is None:
            nx = len(source.x)
        target = PeriodicGrid.periodic(nr, nx, ny, source.length, source.width)
    projector = _periodic_projection(
        target.x, source.x, source.length, min(len(source.x), len(target.x)) // 2
    )
    target.center = projector @ source.center
    target.h = projector @ source.h
    if target_grid is None and np.any(target.h <= 0):
        raise ValueError("h(x) must return positive values on the periodic grid")
    target.dh = target.Dx @ target.h
    target.dcenter = target.Dx @ target.center
    # Evaluate each patch on its own to avoid interpolating across duplicate nodes
    channel = source.channel
    R = np.zeros((len(target.r), len(source.r)))
    rho = target.r
    rb = channel.radial_breaks
    ids = np.searchsorted(rb[1:-1], rho, side="right")
    for domain, (patch, lo, hi) in enumerate(zip(channel.radial_patches, rb[:-1], rb[1:])):
        selected = np.flatnonzero(ids == domain)
        basis = np.polynomial.chebyshev.chebvander(
            2 * (rho[selected] - lo) / (hi - lo) - 1, patch.stop - patch.start - 1
        )
        R[np.ix_(selected, np.arange(patch.start - 1, patch.stop - 1))] = basis
    Y = np.zeros((len(target.y), len(source.y)))
    yb = channel.transverse_breaks
    target_eta = abs(target.logical_y) if source.half else target.logical_y
    ids = np.searchsorted(yb[1:-1], target_eta, side="right")
    for domain, (patch, lo, hi) in enumerate(zip(channel.transverse_patches, yb[:-1], yb[1:])):
        selected = np.flatnonzero(ids == domain)
        basis = np.polynomial.chebyshev.chebvander(
            2 * (target_eta[selected] - lo) / (hi - lo) - 1,
            patch.stop - patch.start - 1,
        )
        Y[np.ix_(selected, np.arange(patch.start, patch.stop))] = basis
    radial = R @ fields.bulk.reshape(8, len(source.r), -1)
    longitudinal = projector @ radial.reshape(8, len(target.r), len(source.x), len(source.y))
    transverse = longitudinal @ Y.T
    if source.half:
        transverse[[5, 6]] *= np.sign(target.logical_y)[None, None, None, :]
    if source.warp_roughness:
        from .warped import height_jets

        geometry = height_jets(source, problem.reference.zh, radius=np.sqrt(target.r), x=target.x)
        H, Hx, P = geometry[0, :, :, 0], geometry[1, :, :, 0], geometry[2, :, :, 0]
        ratio = target.h[None, :] / H
        transverse[3] += 2 * np.log(H / target.h[None, :])[:, :, None]
        transverse[5] = ratio[:, :, None] * (transverse[5] + P[:, :, None] * target.y)
        transverse[6] = (
            ratio[:, :, None] * (transverse[6] + Hx[:, :, None] * target.y)
            - target.dh[None, :, None] * target.y
        )
        if len(geometry) > 3:
            transverse[5] += ratio[:, :, None] * geometry[4, :, :, 0, None]
            transverse[6] += ratio[:, :, None] * geometry[3, :, :, 0, None]
            transverse[6] -= target.dcenter[None, :, None]
    return target, np.ascontiguousarray(transverse)


def _horizon_charge_flux(problem, grid, bulk):
    """Return the radial electric flux density in the mapped horizon coordinates."""
    p = problem.parameters
    log_z, log_x, log_y, log_v = (bulk[index, 0] for index in (1, 2, 3, 7))
    rho_ref = p.mu / (p.gF2 * problem.reference.zh)
    return rho_ref * grid.h[:, None] * np.exp((log_x + log_y) / 2 + log_v - log_z)


def _mean_charge_density(problem, fields):
    if problem.parameters.mu == 0:
        return 0.0

    grid = problem.grid
    edges = np.asarray(grid.channel.transverse_breaks) * (grid.width / 2)
    midpoints = (edges[:-1] + edges[1:]) / 2
    half_widths = np.diff(edges)[:, None] / 2
    nodes, weights = roots_legendre(16)
    y = (midpoints[:, None] + half_widths * nodes).ravel()
    quadrature = (half_widths * weights).ravel()
    sample = SimpleNamespace(
        x=grid.x, Dx=grid.Dx, r=np.array([0.0]), y=y, logical_y=2 * y / grid.width
    )
    horizon, bulk = _transport_geometry(problem, fields, 1, 1, len(grid.x), target_grid=sample)
    flux = _horizon_charge_flux(problem, horizon, bulk)
    reflection_factor = 2 if grid.half else 1
    return float((flux.mean(axis=0) @ quadrature) * reflection_factor / grid.width)


def _coefficients(problem, grid, bulk):
    # The four-dimensional Maxwell conformal factor cancels in K=√gamma gamma^-1/N
    # A=2r Krr, B_i=Kri, C_ij=r Kij/2 stay finite in rho at the horizon
    rho = grid.r[:, None, None]
    zh = problem.reference.zh
    s = 1 - rho
    Q2 = problem.reference.Q2
    fhat = 1 + s + s**2 - Q2 * s**3
    theta, lZ, lX, lY, U, F, B = bulk[:7]
    X, Y, Z = np.exp(lX), np.exp(lY), np.exp(lZ)
    h = grid.h[None, :, None]
    c = grid.dh[None, :, None] * grid.y[None, None, :] + B
    c += getattr(grid, "dcenter", np.zeros(len(grid.x)))[None, :, None]
    a = 4 * zh**2 * Z / fhat
    D = 2 * zh * h * np.sqrt(X * Y) / (fhat * np.exp(rho * theta / 2))
    A = 2 * D / a
    Bx = -D * U / a
    By = D * (c * U - F) / (a * h)
    Cxx = D / 2 * (1 / X + rho * U**2 / a)
    Cxy = D / 2 * (-c / (h * X) - rho * U * (c * U - F) / (a * h))
    Cyy = D / 2 * (1 / (h**2 * Y) + c**2 / (h**2 * X) + rho * (c * U - F) ** 2 / (a * h**2))
    return _Coefficients(A, Bx, By, Cxx, Cxy, Cyy)


def _gradients(grid, values, *, linear_y=0.0):
    return (
        (grid.Dr @ values.reshape(len(grid.r), -1)).reshape(values.shape),
        grid.Dx @ values,
        values @ grid.Dy.T + linear_y,
    )


class BulkStreamProblem:
    """Fill the regular Maxwell Bianchi rows in the supplied array."""

    def __init__(self, grid, coeff):
        self.grid, self.coefficients = grid, coeff
        shape = coeff.A.shape
        self.shape = shape
        self.gradient = np.empty((3, *shape))
        self.flux = np.empty((3, *shape))
        self.temporary = np.empty(shape)
        self.output = np.empty(shape)
        self.zero_horizon = np.zeros(shape[1:])
        self.rho = grid.r[:, None, None]
        self.rho_Bx = self.rho * coeff.Bx
        self.rho_By = self.rho * coeff.By
        self.coefficient_rows = (
            (coeff.A, coeff.Bx, coeff.By),
            (self.rho_Bx, coeff.Cxx, coeff.Cxy),
            (self.rho_By, coeff.Cxy, coeff.Cyy),
        )

    def equation_into(self, stream, out, *, linear_y=0.0):
        """Evaluate the bulk Bianchi equation with linear_y as the slope of the prescribed part
        of the stream.
        """
        g = self.grid
        dr, dx, dy = self.gradient
        np.matmul(g.Dr, stream.reshape(len(g.r), -1), out=dr.reshape(len(g.r), -1))
        np.matmul(g.Dx, stream, out=dx)
        np.matmul(stream, g.Dy.T, out=dy)
        dy += linear_y
        for target, coefficients in zip(self.flux, self.coefficient_rows):
            np.multiply(coefficients[0], dr, out=target)
            for coefficient, derivative in zip(coefficients[1:], (dx, dy)):
                np.multiply(coefficient, derivative, out=self.temporary)
                target += self.temporary
        qr, qx, qy = self.flux
        np.matmul(g.Dr, qr.reshape(len(g.r), -1), out=out.reshape(len(g.r), -1))
        out *= self.rho
        np.matmul(g.Dx, qx, out=self.temporary)
        out += self.temporary
        # Subtracting a constant flux before differentiation keeps its derivative exactly zero
        np.subtract(qy, qy[..., qy.shape[-1] // 2, None], out=self.temporary)
        np.matmul(self.temporary, g.Dy.T, out=qy)
        out += qy
        return out

    def rows(self, stream, horizon=None, wall_jump=0.0, *, linear_y=0.0, out=None):
        """Replace the boundary rows with the horizon, wall and AdS boundary conditions.

        The horizon correction defaults to zero, and wall_jump fixes the correction at the
        upper wall.
        """
        if out is None:
            out = self.output
        self.equation_into(stream, out, linear_y=linear_y)
        if horizon is None:
            np.copyto(out[0], stream[0])
        else:
            np.subtract(stream[0], horizon, out=out[0])
        np.copyto(out[-1], self.flux[0, -1])
        np.copyto(out[:, :, 0], stream[:, :, 0])
        np.subtract(stream[:, :, -1], wall_jump, out=out[:, :, -1])
        return out

    def apply_into(self, values, out):
        """Apply the bulk stream operator to a flattened stream with homogeneous boundary
        conditions.
        """
        self.rows(values.reshape(self.shape), out=out.reshape(self.shape))


class HorizonStreamProblem:
    """Fill the horizon equations without allocating stream or flux arrays."""

    def __init__(self, grid, coeff):
        self.grid, self.coefficients = grid, coeff
        self.shape = (len(grid.x), len(grid.y))
        self.gradient = np.empty((2, *self.shape))
        self.flux = np.empty((2, *self.shape))
        self.temporary = np.empty(self.shape)

    def apply_into(self, values, out):
        """Apply the horizon stream operator, with Dirichlet rows at both walls."""
        psi, rows = values.reshape(self.shape), out.reshape(self.shape)
        g, c = self.grid, self.coefficients
        px, py = self.gradient
        qx, qy = self.flux
        np.matmul(g.Dx, psi, out=px)
        np.matmul(psi, g.Dy.T, out=py)
        np.multiply(c.Cxx[0], px, out=qx)
        np.multiply(c.Cxy[0], py, out=self.temporary)
        qx += self.temporary
        np.multiply(c.Cxy[0], px, out=qy)
        np.multiply(c.Cyy[0], py, out=self.temporary)
        qy += self.temporary
        np.matmul(g.Dx, qx, out=rows)
        np.matmul(qy, g.Dy.T, out=self.temporary)
        rows += self.temporary
        np.copyto(rows[:, 0], psi[:, 0])
        np.copyto(rows[:, -1], psi[:, -1])


def _bulk_equation(grid, coeff, stream, *, linear_y=0.0):
    response = BulkStreamProblem(grid, coeff)
    return response.equation_into(stream, response.output, linear_y=linear_y)


class _HorizonPreconditioner:
    """Invert the RN horizon Laplacian by mode with fixed wall values."""

    def __init__(self, grid, scale):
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
        out[:] = solve_modes(values.reshape(self.shape), 0, self.inverses).ravel()


class _RNPreconditioner:
    """Invert a finite-difference RN approximation for each Fourier mode."""

    def __init__(self, grid, zh, Q2):
        nrho, nx, ny = len(grid.r), len(grid.x), len(grid.y)
        self.shape = (nrho, nx, ny)
        rho = grid.r
        s = 1 - rho
        fhat = 1 + s + s**2 - Q2 * s**3
        radial = diags(rho / zh) @ _derivative(rho, 2)
        transverse = _derivative(grid.y, 2)
        interior = np.ones((nrho, ny))
        interior[[0, -1]] = 0
        interior[:, [0, -1]] = 0
        active = diags(interior.ravel())
        weight = diags((interior * (zh / fhat[:, None])).ravel())
        # The wall values take precedence at the two corners of the AdS boundary
        uv = np.zeros_like(interior)
        uv[-1, 1:-1] = 1
        boundary = diags(uv.ravel()) @ kron(_derivative(rho, 1) / zh, eye(ny))
        boundary += diags((1 - interior - uv).ravel())
        base = boundary + active @ kron(radial, eye(ny)) + weight @ kron(eye(nrho), transverse)
        waves = 2 * np.pi * np.arange(nx // 2 + 1) / grid.length
        self.inverses = [sparse_inverse(base - k**2 * weight) for k in waves]

    def apply_into(self, values, out):
        out[:] = solve_modes(values.reshape(self.shape), 1, self.inverses).ravel()


def _derivative(nodes, order):
    rows = np.zeros((len(nodes), len(nodes)))
    for i, point in enumerate(nodes):
        indices = _stencil_indices(len(nodes), i, count=5)
        rows[i, indices] = _stencil_weights(nodes[indices], point, order)
    return csr_matrix(rows)
