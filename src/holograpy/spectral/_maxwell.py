"""Recover the neutral boundary current with a stream on (rho,x,y), rho=r².

The current (Psi_y,-Psi_x) is conserved by construction, so, once Psi is held constant on
each wall and zero boundary F_xy fixes the radial dual flux, the only remaining bulk
equation is the Bianchi identity.
"""

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.interpolate import barycentric_interpolate
from scipy.sparse import lil_matrix
from scipy.special import roots_legendre

from ._periodic import _periodic_projection
from ._stencils import _stencil_weights
from .grid import PeriodicGrid
from .linalg import DenseLU, GMRESWorkspace, RealFourier, SparseLU, gmres_into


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
    tilt += getattr(grid, "dcenter", np.zeros(len(grid.x)))[:, None]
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
    horizon_step = np.zeros(nx * ny)
    horizon_work = GMRESWorkspace.allocate(nx * ny, min(restart, nx * ny))
    horizon_result = gmres_into(
        horizon.apply_into,
        horizon_rhs,
        horizon_step,
        horizon_work,
        precondition_into=horizon_inverse.apply_into,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter * restart,
    )
    horizon_info = 0 if horizon_result.converged else 1
    horizon_correction = horizon_step.reshape(nx, ny)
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
    step = np.zeros(initial.size)
    bulk_work = GMRESWorkspace.allocate(initial.size, min(restart, initial.size))
    bulk_result = gmres_into(
        response.apply_into,
        bulk_rhs,
        step,
        bulk_work,
        precondition_into=preconditioner.apply_into,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter * restart,
    )
    bulk_info = 0 if bulk_result.converged else 1
    stream_correction = initial + step.reshape(initial.shape)
    bulk_tolerance = bulk_result.tolerance
    bulk_residual = response.rows(
        stream_correction, horizon_correction, 0.0, linear_y=linear_y
    ).copy()
    bulk_residual_norm = float(np.linalg.norm(bulk_residual))
    for _ in range(2):
        if bulk_residual_norm <= bulk_tolerance:
            break
        previous_norm = bulk_residual_norm
        correction = np.zeros(initial.size)
        correction_rhs = -bulk_residual.ravel()
        corrected = gmres_into(
            response.apply_into,
            correction_rhs,
            correction,
            bulk_work,
            precondition_into=preconditioner.apply_into,
            rtol=rtol / 10,
            atol=atol / 10,
            maxiter=maxiter * restart,
        )
        stream_correction += correction.reshape(initial.shape)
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
            (
                (dh * y + getattr(grid, "dcenter", np.zeros(len(grid.x)))[:, None])
                * boundary_current[0]
                + h * boundary_current[1]
            )
            / h,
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


def _transport_resolution(source, radial_intervals, transverse_intervals, longitudinal_points):
    """Choose the radial and transverse interval counts and the number of Fourier points."""
    channel = getattr(source, "channel", None)
    if channel is not None and channel.modal_matrices:
        nr = max(24, max(channel.radial_intervals))
        ny = max(24, 2 * max(channel.transverse_intervals))
    else:
        nr, ny = len(source.r) - 1, len(source.y) - 1
        if getattr(source, "half", False):
            ny *= 2
    nr = nr if radial_intervals is None else radial_intervals
    ny = ny if transverse_intervals is None else transverse_intervals
    nx = len(source.x) if longitudinal_points is None else longitudinal_points
    return nr, ny, nx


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
    nr, ny, nx = _transport_resolution(
        source, radial_intervals, transverse_intervals, longitudinal_points
    )
    target_x = (
        source.length * (np.arange(nx) - nx // 2) / nx if target_grid is None else target_grid.x
    )
    projector = _periodic_projection(target_x, source.x, source.length, min(len(source.x), nx) // 2)
    target = (
        target_grid
        if target_grid is not None
        else PeriodicGrid.periodic(
            nr,
            nx,
            ny,
            source.length,
            source.width,
            h=lambda _: projector @ source.h,
            wall_grading=source.wall_grading,
            radial_sampling="lobatto",
        )
    )
    target.center = projector @ getattr(source, "center", np.zeros(len(source.x)))
    target.h = projector @ source.h
    target.dh = target.Dx @ target.h
    target.dcenter = target.Dx @ target.center
    # Evaluate each patch on its own to avoid interpolating across duplicate nodes
    values = fields.bulk if hasattr(fields, "bulk") else np.asarray(fields)
    if hasattr(source, "channel") and source.channel.modal_matrices:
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
        target_eta = abs(target.logical_y) if getattr(source, "half", False) else target.logical_y
        ids = np.searchsorted(yb[1:-1], target_eta, side="right")
        for domain, (patch, lo, hi) in enumerate(zip(channel.transverse_patches, yb[:-1], yb[1:])):
            selected = np.flatnonzero(ids == domain)
            basis = np.polynomial.chebyshev.chebvander(
                2 * (target_eta[selected] - lo) / (hi - lo) - 1,
                patch.stop - patch.start - 1,
            )
            Y[np.ix_(selected, np.arange(patch.start, patch.stop))] = basis
        radial = np.einsum("ij,ajxy->aixy", R, values)
        longitudinal = np.einsum("px,arxy->arpy", projector, radial)
        transverse = np.einsum("ij,arxj->arxi", Y, longitudinal)
        if getattr(source, "half", False):
            transverse[[5, 6]] *= np.sign(target.logical_y)[None, None, None, :]
    else:
        if source.radial_sampling == "even-radau":
            source_coordinate, target_coordinate = source.r**2, target.r
        else:
            source_coordinate, target_coordinate = source.r, np.sqrt(target.r)
        radial = barycentric_interpolate(source_coordinate, values, target_coordinate, axis=1)
        longitudinal = np.einsum("px,arxy->arpy", projector, radial)
        transverse = barycentric_interpolate(
            source.logical_y, longitudinal, target.logical_y, axis=3
        )
    if getattr(source, "warp_roughness", False):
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
    if hasattr(getattr(problem, "bulk_operator", None), "physical_fields"):
        transverse = problem.bulk_operator.physical_fields(target, transverse, rho=True)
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
        np.einsum("ij,jkl->ikl", grid.Dr, values),
        np.einsum("ij,kjl->kil", grid.Dx, values),
        np.einsum("ij,klj->kli", grid.Dy, values) + linear_y,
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
        _offset_into(dy, linear_y, dy)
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
        _subtract_anchor_into(qy, self.temporary)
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
        _offset_into(stream[:, :, -1], -wall_jump, out[:, :, -1])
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


class FourierBlockInverse:
    """Apply the saved factors one Fourier mode at a time."""

    def __init__(self, shape, axis, factors):
        self.shape, self.axis = shape, axis
        nx = shape[axis]
        self.transform = RealFourier.allocate(nx)
        batch = shape[:axis] + shape[axis + 1 :]
        self.physical = np.empty((nx, *batch))
        self.modes = np.empty_like(self.physical)
        self.solved = np.empty_like(self.physical)
        self.factors = factors

    def apply_into(self, values, out):
        """Apply the precomputed factors one mode at a time."""
        np.copyto(self.physical, np.moveaxis(values.reshape(self.shape), self.axis, 0))
        self.transform.forward_into(self.physical, self.modes)
        for packed in range(len(self.modes)):
            self.factors[(packed + 1) // 2].solve_into(
                self.modes[packed].reshape(-1), self.solved[packed].reshape(-1)
            )
        self.transform.inverse_into(self.solved, self.physical)
        np.copyto(out.reshape(self.shape), np.moveaxis(self.physical, 0, self.axis))


class _HorizonPreconditioner:
    """Invert the RN horizon Laplacian by mode with fixed wall values."""

    def __init__(self, grid, scale):
        self.shape = (len(grid.x), len(grid.y))
        ny = len(grid.y)
        factors = []
        for mode in range(len(grid.x) // 2 + 1):
            wave = 2 * np.pi * mode / grid.length
            matrix = scale * (grid.Dy @ grid.Dy - wave**2 * np.eye(ny))
            matrix[[0, -1]] = 0
            matrix[0, 0] = matrix[-1, -1] = 1
            factors.append(DenseLU.from_matrix(matrix))
        self.inverse = FourierBlockInverse(self.shape, 0, factors)

    def apply_into(self, values, out):
        self.inverse.apply_into(values, out)


class _RNPreconditioner:
    """Invert a finite-difference RN approximation for each Fourier mode."""

    def __init__(self, grid, zh, Q2):
        nrho, nx, ny = len(grid.r), len(grid.x), len(grid.y)
        self.shape = (nrho, nx, ny)
        self.factors = []
        rho, y = grid.r, grid.y
        for mode in range(nx // 2 + 1):
            wave = 2 * np.pi * mode / grid.length
            matrix = lil_matrix((nrho * ny, nrho * ny))
            for i in range(nrho):
                fhat = 1 + (1 - rho[i]) + (1 - rho[i]) ** 2 - Q2 * (1 - rho[i]) ** 3
                for j in range(ny):
                    row = i * ny + j
                    if j == 0 or j == ny - 1 or i == 0:
                        matrix[row, row] = 1
                    elif i == nrho - 1:
                        for k, weight in _local_derivative(rho, i, 1):
                            matrix[row, k * ny + j] += weight / zh
                    else:
                        for k, weight in _local_derivative(rho, i, 2):
                            matrix[row, k * ny + j] += rho[i] * weight / zh
                        for k, weight in _local_derivative(y, j, 2):
                            matrix[row, i * ny + k] += zh * weight / fhat
                        matrix[row, row] -= zh * wave**2 / fhat
            self.factors.append(SparseLU.from_matrix(matrix.tocsc()))
        self.inverse = FourierBlockInverse(self.shape, 1, self.factors)

    def apply_into(self, values, out):
        self.inverse.apply_into(values, out)


def _local_derivative(nodes, index, order):
    count = min(5, len(nodes))
    start = min(max(index - count // 2, 0), len(nodes) - count)
    indices = np.arange(start, start + count)
    return zip(indices, _stencil_weights(nodes[indices], nodes[index], order))


@njit(cache=True)
def _scale_into(values, factor, out):
    for i in range(values.size):
        out.flat[i] = factor * values.flat[i]


@njit(cache=True)
def _offset_into(values, offset, out):
    for i in range(values.size):
        out.flat[i] = values.flat[i] + offset


@njit(cache=True)
def _subtract_anchor_into(values, out):
    nr, nx, ny = values.shape
    for i in range(nr):
        for j in range(nx):
            anchor = values[i, j, ny // 2]
            for k in range(ny):
                out[i, j, k] = values[i, j, k] - anchor
