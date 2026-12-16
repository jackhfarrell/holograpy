"""Stationary Einstein–Maxwell response in terms of electric and heat streams.

Write the stationary metric as -N²(dt+a)² + gamma and the Maxwell field as
-(dt+a) wedge (dphi+E) + H, where H=dA_spatial + a wedge dphi at first order. The spatial
Maxwell equations and the mixed time-space Einstein equations then close the one-forms
-(N/gF²)*H = dpsi and -(N³/2kappa²)*da = dchi + phi*dpsi, where * is the spatial Hodge
star oriented from horizon to boundary in (rho,x,y), so d(da)=0 and dH=dphi wedge da give
the two bulk equations.
"""

from typing import NamedTuple

import numpy as np
from scipy import fft
from scipy.interpolate import barycentric_interpolate
from scipy.sparse.linalg import LinearOperator, gmres

from . import layout
from ._maxwell import (
    BulkStreamProblem,
    _maxwell_coefficients,
    _reconstruct_boundary_current,
    _transport_geometry,
    _transport_gradient,
)
from ._stokes import ChargedHorizonResult, solve_charged_horizon
from .fourier import projection


class ChargedBoundaryResult(NamedTuple):
    """Driven currents in mapped and Cartesian coordinates, with bulk residuals."""

    rho: np.ndarray
    x: np.ndarray
    y: np.ndarray
    horizon: ChargedHorizonResult
    charge_stream: np.ndarray
    heat_stream: np.ndarray
    boundary_current: np.ndarray
    boundary_heat_current: np.ndarray
    cartesian_current: np.ndarray
    cartesian_heat_current: np.ndarray
    section_current: np.ndarray
    section_heat_current: np.ndarray
    residual_norm: float
    tolerance: float
    horizon_bulk_defect: tuple[float, float]
    converged: bool


class ChargedStreamProblem:
    def __init__(self, problem, grid, bulk):
        """Form the regular Maxwell and twist operators on the sampled metric.

        :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
        :param grid: Nodal transport grid in (rho, x, y).
        :param bulk: Equilibrium fields sampled on the transport grid.
        """
        self.grid = grid
        self.shape = (2, len(grid.rho), len(grid.x), len(grid.y))
        rho = grid.rho[:, None, None]
        self.s = s = 1 - rho
        parameters, reference = problem.parameters, problem.reference
        fhat = reference.fhat(np.sqrt(rho))
        self.phi = parameters.mu * rho * np.exp(bulk[layout.LOG_V])

        # Factor out the horizon zero and the AdS pole of the lapse before differentiating
        log_lapse = np.log(fhat) + bulk[layout.LOG_Z] + rho * bulk[layout.THETA]
        log_rho, log_x, log_y = _transport_gradient(grid, log_lapse)
        self.twist_weight = (reference.zh / parameters.L) ** 2 * s**2 * np.exp(-log_lapse)
        self.twist_radial = -s - 2 * rho - s * rho * log_rho
        self.twist_spatial = (-log_x, -log_y)
        self.coupling = 2 * parameters.kappa2 / parameters.gF2
        phi_rho, _, _ = _transport_gradient(grid, self.phi)
        _, phi_x, phi_y = _transport_gradient(grid, parameters.mu * np.exp(bulk[layout.LOG_V]))
        self.phi_gradient = (phi_rho, phi_x, phi_y)

        self.maxwell = BulkStreamProblem(grid, _maxwell_coefficients(problem, grid, bulk))

    def stream_equations(self, streams):
        """Evaluate the coupled Bianchi identities before imposing boundary conditions.

        :param streams: Electric and heat streams in (rho, x, y) order.
        :returns: Electric and heat equations, followed by the two radial fluxes.
        """
        grid = self.grid
        # Keep a large uniform flow from polluting the derivatives of the ripple
        slope = (streams[:, 0, 0, -1] - streams[:, 0, 0, 0]) / grid.width
        remainder = streams - slope[:, None, None, None] * (grid.y - grid.y[0])
        charge_gradient = _transport_gradient(grid, remainder[0], linear_y=slope[0])
        heat_gradient = _transport_gradient(grid, remainder[1], linear_y=slope[1])
        electric_flux = self.maxwell.flux(charge_gradient)
        twist_gradient = tuple(
            heat_derivative + self.phi * charge_derivative
            for heat_derivative, charge_derivative in zip(heat_gradient, charge_gradient)
        )
        twist_flux = self.maxwell.flux(twist_gradient)

        # Scale the Bianchi equations so both can be evaluated at the horizon
        charge_equation = self.maxwell.scaled_divergence(electric_flux)
        charge_equation -= (
            self.coupling
            * self.twist_weight
            * sum(derivative * flux for derivative, flux in zip(self.phi_gradient, twist_flux))
        )
        heat_equation = self.s * self.maxwell.scaled_divergence(twist_flux)
        heat_equation += self.twist_radial * twist_flux[0]
        heat_equation += self.s * (
            self.twist_spatial[0] * twist_flux[1] + self.twist_spatial[1] * twist_flux[2]
        )
        return np.stack((charge_equation, heat_equation)), (electric_flux[0], twist_flux[0])

    def rows(self, streams):
        """Impose vanishing curls of the electric and metric sources.

        :param streams: Electric and heat streams including their boundary values.
        :returns: Equations on the free nodes, including the AdS flux rows.
        """
        equations, radial = self.stream_equations(streams)
        # The boundary sources have zero spatial curl in the electric and metric sectors
        equations[:, -1] = np.stack([flux[-1] for flux in radial])
        return equations[:, 1:, :, 1:-1].copy()


class _PlanarInverse:
    """Invert the straight RN operator for each longitudinal and transverse mode."""

    def __init__(self, problem, grid):
        """Factor the coupled planar equations in the spatial eigenbasis.

        :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
        :param grid: Nodal transport grid in (rho, x, y).
        """
        parameters, reference = problem.parameters, problem.reference
        rho, s = grid.rho, 1 - grid.rho
        fhat = reference.fhat(np.sqrt(rho))
        fhat_rho = -(1 + 2 * s - 3 * reference.Q2 * s**2)
        transverse_laplacian = (grid.Dy @ grid.Dy)[1:-1, 1:-1]
        eigenvalues, self.basis = np.linalg.eig(transverse_laplacian)
        self.projection = np.linalg.inv(self.basis)
        waves = 2 * np.pi * np.arange(len(grid.x) // 2 + 1) / grid.length
        laplacian = eigenvalues[None, :] - waves[:, None] ** 2
        self.shape = (2, len(rho) - 1, len(grid.x), len(eigenvalues))
        size = len(rho) - 1
        scaled_D_rho = grid.D_rho[1:, 1:] / reference.zh
        scaled_D_rhorho = (grid.D_rho @ grid.D_rho)[1:, 1:] / reference.zh
        spatial = np.diag((reference.zh / fhat)[1:])
        charge = rho[1:, None] * scaled_D_rhorho + laplacian[..., None, None] * spatial

        phi = parameters.mu * rho[1:]
        weight = (reference.zh / parameters.L) ** 2 * s**2 / fhat
        coupling = (2 * parameters.kappa2 / parameters.gF2 * parameters.mu * weight)[
            1:, None
        ] * scaled_D_rho
        twist_radial = -s - 2 * rho - s * rho * fhat_rho / fhat
        heat = s[1:, None] * charge + twist_radial[1:, None] * scaled_D_rho
        charge_charge = charge - phi[:, None] * coupling
        heat_charge = (
            phi[:, None] * heat + (parameters.mu * s[1:] * rho[1:])[:, None] * scaled_D_rho
        )
        charge_charge[..., -1, :] = scaled_D_rho[-1]
        coupling[-1] = 0
        heat[..., -1, :] = scaled_D_rho[-1]
        heat_charge[..., -1, :] = parameters.mu * scaled_D_rho[-1]

        matrices = np.empty((*laplacian.shape, 2 * size, 2 * size), dtype=charge.dtype)
        matrices[..., :size, :size] = charge_charge
        matrices[..., :size, size:] = -coupling
        matrices[..., size:, :size] = heat_charge
        matrices[..., size:, size:] = heat
        self.inverse = np.linalg.inv(matrices)

    def apply(self, vector):
        """Solve the planar mode pairs and transform the corrections back to the grid."""
        values = vector.reshape(self.shape)
        modes = fft.rfft(values, axis=2) @ self.projection.T
        modes = modes.transpose(2, 3, 0, 1).reshape(*self.inverse.shape[:2], -1)
        solved = (self.inverse @ modes[..., None])[..., 0]
        solved = solved.reshape(*self.inverse.shape[:2], *self.shape[:2]).transpose(2, 3, 0, 1)
        return fft.irfft(solved @ self.basis.T, n=self.shape[2], axis=2).ravel()


def solve_charged_boundary_current(
    problem,
    fields,
    *,
    drive,
    radial_intervals,
    transverse_intervals,
    longitudinal_points,
    rtol,
    atol,
    restart,
    maxiter,
):
    """Propagate the driven horizon streams to the AdS boundary.

    :param problem: Charged equilibrium, including the channel map and couplings.
    :param fields: Modal coefficients of the equilibrium.
    :param drive: Mean longitudinal electric field at zero thermal drive.
    :param radial_intervals: Number of Lobatto intervals in squared radius.
    :param transverse_intervals: Number of intervals across the full channel.
    :param longitudinal_points: Odd number of longitudinal grid points.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param restart: Krylov directions per GMRES cycle.
    :param maxiter: Maximum GMRES cycles per solve.
    :returns: Electric and heat currents, with residuals for both stream equations.
    :raises ValueError: If either Lobatto axis has fewer than two intervals.
    """
    grid, bulk = _transport_geometry(
        problem, fields, radial_intervals, transverse_intervals, longitudinal_points
    )
    if len(grid.rho) < 3 or len(grid.y) < 3:
        raise ValueError("Use at least two radial and transverse intervals")
    horizon = solve_charged_horizon(
        problem,
        fields,
        drive=drive,
        longitudinal_points=len(grid.x),
        transverse_intervals=len(grid.y) - 1,
        rtol=rtol,
        atol=atol,
    )
    operator = ChargedStreamProblem(problem, grid, bulk)
    horizon_lift = _lift_horizon_streams(operator, horizon)
    correction, residual_norm, tolerance, info = _solve_charged_correction(
        problem,
        operator,
        horizon_lift,
        rtol=rtol,
        atol=atol,
        restart=restart,
        maxiter=maxiter,
    )
    horizon_defect = _horizon_bulk_defect(operator, horizon_lift, correction)
    streams = horizon_lift + correction

    # A stream jump gives the same cross-section flux at every radius
    sections = streams[..., -1] - streams[..., 0]
    boundary = streams[:, -1]
    mapped, cartesian = _reconstruct_boundary_current(
        grid, grid.Dx @ boundary, boundary @ grid.Dy.T
    )
    return ChargedBoundaryResult(
        rho=grid.rho,
        x=grid.x,
        y=grid.y,
        horizon=horizon,
        charge_stream=streams[0],
        heat_stream=streams[1],
        boundary_current=mapped[0],
        boundary_heat_current=mapped[1],
        cartesian_current=cartesian[0],
        cartesian_heat_current=cartesian[1],
        section_current=sections[0],
        section_heat_current=sections[1],
        residual_norm=residual_norm,
        tolerance=tolerance,
        horizon_bulk_defect=horizon_defect,
        converged=bool(horizon.info == 0 and info == 0 and residual_norm <= tolerance),
    )


def _lift_horizon_streams(operator, horizon):
    """Project both horizon streams onto the bulk grid at fixed wall jumps.

    :param operator: Coupled stream operator defining the target grid and shape.
    :param horizon: Charged Stokes solution on the finer quadrature grid.
    :returns: Radially constant electric and heat streams, in that order.
    """
    grid = operator.grid
    project = projection(grid.x, horizon.grid.x, grid.length, len(grid.x) // 2)
    horizon_streams = np.stack((horizon.charge_stream, horizon.heat_stream))
    traces = barycentric_interpolate(
        horizon.grid.logical_y, horizon_streams, grid.logical_y, axis=2
    )
    traces = project @ traces
    traces[:, :, 0] = 0
    traces[:, :, -1] = horizon_streams[:, 0, -1, None]

    # Extend the horizon streams with constant wall values so the correction vanishes there
    return np.broadcast_to(traces[:, None], operator.shape)


def _solve_charged_correction(problem, operator, horizon_lift, *, rtol, atol, restart, maxiter):
    """Solve the coupled equations away from the horizon and walls.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param operator: Coupled Maxwell and twist equations.
    :param horizon_lift: Extension carrying the full electric and heat fluxes.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param restart: Krylov directions per GMRES cycle.
    :param maxiter: Maximum GMRES cycles per solve.
    :returns: Correction with homogeneous traces, residual norm, tolerance and GMRES status.
    """
    correction = np.zeros(operator.shape)
    free_nodes = (slice(None), slice(1, None), slice(None), slice(1, -1))
    unknown_shape = correction[free_nodes].shape
    rhs = -operator.rows(horizon_lift).ravel()

    def apply_stream_operator(vector):
        """Apply the coupled operator with homogeneous horizon and wall data."""
        correction[free_nodes] = vector.reshape(unknown_shape)
        return operator.rows(correction).ravel()

    rhs_norm = np.linalg.norm(rhs)
    tolerance = max(atol, rtol * rhs_norm)
    step = np.zeros_like(rhs)
    info = 0
    if rhs_norm > tolerance:
        inverse = _PlanarInverse(problem, operator.grid)
        matrix = LinearOperator((rhs.size, rhs.size), matvec=apply_stream_operator, dtype=float)
        preconditioner = LinearOperator((rhs.size, rhs.size), matvec=inverse.apply, dtype=float)
        step, info = gmres(
            matrix, rhs, M=preconditioner, rtol=rtol, atol=atol, restart=restart, maxiter=maxiter
        )
        # Evaluate the two parts separately so adding the lift does not lose small corrections
        for _ in range(2):
            defect = apply_stream_operator(step) - rhs
            if np.linalg.norm(defect) <= tolerance:
                break
            adjustment, info = gmres(
                matrix,
                -defect,
                M=preconditioner,
                rtol=0,
                atol=tolerance / 10,
                restart=restart,
                maxiter=maxiter,
            )
            step += adjustment
    correction[free_nodes] = step.reshape(unknown_shape)
    residual_norm = float(np.linalg.norm(operator.rows(correction).ravel() - rhs))
    return correction, residual_norm, tolerance, info


def _horizon_bulk_defect(operator, horizon_lift, correction):
    """Check the equations omitted where the horizon streams are prescribed.

    :param operator: Coupled stream equations.
    :param horizon_lift: Radially constant extension of the horizon traces.
    :param correction: Bulk streams relative to that extension.
    :returns: Maximum electric and heat defects over the interior horizon nodes.
    """
    lift_equations, _ = operator.stream_equations(horizon_lift)
    correction_equations, _ = operator.stream_equations(correction)
    horizon_rows = lift_equations[:, 0, :, 1:-1] + correction_equations[:, 0, :, 1:-1]
    return tuple(float(v) for v in np.max(abs(horizon_rows), axis=(1, 2)))
