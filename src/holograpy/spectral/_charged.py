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

from ._maxwell import _coefficients, _gradients, _transport_geometry
from ._periodic import _periodic_projection
from ._stokes import ChargedHorizonResult, solve_charged_horizon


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
        self.grid = grid
        self.shape = (2, len(grid.r), len(grid.x), len(grid.y))
        self.rho = rho = grid.r[:, None, None]
        self.s = s = 1 - rho
        p, ref = problem.parameters, problem.reference
        fhat = ref.fhat(np.sqrt(rho))
        self.phi = p.mu * rho * np.exp(bulk[7])

        # Factor out the horizon zero and the AdS pole of the lapse before differentiating
        log_lapse = np.log(fhat) + bulk[1] + rho * bulk[0]
        log_r, log_x, log_y = _gradients(grid, log_lapse)
        self.twist_weight = (ref.zh / p.L) ** 2 * s**2 * np.exp(-log_lapse)
        self.twist_radial = -s - 2 * rho - s * rho * log_r
        self.twist_spatial = (-log_x, -log_y)
        self.coupling = 2 * p.kappa2 / p.gF2
        phi_r, _, _ = _gradients(grid, self.phi)
        _, phi_x, phi_y = _gradients(grid, p.mu * np.exp(bulk[7]))
        self.phi_gradient = (phi_r, phi_x, phi_y)

        c = _coefficients(problem, grid, bulk)
        self.coefficients = (
            (c.A, c.Bx, c.By),
            (rho * c.Bx, c.Cxx, c.Cxy),
            (rho * c.By, c.Cxy, c.Cyy),
        )

    def flux(self, gradient):
        return tuple(
            a * gradient[0] + b * gradient[1] + c * gradient[2] for a, b, c in self.coefficients
        )

    def equation(self, streams):
        g = self.grid
        # Keep a large uniform flow from polluting the derivatives of the ripple
        slope = (streams[:, 0, 0, -1] - streams[:, 0, 0, 0]) / g.width
        remainder = streams - slope[:, None, None, None] * (g.y - g.y[0])
        charge_gradient = _gradients(g, remainder[0], linear_y=slope[0])
        heat_gradient = _gradients(g, remainder[1], linear_y=slope[1])
        electric = self.flux(charge_gradient)
        twist_gradient = tuple(dq + self.phi * dj for dq, dj in zip(heat_gradient, charge_gradient))
        twist = self.flux(twist_gradient)

        # Scale the Bianchi equations so both can be evaluated at the horizon
        charge = self.scaled_divergence(electric)
        charge -= (
            self.coupling
            * self.twist_weight
            * sum(derivative * flux for derivative, flux in zip(self.phi_gradient, twist))
        )
        heat = self.s * self.scaled_divergence(twist)
        heat += self.twist_radial * twist[0]
        heat += self.s * (self.twist_spatial[0] * twist[1] + self.twist_spatial[1] * twist[2])
        return np.stack((charge, heat)), (electric[0], twist[0])

    def scaled_divergence(self, flux):
        g = self.grid
        radial, x, y = flux
        return (
            self.rho * np.einsum("ij,jkl->ikl", g.Dr, radial - radial[:1])
            + g.Dx @ (x - x[:, :1])
            + (y - y[..., :1]) @ g.Dy.T
        )

    def rows(self, streams):
        equations, radial = self.equation(streams)
        # The boundary sources have zero spatial curl in the electric and metric sectors
        equations[:, -1] = np.stack([flux[-1] for flux in radial])
        return equations[:, 1:, :, 1:-1].copy()


class _PlanarInverse:
    """Invert the straight RN operator for each longitudinal and transverse mode."""

    def __init__(self, problem, grid):
        p, ref = problem.parameters, problem.reference
        rho, s = grid.r, 1 - grid.r
        fhat = ref.fhat(np.sqrt(rho))
        fhat_r = -(1 + 2 * s - 3 * ref.Q2 * s**2)
        dy2 = (grid.Dy @ grid.Dy)[1:-1, 1:-1]
        eigenvalues, self.basis = np.linalg.eig(dy2)
        self.projection = np.linalg.inv(self.basis)
        waves = 2 * np.pi * np.arange(len(grid.x) // 2 + 1) / grid.length
        laplacian = eigenvalues[None, :] - waves[:, None] ** 2
        self.shape = (2, len(rho) - 1, len(grid.x), len(eigenvalues))
        size = len(rho) - 1
        dr = grid.Dr[1:, 1:] / ref.zh
        dr2 = (grid.Dr @ grid.Dr)[1:, 1:] / ref.zh
        spatial = np.diag((ref.zh / fhat)[1:])
        charge = rho[1:, None] * dr2 + laplacian[..., None, None] * spatial

        phi = p.mu * rho[1:]
        weight = (ref.zh / p.L) ** 2 * s**2 / fhat
        coupling = (2 * p.kappa2 / p.gF2 * p.mu * weight)[1:, None] * dr
        twist_radial = -s - 2 * rho - s * rho * fhat_r / fhat
        heat = s[1:, None] * charge + twist_radial[1:, None] * dr
        charge_charge = charge - phi[:, None] * coupling
        heat_charge = phi[:, None] * heat + (p.mu * s[1:] * rho[1:])[:, None] * dr
        charge_charge[..., -1, :] = dr[-1]
        coupling[-1] = 0
        heat[..., -1, :] = dr[-1]
        heat_charge[..., -1, :] = p.mu * dr[-1]

        matrices = np.empty((*laplacian.shape, 2 * size, 2 * size), dtype=charge.dtype)
        matrices[..., :size, :size] = charge_charge
        matrices[..., :size, size:] = -coupling
        matrices[..., size:, :size] = heat_charge
        matrices[..., size:, size:] = heat
        self.inverse = np.linalg.inv(matrices)

    def apply(self, vector):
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
    grid, bulk = _transport_geometry(
        problem, fields, radial_intervals, transverse_intervals, longitudinal_points
    )
    if len(grid.r) < 3 or len(grid.y) < 3:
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
    project = _periodic_projection(grid.x, horizon.grid.x, grid.length, len(grid.x) // 2)
    traces = np.stack((horizon.charge_stream, horizon.heat_stream))
    traces = barycentric_interpolate(horizon.grid.logical_y, traces, grid.logical_y, axis=2)
    traces = project @ traces
    traces[:, :, 0] = 0
    traces[:, :, -1] = np.stack((horizon.charge_stream, horizon.heat_stream))[:, 0, -1, None]

    # Extend the horizon streams with constant wall values so the correction vanishes there
    initial = np.broadcast_to(traces[:, None], operator.shape)
    correction = np.zeros(operator.shape)
    free = (slice(None), slice(1, None), slice(None), slice(1, -1))
    unknown_shape = correction[free].shape
    rhs = -operator.rows(initial).ravel()

    def apply(vector):
        correction[free] = vector.reshape(unknown_shape)
        return operator.rows(correction).ravel()

    rhs_norm = np.linalg.norm(rhs)
    tolerance = max(atol, rtol * rhs_norm)
    step = np.zeros_like(rhs)
    info = 0
    if rhs_norm > tolerance:
        inverse = _PlanarInverse(problem, grid)
        matrix = LinearOperator((rhs.size, rhs.size), matvec=apply, dtype=float)
        preconditioner = LinearOperator((rhs.size, rhs.size), matvec=inverse.apply, dtype=float)
        step, info = gmres(
            matrix, rhs, M=preconditioner, rtol=rtol, atol=atol, restart=restart, maxiter=maxiter
        )
        # Evaluate the two parts separately so adding the lift does not lose small corrections
        for _ in range(2):
            defect = apply(step) - rhs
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
    correction[free] = step.reshape(unknown_shape)
    streams = initial + correction
    residual_norm = float(np.linalg.norm(operator.rows(correction).ravel() - rhs))
    lift_equations, _ = operator.equation(initial)
    correction_equations, _ = operator.equation(correction)
    horizon_rows = lift_equations[:, 0, :, 1:-1] + correction_equations[:, 0, :, 1:-1]
    horizon_defect = tuple(float(v) for v in np.max(abs(horizon_rows), axis=(1, 2)))

    # A stream jump gives the same cross-section flux at every radius
    longitudinal = streams @ grid.Dy.T
    transverse = -(grid.Dx @ streams)
    sections = streams[..., -1] - streams[..., 0]
    h = grid.h[:, None]
    tilt = grid.dh[:, None] * grid.y + grid.dcenter[:, None]
    mapped = np.stack((longitudinal[:, -1], transverse[:, -1]), axis=1)
    cartesian = np.stack((mapped[:, 0] / h, mapped[:, 1] + tilt * mapped[:, 0] / h), axis=1)
    return ChargedBoundaryResult(
        grid.r,
        grid.x,
        grid.y,
        horizon,
        streams[0],
        streams[1],
        mapped[0],
        mapped[1],
        cartesian[0],
        cartesian[1],
        sections[0],
        sections[1],
        residual_norm,
        tolerance,
        horizon_defect,
        bool(horizon.info == 0 and info == 0 and residual_norm <= tolerance),
    )
