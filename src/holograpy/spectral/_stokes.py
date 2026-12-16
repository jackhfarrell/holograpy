"""Charged horizon flow for the bulk DC solve.

A velocity stream enforces incompressibility and no penetration, while a wall scalar adds
positive tangential dissipation. Arrays use (x,y), and the current is a coordinate density
at the horizon.
"""

from typing import NamedTuple

import numpy as np
from scipy.fft import dct, irfft, rfft
from scipy.interpolate import BarycentricInterpolator
from scipy.sparse.linalg import LinearOperator

from . import layout
from ._maxwell import _horizon_charge_flux, _transport_geometry
from ._tensor_reference import levi_civita
from .fourier import dense_inverse, projection, solve_modes
from .grid import PeriodicGrid
from .linalg import conjugate_gradient, operator


class ChargedHorizonResult(NamedTuple):
    """Driven fields and the residual from the unit-current solve."""

    grid: PeriodicGrid
    potential: np.ndarray
    velocity: np.ndarray
    current: np.ndarray
    heat_current: np.ndarray
    charge_stream: np.ndarray
    heat_stream: np.ndarray
    info: int
    residual_norm: float
    tolerance: float
    continuity_norm: float
    wall_leakage: float
    current_variation: float
    electric_curl_norm: float
    electric_period_variation: float
    power_mismatch: float
    iterations: int


class HorizonStokes:
    """Minimize viscous and electrical dissipation over two streams.

    For an electric drive at zero thermal drive, we fix the electric stream jump to one and
    let the velocity jump vary. The flux profiles instead fix both jumps. Products are
    integrated on a finer grid and projected back by the adjoint stream map.
    """

    def __init__(
        self,
        problem,
        fields,
        *,
        longitudinal_points,
        transverse_intervals,
        inverse_slip=0,
        fixed_heat_flux=False,
    ):
        """Assemble the horizon metric and quadrature for the two stream variations.

        :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
        :param fields: Equilibrium fields in the modal basis.
        :param longitudinal_points: Odd number of longitudinal grid points.
        :param transverse_intervals: Number of intervals across the full channel.
        :param inverse_slip: Nonnegative inverse slip length, zero for a free wall without a
            scalar.
        :param fixed_heat_flux: Fix the velocity jump externally, allowing prescribed heat flux.
        :raises ValueError: If the drive or wall law is incompatible with the equilibrium.
        """
        self.parameters = parameters = problem.parameters
        if parameters.kw and inverse_slip:
            raise ValueError("Specify a canonical wall axion or a prescribed slip coefficient")
        self.fixed_heat_flux = fixed_heat_flux
        if parameters.mu == 0 and not fixed_heat_flux:
            raise ValueError("Use neutral_current for an electrically driven channel at mu=0")
        self.reference = problem.reference
        self.grid, bulk = _transport_geometry(
            problem, fields, 1, 2 * transverse_intervals, 2 * longitudinal_points - 1
        )
        grid = self.grid
        self.basis = basis = PeriodicGrid.periodic(
            1, longitudinal_points, transverse_intervals, grid.length, grid.width
        )
        self.Px = projection(grid.x, basis.x, grid.length, longitudinal_points // 2)
        self.Py = BarycentricInterpolator(basis.y, np.eye(len(basis.y)), axis=0)(grid.y)
        self.Lx, self.Ly = self.Px @ basis.Dx, self.Py @ basis.Dy
        self.shape = (len(basis.x), len(basis.y))
        self.interior_size = len(basis.x) * (len(basis.y) - 2)
        self.stream_size = self.interior_size + 1
        self.size = self.stream_size + self.interior_size
        self.linear = (basis.y + grid.width / 2) / grid.width
        self.weights = grid.length / len(grid.x) * grid.integration_weights[None, :]
        log_X, log_Y, B = (bulk[i, 0] for i in (layout.LOG_X, layout.LOG_Y, layout.B))
        X, Y = np.exp(log_X), np.exp(log_Y)
        width_scale = grid.h[:, None]
        tilt = grid.dh[:, None] * grid.y[None, :] + B
        tilt += grid.dcenter[:, None]
        conformal = (parameters.L / problem.reference.zh) ** 2
        self.metric = np.empty((len(grid.x), len(grid.y), 2, 2))
        self.metric[..., 0, 0] = conformal * (X + Y * tilt**2)
        self.metric[..., 0, 1] = self.metric[..., 1, 0] = conformal * Y * width_scale * tilt
        self.metric[..., 1, 1] = conformal * Y * width_scale**2
        self.root = conformal * width_scale * np.sqrt(X * Y)
        self.density = _horizon_charge_flux(problem, grid, bulk)
        components = np.moveaxis(self.metric, (-2, -1), (0, 1))
        derivatives = np.stack((grid.Dx @ components, components @ grid.Dy.T))
        metric_gradient = np.moveaxis(derivatives, (0, 1, 2), (-3, -2, -1))
        self.inverse, self.connection, _ = levi_civita(self.metric, metric_gradient)
        # Pack a symmetric strain as (xx,xy,yy). Both xy and yx contribute to e_ij e^ij
        self.packed_connection = np.ascontiguousarray(
            self.connection[..., :, (0, 0, 1), (0, 1, 1)].transpose(3, 2, 0, 1)
        )
        inverse_xx, inverse_xy, inverse_yy = (
            self.inverse[..., 0, 0],
            self.inverse[..., 0, 1],
            self.inverse[..., 1, 1],
        )
        self.strain_metric = (self.weights * self.root / parameters.kappa2) * np.array(
            (
                (inverse_xx * inverse_xx, 2 * inverse_xx * inverse_xy, inverse_xy * inverse_xy),
                (
                    2 * inverse_xx * inverse_xy,
                    2 * (inverse_xx * inverse_yy + inverse_xy * inverse_xy),
                    2 * inverse_xy * inverse_yy,
                ),
                (inverse_xy * inverse_xy, 2 * inverse_xy * inverse_yy, inverse_yy * inverse_yy),
            )
        )
        if not np.isfinite(inverse_slip) or inverse_slip < 0:
            raise ValueError("The inverse slip length must be finite and nonnegative")
        self.wall_drag = None
        if inverse_slip:
            # On an impermeable wall, the proper tangential speed is sqrt(g_xx) times v^x
            coefficient = inverse_slip * self.reference.zh / (2 * parameters.kappa2 * parameters.L)
            self.wall_drag = (
                coefficient * grid.length / len(grid.x) * self.metric[:, [0, -1], 0, 0] ** 1.5
            )
        if parameters.kw:
            from .wall_axion import wall_solutions

            project = projection(grid.x, problem.grid.x, grid.length, len(problem.grid.x) // 2)
            gradients = dict(
                (side, project @ wall.horizon_gradient)
                for side, wall in wall_solutions(problem, fields)
            )
            chi_x = np.column_stack((gradients.get(0, gradients[-1]), gradients[-1]))
            self.wall_drag = (
                parameters.L
                / parameters.kappa2
                * grid.length
                / len(grid.x)
                * np.sqrt(self.metric[:, [0, -1], 0, 0])
                * chi_x**2
            )
        self.resistance = (self.weights * parameters.gF2 / self.root)[..., None, None] * self.metric

    def reconstruct_stream(self, values):
        """Reconstruct the stream from its interior values and optional wall jump."""
        jump = values[-1] if len(values) > self.interior_size else 0.0
        stream = np.broadcast_to(jump * self.linear, self.shape).copy()
        stream[:, 1:-1] += values[: self.interior_size].reshape(self.shape[0], -1)
        return stream

    def current(self, charge_stream):
        """Rotate the electric stream gradient to obtain the mapped current density."""
        return np.array((self.Px @ charge_stream @ self.Ly.T, -self.Lx @ charge_stream @ self.Py.T))

    def velocity(self, velocity_stream):
        """Divide the rotated velocity stream gradient by the horizon area density."""
        return self.current(velocity_stream) / self.root

    def _adjoint_stream_gradient(self, force):
        """Transpose the two interpolated derivatives, including their relative sign."""
        force_x, force_y = force
        return self.Px.T @ force_x @ self.Ly - self.Lx.T @ force_y @ self.Py

    def symmetric_strain(self, velocity):
        """Lower the velocity index before forming the symmetric covariant derivative.

        :param velocity: Contravariant velocity on the quadrature grid.
        :returns: Covariant strain components in (xx, xy, yy) order.
        """
        covariant_velocity = np.einsum("...ij,j...->i...", self.metric, velocity)
        derivative_x, derivative_y = (
            self.grid.Dx @ covariant_velocity,
            covariant_velocity @ self.grid.Dy.T,
        )
        symmetric = np.array(
            (derivative_x[0], (derivative_x[1] + derivative_y[0]) / 2, derivative_y[1])
        )
        return symmetric - np.einsum("ikxy,kxy->ixy", self.packed_connection, covariant_velocity)

    def viscous_stress(self, symmetric_strain):
        """Raise both strain indices and include the area element and twice the viscosity.

        :param symmetric_strain: Covariant strain in (xx, xy, yy) order.
        :returns: Weighted stress in the packed strain basis, counting both mixed entries.
        """
        return np.einsum("ijxy,jxy->ixy", self.strain_metric, symmetric_strain)

    def viscous_force(self, velocity):
        """Apply the adjoint of the strain, then vary the tangential wall power.

        :param velocity: Contravariant velocity on the quadrature grid.
        :returns: Velocity variation of half the viscous and wall dissipation.
        """
        viscous_stress = self.viscous_stress(self.symmetric_strain(velocity))
        xx, xy, yy = viscous_stress
        dx, dy = self.grid.Dx, self.grid.Dy
        force = np.array((dx.T @ xx + (xy @ dy) / 2, (dx.T @ xy) / 2 + yy @ dy))
        force -= np.einsum("ikxy,ixy->kxy", self.packed_connection, viscous_stress)
        force = np.einsum("...ij,j...->i...", self.metric, force)
        if self.wall_drag is not None:
            force[0][:, [0, -1]] += self.wall_drag * velocity[0][:, [0, -1]]
        return force

    def electric_field(self, relative_current):
        """Apply the local resistivity to the current relative to the moving fluid.

        :param relative_current: Mapped current density after subtracting the convective
            contribution.
        :returns: Electric covector including the quadrature weights.
        """
        return np.einsum("...ij,j...->i...", self.resistance, relative_current)

    def dissipated_power(self, velocity, current):
        """Integrate viscous, electrical and wall dissipation over one period.

        :param velocity: Contravariant velocity on the quadrature grid.
        :param current: Electric current density in mapped coordinates.
        :returns: Total power dissipated in one channel period.
        """
        symmetric_strain = self.symmetric_strain(velocity)
        relative_current = current - self.density * velocity
        dissipated_power = np.sum(
            symmetric_strain * self.viscous_stress(symmetric_strain)
        ) + np.sum(relative_current * self.electric_field(relative_current))
        if self.wall_drag is not None:
            dissipated_power += np.sum(self.wall_drag * velocity[0][:, [0, -1]] ** 2)
        return float(dissipated_power)

    def power_variations(self, velocity_stream, charge_stream):
        """Differentiate half the power with respect to both streams and the velocity jump.

        :param velocity_stream: Velocity stream on the coarse horizon grid.
        :param charge_stream: Electric stream on the coarse horizon grid.
        :returns: Interior momentum variations, velocity jump variation and interior electric
            variations.
        """
        velocity = self.velocity(velocity_stream)
        electric = self.electric_field(self.current(charge_stream) - self.density * velocity)
        force = self.viscous_force(velocity) - self.density * electric
        momentum = self._adjoint_stream_gradient(force / self.root)
        charge = self._adjoint_stream_gradient(electric)
        jump_variation = np.sum(momentum * self.linear)
        return np.concatenate(
            (momentum[:, 1:-1].ravel(), [jump_variation], charge[:, 1:-1].ravel())
        )

    def apply(self, values):
        """Apply the Stokes operator to the packed interior coefficients and velocity jump."""
        return self.power_variations(
            self.reconstruct_stream(values[: self.stream_size]),
            self.reconstruct_stream(values[self.stream_size :]),
        )

    def unit_current_forcing(self):
        """Find the forcing from a unit electric stream jump."""
        return -self.power_variations(
            np.zeros(self.shape), np.broadcast_to(self.linear, self.shape)
        )


def solve_charged_horizon(
    problem,
    fields,
    *,
    longitudinal_points=17,
    transverse_intervals=12,
    drive=1.0,
    rtol=1e-9,
    atol=1e-12,
    maxiter=2000,
    inverse_slip=0,
):
    """Rescale the unit-flux solution to the applied longitudinal field.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :param longitudinal_points: Odd number of longitudinal grid points.
    :param transverse_intervals: Number of intervals across the full channel.
    :param drive: Mean applied longitudinal field.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param maxiter: Maximum conjugate-gradient iterations.
    :param inverse_slip: Nonnegative inverse slip length, zero for a free wall without a scalar.
    :returns: Driven velocity, currents, streams and checks of the horizon equations.
    :raises ValueError: If the channel has no finite driven response or the wall law is invalid.
    """
    stokes = HorizonStokes(
        problem,
        fields,
        longitudinal_points=longitudinal_points,
        transverse_intervals=transverse_intervals,
        inverse_slip=inverse_slip,
    )
    inverse = _StokesPreconditioner(stokes)
    rhs = stokes.unit_current_forcing()
    solved = conjugate_gradient(
        LinearOperator((stokes.size, stokes.size), matvec=stokes.apply, dtype=float),
        rhs,
        operator(stokes.size, inverse.apply_into),
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
    )
    solution = solved.solution
    info = 0 if solved.converged else 1
    iterations = solved.iterations
    residual = solved.residual_norm
    tolerance = solved.tolerance
    velocity_stream = stokes.reconstruct_stream(solution[: stokes.stream_size])
    velocity = stokes.velocity(velocity_stream)
    electric_stream = stokes.reconstruct_stream(solution[stokes.stream_size :]) + stokes.linear
    current = stokes.current(electric_stream)
    electric = stokes.electric_field(current - stokes.density * velocity) / stokes.weights
    grid = stokes.grid
    # At unit current, the power dissipated over one period gives the voltage drop
    resistance = stokes.dissipated_power(velocity, current) / grid.length
    if resistance <= 1e-20:
        raise ValueError("A charged strip with conserved uniform momentum has no finite DC flow")
    electric_period = np.mean(electric[0], axis=0)
    mean_field = float(electric_period @ grid.integration_weights / grid.width)
    mismatch = abs(mean_field / resistance - 1)
    scale = drive / resistance
    current *= scale
    velocity *= scale
    electric *= scale
    entropy_flux = 2 * np.pi * problem.parameters.T / problem.parameters.kappa2
    heat_current = entropy_flux * stokes.root * velocity
    heat_stream = entropy_flux * (stokes.Px @ velocity_stream @ stokes.Py.T) * scale
    charge_stream = stokes.Px @ electric_stream @ stokes.Py.T * scale
    section = current[0] @ grid.integration_weights
    continuity = float(np.max(abs(grid.Dx @ current[0] + current[1] @ grid.Dy.T)))
    leakage = float(np.max(abs(current[1, :, [0, -1]])))
    curl = float(np.max(abs(grid.Dx @ electric[1] - electric[0] @ grid.Dy.T)))
    # Separate the periodic potential from the imposed voltage drop along the channel
    primitive = spectral_primitive(-electric[1], grid.y, axis=1)
    midplane = len(grid.y) // 2
    forcing = drive - electric[0, :, midplane]
    modes = rfft(forcing)
    modes[0] = 0
    modes[1:] /= 1j * 2 * np.pi * np.arange(1, len(modes)) / grid.length
    potential = irfft(modes, n=len(grid.x))[:, None] + primitive - primitive[:, midplane, None]
    return ChargedHorizonResult(
        grid,
        potential,
        velocity,
        current,
        heat_current,
        charge_stream,
        heat_stream,
        info,
        residual,
        tolerance,
        continuity,
        leakage,
        float(np.ptp(section)),
        curl,
        float(np.ptp(electric_period) * abs(scale)),
        mismatch,
        iterations,
    )


class _StokesPreconditioner:
    def __init__(self, stokes):
        """Factor the planar viscous and electrical blocks by Fourier mode."""
        self.stokes = stokes
        basis, grid = stokes.basis, stokes.grid
        Dy = stokes.Ly
        Dyy = stokes.Py @ (basis.Dy @ basis.Dy)
        Py = stokes.Py
        weights = grid.integration_weights[:, None]
        spacing_x = grid.length / len(basis.x)
        conformal = (stokes.parameters.L / stokes.reference.zh) ** 2
        self.factors = []
        density = stokes.parameters.mu / (stokes.parameters.gF2 * stokes.reference.zh)
        charge_coupling = density / conformal
        for mode in range(len(basis.x) // 2 + 1):
            wave_number = 2 * np.pi * mode / grid.length
            symmetric_strain = Dyy + wave_number * wave_number * Py
            viscous_block = (
                spacing_x
                / (stokes.parameters.kappa2 * conformal)
                * (
                    2 * wave_number * wave_number * Dy.T @ (weights * Dy)
                    + 0.5 * symmetric_strain.T @ (weights * symmetric_strain)
                )
            )
            electric_block = (
                spacing_x
                * stokes.parameters.gF2
                * (Dy.T @ (weights * Dy) + wave_number * wave_number * Py.T @ (weights * Py))
            )
            viscous_block, electric_block = viscous_block[1:-1, 1:-1], electric_block[1:-1, 1:-1]
            velocity_block = viscous_block + charge_coupling * charge_coupling * electric_block
            coupling_block = -charge_coupling * electric_block
            matrix = np.block([[velocity_block, coupling_block], [coupling_block, electric_block]])
            self.factors.append(dense_inverse(matrix))
        # The prescribed stream jump has no variation, even at neutrality
        self.flux_diagonal = (
            1.0
            if stokes.fixed_heat_flux
            else grid.length
            * stokes.parameters.gF2
            * charge_coupling
            * charge_coupling
            / grid.width
        )

    def apply_into(self, values, out):
        """Write the preconditioned velocity and electric stream coefficients."""
        stokes = self.stokes
        columns = stokes.shape[1] - 2
        physical = np.column_stack(
            (
                values[: stokes.interior_size].reshape(stokes.shape[0], columns),
                values[stokes.stream_size :].reshape(stokes.shape[0], columns),
            )
        )
        solved = solve_modes(physical, 0, self.factors)
        out[: stokes.interior_size] = solved[:, :columns].ravel()
        out[stokes.interior_size] = float(values[stokes.interior_size]) / self.flux_diagonal
        out[stokes.stream_size :] = solved[:, columns:].ravel()


def spectral_primitive(values, nodes, *, axis):
    """Integrate Chebyshev samples along the given axis, with zero primitive at the first node.

    :param values: Samples of the integrand.
    :param nodes: Transverse Lobatto coordinates.
    :param axis: Array axis corresponding to the nodes.
    :returns: Primitive evaluated at the original nodes.
    """
    values = np.moveaxis(values, axis, 0)
    coefficients = dct(values, type=1, axis=0) / (len(nodes) - 1)
    coefficients[[0, -1]] *= 0.5
    coefficients *= ((-1.0) ** np.arange(len(nodes))).reshape((-1,) + (1,) * (values.ndim - 1))
    primitive = np.polynomial.chebyshev.chebint(coefficients, scl=(nodes[-1] - nodes[0]) / 2)
    x = 2 * (nodes - nodes[0]) / (nodes[-1] - nodes[0]) - 1
    result = np.moveaxis(np.polynomial.chebyshev.chebval(x, primitive), -1, 0)
    result -= result[0].copy()
    return np.moveaxis(result, 0, axis)
