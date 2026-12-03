"""Charged horizon flow for the bulk DC solve.

A velocity stream enforces incompressibility and no penetration, while a wall scalar adds
positive tangential dissipation. Arrays use (x,y), and the current is a coordinate density
at the horizon.
"""

from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.fft import dct
from scipy.interpolate import BarycentricInterpolator

from ._maxwell import _scale_into, _transport_geometry
from ._periodic import _periodic_projection
from .grid import PeriodicGrid
from .linalg import CGWorkspace, DenseLU, RealFourier, cg_into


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


class HorizonWorkspace(NamedTuple):
    streams: np.ndarray
    velocity: np.ndarray
    current: np.ndarray
    electric: np.ndarray
    covector: np.ndarray
    first: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    force_covector: np.ndarray
    force_velocity: np.ndarray
    weighted: np.ndarray
    gradient: np.ndarray
    temporary: np.ndarray
    coarse: np.ndarray
    adjoint: np.ndarray
    left: np.ndarray
    right: np.ndarray
    momentum: np.ndarray
    coupling: np.ndarray
    product: np.ndarray

    @classmethod
    def allocate(cls, basis_shape, shape, stream_size, size):
        """Allocate the two streams on the trial grid and their derivatives on the quadrature
        grid.
        """
        return cls(
            np.empty((2, *basis_shape)),
            np.empty((2, *shape)),
            np.empty((2, *shape)),
            np.empty((2, *shape)),
            np.empty((2, *shape)),
            np.empty((2, 2, *shape)),
            np.empty((3, *shape)),
            np.empty((3, *shape)),
            np.empty((2, *shape)),
            np.empty((2, *shape)),
            np.empty((2, *shape)),
            np.empty((2, *shape)),
            np.empty(shape),
            np.empty(basis_shape),
            np.empty(basis_shape),
            np.empty((basis_shape[0], shape[1])),
            np.empty((shape[0], basis_shape[1])),
            np.empty(stream_size),
            np.empty(stream_size),
            np.empty(size),
        )


class HorizonStokes:
    """Minimize viscous and electrical dissipation over two streams.

    For an electric drive at zero thermal drive, we fix the electric stream jump to one and
    let the velocity jump vary. The flux profiles instead fix both jumps. Products are
    integrated on a finer grid and projected back. Each application overwrites its
    derivative buffers and the previous result.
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
        self.parameters = p = problem.parameters
        if p.kw and inverse_slip:
            raise ValueError("Specify a canonical wall axion or a prescribed slip coefficient")
        self.fixed_heat_flux = fixed_heat_flux
        if p.mu == 0 and not fixed_heat_flux:
            raise ValueError("Use neutral_current for an electrically driven channel at mu=0")
        self.reference = problem.reference
        self.grid, bulk = _transport_geometry(
            problem, fields, 1, 2 * transverse_intervals, 2 * longitudinal_points - 1
        )
        g = self.grid
        self.basis = basis = PeriodicGrid.periodic(
            1, longitudinal_points, transverse_intervals, g.length, g.width
        )
        self.Px = _periodic_projection(g.x, basis.x, g.length, longitudinal_points // 2)
        self.Py = BarycentricInterpolator(basis.y, np.eye(len(basis.y)), axis=0)(g.y)
        self.Lx, self.Ly = self.Px @ basis.Dx, self.Py @ basis.Dy
        self.shape = (len(basis.x), len(basis.y))
        self.interior_size = len(basis.x) * (len(basis.y) - 2)
        self.stream_size = self.interior_size + 1
        self.size = self.stream_size + self.interior_size
        self.linear = (basis.y + g.width / 2) / g.width
        self.weights = g.length / len(g.x) * g.integration_weights[None, :]
        lZ, lX, lY, B, lV = (bulk[i, 0] for i in (1, 2, 3, 6, 7))
        X, Y = np.exp(lX), np.exp(lY)
        h = g.h[:, None]
        c = g.dh[:, None] * g.y[None, :] + B
        c += getattr(g, "dcenter", np.zeros(len(g.x)))[:, None]
        conformal = (p.L / problem.reference.zh) ** 2
        self.metric = np.empty((len(g.x), len(g.y), 2, 2))
        self.metric[..., 0, 0] = conformal * (X + Y * c**2)
        self.metric[..., 0, 1] = self.metric[..., 1, 0] = conformal * Y * h * c
        self.metric[..., 1, 1] = conformal * Y * h**2
        self.inverse = np.linalg.inv(self.metric)
        self.root = conformal * h * np.sqrt(X * Y)
        self.density = p.mu / (p.gF2 * problem.reference.zh) * h * np.sqrt(X * Y) * np.exp(lV - lZ)
        first = np.empty((2, *self.metric.shape))
        for a in range(2):
            for b in range(2):
                first[0, ..., a, b] = g.Dx @ self.metric[..., a, b]
                first[1, ..., a, b] = self.metric[..., a, b] @ g.Dy.T
        self.connection = np.zeros((*self.metric.shape[:2], 2, 2, 2))
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    for d in range(2):
                        self.connection[..., a, b, c] += (
                            self.inverse[..., a, d]
                            * (first[b, ..., d, c] + first[c, ..., d, b] - first[d, ..., b, c])
                            / 2
                        )

        a, b, c = self.inverse[..., 0, 0], self.inverse[..., 0, 1], self.inverse[..., 1, 1]
        self.strain_metric = (self.weights * self.root / p.kappa2) * np.array(
            (
                (a * a, 2 * a * b, b * b),
                (2 * a * b, 2 * (a * c + b * b), 2 * b * c),
                (b * b, 2 * b * c, c * c),
            )
        )
        if not np.isfinite(inverse_slip) or inverse_slip < 0:
            raise ValueError("The inverse slip length must be finite and nonnegative")
        self.wall_drag = None
        if inverse_slip:
            # On an impermeable wall, the proper tangential speed is sqrt(g_xx) times v^x
            coefficient = inverse_slip * self.reference.zh / (2 * p.kappa2 * p.L)
            self.wall_drag = (
                coefficient * g.length / len(g.x) * self.metric[:, [0, -1], 0, 0] ** 1.5
            )
        if p.kw:
            from .wall_axion import wall_solutions

            project = _periodic_projection(g.x, problem.grid.x, g.length, len(problem.grid.x) // 2)
            gradients = dict(
                (side, project @ wall.horizon_gradient)
                for side, wall in wall_solutions(problem, fields)
            )
            chi_x = np.column_stack((gradients.get(0, gradients[-1]), gradients[-1]))
            self.wall_drag = (
                p.L
                / p.kappa2
                * g.length
                / len(g.x)
                * np.sqrt(self.metric[:, [0, -1], 0, 0])
                * chi_x**2
            )
        self.resistance = (self.weights * p.gF2 / self.root)[..., None, None] * self.metric
        self.workspace = HorizonWorkspace.allocate(
            self.shape, self.root.shape, self.stream_size, self.size
        )

    def stream(self, values, out=None):
        """Rebuild the stream on the trial grid."""
        result = np.empty(self.shape, dtype=values.dtype) if out is None else out
        _stream_into(values, self.linear, result, self.interior_size)
        return result

    def gradients(self, values, out=None):
        """Return the x and y derivatives of a trial stream on the quadrature grid."""
        if out is None:
            out = np.empty((2, *self.root.shape))
        np.matmul(self.Lx, values, out=self.workspace.right)
        np.matmul(self.workspace.right, self.Py.T, out=out[0])
        np.matmul(self.Px, values, out=self.workspace.right)
        np.matmul(self.workspace.right, self.Ly.T, out=out[1])
        return out

    def velocity(self, stream, out=None):
        """On the quadrature grid, the velocity is (d_y chi, -d_x chi) / sqrt(det g)."""
        dx, dy = self.gradients(stream, out=self.workspace.gradient)
        if out is None:
            out = np.empty((2, *self.root.shape))
        np.divide(dy, self.root, out=out[0])
        np.divide(dx, self.root, out=out[1])
        _scale_into(out[1], -1.0, out[1])
        return out

    def _stream_adjoint(self, x, y):
        work = self.workspace
        np.matmul(self.Px.T, x, out=work.left)
        np.matmul(work.left, self.Ly, out=work.adjoint)
        np.matmul(self.Lx.T, y, out=work.left)
        np.matmul(work.left, self.Py, out=work.coarse)
        work.adjoint[:] -= work.coarse
        return work.adjoint

    def velocity_adjoint(self, x, y, out=None):
        """Pull a velocity variation back to stream coefficients."""
        work = self.workspace
        np.divide(x, self.root, out=work.weighted[0])
        np.divide(y, self.root, out=work.weighted[1])
        result = self._stream_adjoint(*work.weighted)
        if out is None:
            out = np.empty(self.stream_size)
        np.copyto(out[: self.interior_size].reshape(self.shape[0], -1), result[:, 1:-1])
        np.multiply(result, self.linear, out=work.coarse)
        out[self.interior_size] = _array_sum(work.coarse)
        return out

    def strain(self, velocity, out=None):
        """Evaluate the symmetric strain on the horizon quadrature grid."""
        work = self.workspace
        if out is None:
            out = np.empty((3, *self.root.shape))
        np.einsum("...ab,b...->a...", self.metric, velocity, out=work.covector)
        np.matmul(self.grid.Dx, work.covector, out=work.first[0])
        np.matmul(work.covector, self.grid.Dy.T, out=work.first[1])
        out[0] = work.first[0, 0]
        np.add(work.first[1, 0], work.first[0, 1], out=out[1])
        _scale_into(out[1], 0.5, out[1])
        out[2] = work.first[1, 1]
        for i, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
            for c in range(2):
                np.multiply(self.connection[..., c, a, b], work.covector[c], out=work.temporary)
                out[i] -= work.temporary
        return out

    def viscous(self, velocity, out=None):
        """Project the viscous force on the quadrature grid back onto the velocity stream."""
        work = self.workspace
        self.strain(velocity, out=work.strain)
        np.einsum("ijxy,jxy->ixy", self.strain_metric, work.strain, out=work.stress)
        s11, s12, s22 = work.stress
        np.matmul(self.grid.Dx.T, s11, out=work.force_covector[0])
        np.matmul(s12, self.grid.Dy, out=work.temporary)
        _scale_into(work.temporary, 0.5, work.temporary)
        work.force_covector[0] += work.temporary
        np.matmul(self.grid.Dx.T, s12, out=work.force_covector[1])
        _scale_into(work.force_covector[1], 0.5, work.force_covector[1])
        np.matmul(s22, self.grid.Dy, out=work.temporary)
        work.force_covector[1] += work.temporary
        for c in range(2):
            for i, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
                np.multiply(self.connection[..., c, a, b], work.stress[i], out=work.temporary)
                work.force_covector[c] -= work.temporary
        np.einsum("...ab,b...->a...", self.metric, work.force_covector, out=work.force_velocity)
        if self.wall_drag is not None:
            work.force_velocity[0][:, [0, -1]] += self.wall_drag * velocity[0][:, [0, -1]]
        return self.velocity_adjoint(*work.force_velocity, out=out)

    def resistivity(self, x, y, out=None):
        """Map the two current components to the quadrature-weighted electric field."""
        if out is None:
            out = np.empty((2, *self.root.shape))
        for a in range(2):
            np.multiply(self.resistance[..., a, 0], x, out=out[a])
            np.multiply(self.resistance[..., a, 1], y, out=self.workspace.temporary)
            out[a] += self.workspace.temporary
        return out

    def apply(self, values):
        """Evaluate both weak equations in the shared residual buffer."""
        chi = self.stream(values[: self.stream_size], out=self.workspace.streams[0])
        psi = self.stream(values[self.stream_size :], out=self.workspace.streams[1])
        return self.variations(chi, psi)

    def apply_into(self, values, out):
        """Apply the weak horizon equations into a separate vector."""
        np.copyto(out, self.apply(values))

    def variations(self, chi, psi):
        """Return both stream variations in the shared work buffer."""
        work = self.workspace
        velocity = self.velocity(chi, out=work.velocity)
        dx, dy = self.gradients(psi, out=work.current)
        np.multiply(self.density, velocity[0], out=work.weighted[0])
        np.subtract(dy, work.weighted[0], out=work.weighted[0])
        np.multiply(self.density, velocity[1], out=work.weighted[1])
        work.weighted[1] += dx
        _scale_into(work.weighted[1], -1.0, work.weighted[1])
        self.resistivity(*work.weighted, out=work.electric)
        self.viscous(velocity, out=work.momentum)
        for component in range(2):
            np.multiply(self.density, work.electric[component], out=work.force_velocity[component])
        self.velocity_adjoint(*work.force_velocity, out=work.coupling)
        work.momentum[:] -= work.coupling
        electric = self._stream_adjoint(*work.electric)
        work.product[: self.stream_size] = work.momentum
        np.copyto(work.product[self.stream_size :].reshape(self.shape[0], -1), electric[:, 1:-1])
        return work.product

    def source(self):
        """Find the forcing from a unit electric stream jump."""
        psi = np.broadcast_to(self.linear, self.shape)
        return -self.variations(np.zeros(self.shape), psi)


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
    """Solve the horizon equations at unit electric flux, then rescale the currents to the
    applied longitudinal field.

    A local inverse slip length at the walls enters through inverse_slip.
    """
    stokes = HorizonStokes(
        problem,
        fields,
        longitudinal_points=longitudinal_points,
        transverse_intervals=transverse_intervals,
        inverse_slip=inverse_slip,
    )
    inverse = _StokesPreconditioner(stokes)
    rhs = stokes.source()
    solution = np.zeros(stokes.size)
    workspace = CGWorkspace.allocate(stokes.size)
    solved = cg_into(
        stokes.apply_into,
        rhs,
        solution,
        workspace,
        precondition_into=inverse.apply_into,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
    )
    info = 0 if solved.converged else 1
    iterations = solved.iterations
    residual = solved.residual_norm
    tolerance = solved.tolerance
    chi = stokes.stream(solution[: stokes.stream_size])
    velocity = stokes.velocity(chi)
    psi = stokes.stream(solution[stokes.stream_size :]) + stokes.linear
    dx, dy = stokes.gradients(psi)
    current = np.array((dy, -dx))
    electric = np.array(stokes.resistivity(*(current - stokes.density * velocity))) / stokes.weights
    g = stokes.grid
    # At unit current, the power dissipated over one period gives the voltage drop
    viscous_power = float(solution[: stokes.stream_size] @ stokes.viscous(velocity))
    electrical_power = float(
        np.sum(stokes.weights * electric * (current - stokes.density * velocity))
    )
    resistance = (viscous_power + electrical_power) / g.length
    if resistance <= 1e-20:
        raise ValueError("A charged strip with conserved uniform momentum has no finite DC flow")
    electric_period = np.mean(electric[0], axis=0)
    mean_field = float(electric_period @ g.integration_weights / g.width)
    mismatch = abs(mean_field / resistance - 1)
    scale = drive / resistance
    current *= scale
    velocity *= scale
    electric *= scale
    heat = 2 * np.pi * problem.parameters.T / problem.parameters.kappa2 * stokes.root * velocity
    heat_stream = (
        2
        * np.pi
        * problem.parameters.T
        / problem.parameters.kappa2
        * (stokes.Px @ chi @ stokes.Py.T)
        * scale
    )
    charge_stream = stokes.Px @ psi @ stokes.Py.T * scale
    section = current[0] @ g.integration_weights
    continuity = float(np.max(abs(g.Dx @ current[0] + current[1] @ g.Dy.T)))
    leakage = float(np.max(abs(current[1, :, [0, -1]])))
    curl = float(np.max(abs(g.Dx @ electric[1] - electric[0] @ g.Dy.T)))
    # Separate the periodic potential from the imposed voltage drop along the channel
    primitive = spectral_primitive(-electric[1], g.y, axis=1)
    mid = len(g.y) // 2
    forcing = drive - electric[0, :, mid]
    modes = np.fft.rfft(forcing)
    modes[0] = 0
    modes[1:] /= 1j * 2 * np.pi * np.arange(1, len(modes)) / g.length
    phi = np.fft.irfft(modes, n=len(g.x))[:, None] + primitive - primitive[:, mid, None]
    return ChargedHorizonResult(
        g,
        phi,
        velocity,
        current,
        heat,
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
        self.stokes = stokes
        basis, g = stokes.basis, stokes.grid
        Dy = stokes.Ly
        Dyy = stokes.Py @ basis.Dyy
        Py = stokes.Py
        weights = g.integration_weights[:, None]
        dx = g.length / len(basis.x)
        conformal = (stokes.parameters.L / stokes.reference.zh) ** 2
        self.factors = []
        density = stokes.parameters.mu / (stokes.parameters.gF2 * stokes.reference.zh)
        c = density / conformal
        for mode in range(len(basis.x) // 2 + 1):
            q = 2 * np.pi * mode / g.length
            strain = Dyy + q * q * Py
            A = (
                dx
                / (stokes.parameters.kappa2 * conformal)
                * (2 * q * q * Dy.T @ (weights * Dy) + 0.5 * strain.T @ (weights * strain))
            )
            K = dx * stokes.parameters.gF2 * (Dy.T @ (weights * Dy) + q * q * Py.T @ (weights * Py))
            A, K = A[1:-1, 1:-1], K[1:-1, 1:-1]
            self.factors.append(
                DenseLU.from_matrix(np.block([[A + c * c * K, -c * K], [-c * K, K]]))
            )
        # The prescribed stream jump has no variation, even at neutrality
        self.flux_diagonal = (
            1.0 if stokes.fixed_heat_flux else g.length * stokes.parameters.gF2 * c * c / g.width
        )
        self.transform = RealFourier.allocate(stokes.shape[0])
        self.physical = np.empty((stokes.shape[0], 2 * (stokes.shape[1] - 2)))
        self.modes = np.empty_like(self.physical)
        self.solved = np.empty_like(self.physical)

    def apply_into(self, values, out):
        s = self.stokes
        columns = s.shape[1] - 2
        self.physical[:, :columns] = values[: s.interior_size].reshape(s.shape[0], columns)
        self.physical[:, columns:] = values[s.stream_size :].reshape(s.shape[0], columns)
        self.transform.forward_into(self.physical, self.modes)
        for packed in range(s.shape[0]):
            self.factors[(packed + 1) // 2].solve_into(self.modes[packed], self.solved[packed])
        self.transform.inverse_into(self.solved, self.physical)
        np.copyto(out[: s.interior_size].reshape(s.shape[0], columns), self.physical[:, :columns])
        out[s.interior_size] = float(values[s.interior_size]) / self.flux_diagonal
        np.copyto(out[s.stream_size :].reshape(s.shape[0], columns), self.physical[:, columns:])


@njit(cache=True)
def _stream_into(values, linear, out, interior_size):
    nx, ny = out.shape
    jump = values[interior_size] if len(values) > interior_size else 0.0
    for i in range(nx):
        for j in range(ny):
            out[i, j] = jump * linear[j]
            if 0 < j < ny - 1:
                out[i, j] += values[i * (ny - 2) + j - 1]


def spectral_primitive(values, nodes, *, axis):
    """Integrate Chebyshev samples along the given axis, with zero primitive at the first node."""
    values = np.moveaxis(values, axis, 0)
    coefficients = dct(values, type=1, axis=0) / (len(nodes) - 1)
    coefficients[[0, -1]] *= 0.5
    coefficients *= ((-1.0) ** np.arange(len(nodes))).reshape((-1,) + (1,) * (values.ndim - 1))
    primitive = np.polynomial.chebyshev.chebint(coefficients, scl=(nodes[-1] - nodes[0]) / 2)
    x = 2 * (nodes - nodes[0]) / (nodes[-1] - nodes[0]) - 1
    result = np.moveaxis(np.polynomial.chebyshev.chebval(x, primitive), -1, 0)
    result -= result[0].copy()
    return np.moveaxis(result, 0, axis)


@njit(cache=True)
def _array_sum(values):
    total = 0.0
    for i in range(values.size):
        total += values.flat[i]
    return total
