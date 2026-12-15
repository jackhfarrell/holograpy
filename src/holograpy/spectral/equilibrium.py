"""Static Einstein–Maxwell solve with insulating branes and optional wall axions.

Fields are modal coefficients in (field,r,x,y) order, and the even radial basis sets the
horizon value. We fix the boundary source and the physical wall.
"""

from dataclasses import replace
from math import isfinite, sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

from ._bulk import DisplacementBulk
from .batched_bulk import BatchedDisplacementBulk
from .parameters import Parameters


class Fields(NamedTuple):
    """Eight contiguous arrays of metric and electric coefficients."""

    bulk: np.ndarray

    @classmethod
    def zeros(cls, grid):
        """Start with all eight corrections to the reference brane set to zero."""
        return cls(np.zeros((8, len(grid.r), len(grid.x), len(grid.y))))


class EquilibriumResult(NamedTuple):
    fields: Fields
    converged: bool
    reason: str
    residual_norm: float
    history: np.ndarray


class ChannelProblem:
    """Assemble the real residual and its split complex-step Jacobian products."""

    def __init__(self, grid, parameters=None, *, linearization=True, batched_jets=False):
        self.grid = grid
        self.parameters = replace(parameters or Parameters(mu=0))
        if batched_jets:
            self.bulk_operator = BatchedDisplacementBulk(grid, self.parameters)
        else:
            self.bulk_operator = DisplacementBulk(
                grid, self.parameters, linearization=linearization
            )
        self.reference = self.bulk_operator.reference
        self.bulk_shape = (8, len(grid.r), len(grid.x), len(grid.y))
        self.size = int(np.prod(self.bulk_shape))
        self.current = np.empty(self.bulk_shape) if linearization else None
        self.complex_rows = np.empty(self.bulk_shape, complex) if linearization else None
        self.interface = (
            np.empty((len(grid.r), len(grid.x))),
            np.empty((len(grid.x), len(grid.y))),
        )

    def _match(self, coefficients, rows):
        g = self.grid
        matrices = g.real_matrices
        _match_into(
            coefficients,
            rows,
            matrices[0],
            matrices[1],
            matrices[2],
            matrices[4],
            g.radial_interfaces,
            g.transverse_interfaces,
            self.reference.zh,
            *self.interface,
        )

    def residual_into(self, values, out):
        """Write the bulk, patch-matching and boundary equations into out."""
        coefficients = values.reshape(self.bulk_shape)
        rows = out.reshape(self.bulk_shape)
        self.bulk_operator.residual_into(coefficients, rows)
        self._match(coefficients, rows)
        if self.parameters.kw:
            from .wall_axion import subtract_junction

            subtract_junction(self, Fields(coefficients), rows)
        if self.parameters.mu == 0:
            np.copyto(rows[7], coefficients[7])
        return out

    def residual(self, fields):
        return self.residual_into(fields.bulk, np.empty(self.size))

    def set_linearization(self, values):
        """Freeze the background for the next Jacobian products."""
        np.copyto(self.current, values.reshape(self.bulk_shape))
        self.bulk_operator.freeze_linearization(self.current)

    def jvp_into(self, direction, out):
        """Add the imaginary perturbation only after differentiating the real fields."""
        direction = direction.reshape(self.bulk_shape)
        self.bulk_operator.linearized_residual_into(direction, self.complex_rows)
        _imaginary_into(self.complex_rows.reshape(-1), out, 1e30)
        rows = out.reshape(self.bulk_shape)
        self._match(direction, rows)
        if self.parameters.kw:
            from .wall_axion import subtract_junction

            perturbed = self.current + 1j * 1e-30 * direction
            subtract_junction(self, Fields(perturbed), rows, imaginary_scale=1e30)
        if self.parameters.mu == 0:
            np.copyto(rows[7], direction[7])
        return out


def solve_equilibrium(problem, fields, *, tolerance, max_steps, restart, cycles, callback):
    """Backtrack on the L2 residual and stop on the largest assembled defect."""
    from .linalg import GMRESWorkspace, gmres_into
    from .preconditioning import RNPreconditioner

    vector = fields.bulk.reshape(-1)
    residual = np.empty(problem.size)
    trial_residual = np.empty(problem.size)
    rhs = np.empty(problem.size)
    correction = np.empty(problem.size)
    trial = np.empty(problem.size)
    history = np.empty((max_steps, 5))
    restart = min(restart, problem.size)
    krylov = GMRESWorkspace.allocate(problem.size, restart)
    inverse = RNPreconditioner(problem)
    reason, count = "maximum Newton steps", 0
    problem.residual_into(vector, residual)
    for iteration in range(max_steps + 1):
        maximum = _max_abs(residual)
        if maximum <= tolerance:
            reason = "assembled tolerance"
            break
        if iteration == max_steps:
            break
        problem.set_linearization(vector)
        np.negative(residual, out=rhs)
        correction.fill(0)
        result = gmres_into(
            problem.jvp_into,
            rhs,
            correction,
            krylov,
            precondition_into=inverse.precondition_into,
            rtol=min(1e-2, max(1e-8, 0.1 * sqrt(maximum))),
            atol=0.01 * tolerance,
            maxiter=cycles * restart,
        )
        if not result.converged:
            reason = "Krylov stagnation"
            history[count] = iteration, maximum, result.iterations, result.residual_norm, 0.0
            count += 1
            break
        # Accept a Newton step only if it reduces the nonlinear residual in L2
        damping = 1.0
        merit = _l2_norm(residual)
        accepted = False
        for _ in range(14):
            _trial_into(vector, correction, damping, trial)
            problem.residual_into(trial, trial_residual)
            trial_norm = _max_abs(trial_residual)
            trial_merit = _l2_norm(trial_residual)
            if isfinite(trial_norm) and trial_merit <= (1 - 1e-4 * damping) * merit:
                np.copyto(vector, trial)
                np.copyto(residual, trial_residual)
                accepted = True
                break
            damping *= 0.5
        history[count] = iteration, maximum, result.iterations, result.residual_norm, damping
        count += 1
        if callback:
            callback(iteration, maximum, result.iterations, damping, fields)
        if not accepted:
            reason = "Newton line search stalled"
            break
    maximum = _max_abs(residual)
    problem.set_linearization(vector)
    return EquilibriumResult(fields, maximum <= tolerance, reason, maximum, history[:count].copy())


@njit(cache=True)
def _imaginary_into(values, out, scale):
    for i in range(len(values)):
        out[i] = values[i].imag * scale


@njit(cache=True)
def _trial_into(base, correction, damping, out):
    for i in range(len(base)):
        out[i] = base[i] + damping * correction[i]


@njit(cache=True)
def _max_abs(values):
    largest = 0.0
    for v in values:
        if not np.isfinite(v):
            return np.inf
        largest = max(largest, abs(v))
    return largest


@njit(cache=True)
def _match_into(
    fields,
    rows,
    V,
    W,
    R,
    Y,
    radial_interfaces,
    transverse_interfaces,
    zh,
    radial_face,
    transverse_face,
):
    nf, nr, nx, ny = fields.shape
    for face in range(len(transverse_interfaces)):
        j, k = transverse_interfaces[face]
        for field in range(nf):
            scale = 1 / zh if field == 4 or field == 5 else 1.0
            for derivative in range(2):
                matrix = W if derivative == 0 else Y
                for ir in range(nr):
                    for ix in range(nx):
                        value = 0.0
                        for iy in range(ny):
                            value += fields[field, ir, ix, iy] * (matrix[j, iy] - matrix[k, iy])
                        radial_face[ir, ix] = value
                target = j if derivative == 0 else k
                for ir in range(nr - 1):
                    for ix in range(nx):
                        value = 0.0
                        for q in range(nr):
                            value += V[ir, q] * radial_face[q, ix]
                        rows[field, ir, ix, target] = scale * value
    for face in range(len(radial_interfaces)):
        j, k = radial_interfaces[face]
        for field in range(nf):
            scale = 1 / zh if field == 4 or field == 5 else 1.0
            for derivative in range(2):
                matrix = V if derivative == 0 else R
                for ix in range(nx):
                    for iy in range(ny):
                        value = 0.0
                        for ir in range(nr):
                            value += (matrix[j, ir] - matrix[k, ir]) * fields[field, ir, ix, iy]
                        transverse_face[ix, iy] = value
                target = j if derivative == 0 else k
                for ix in range(nx):
                    for iy in range(ny):
                        value = 0.0
                        for q in range(ny):
                            value += transverse_face[ix, q] * W[iy, q]
                        rows[field, target, ix, iy] = scale * value


@njit(cache=True)
def _l2_norm(values):
    total = 0.0
    for value in values:
        total += value * value
    return np.sqrt(total)
