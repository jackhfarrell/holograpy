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
from .linalg import GMRESWorkspace, _norm, gmres_into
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
    from .preconditioning import RNPreconditioner

    restart = min(restart, problem.size)
    krylov = inverse = None

    def solve_linear(rhs, correction, maximum, merit, iteration):
        nonlocal krylov, inverse
        if krylov is None:
            inverse = RNPreconditioner(problem)
            krylov = GMRESWorkspace.allocate(problem.size, restart)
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
        failure = None if result.converged else result.reason
        return result.iterations, result.residual_norm, failure

    return _newton(problem, fields, solve_linear, tolerance, max_steps, callback, max_trials=14)


def _newton(
    problem,
    fields,
    solve_linear,
    tolerance,
    max_steps,
    callback,
    *,
    max_trials,
    check_stagnation=False,
):
    vector = fields.bulk.reshape(-1)
    residual = problem.residual(fields)
    correction = np.empty_like(vector)
    trial = np.empty_like(vector)
    history = []
    merits = []
    maximum = _max_abs(residual)
    merit = _norm(residual)
    while True:
        iteration = len(history)
        if not isfinite(merit):
            reason = "nonfinite Newton residual"
            break
        if maximum <= tolerance:
            reason = "assembled tolerance"
            break
        if len(merits) >= 4 and merit > (1 - 1e-4) * merits[-4]:
            reason = "Newton merit stagnated across three accepted steps"
            break
        if iteration >= max_steps:
            reason = "maximum Newton steps"
            break

        problem.set_linearization(vector)
        rhs = np.negative(residual, out=residual)
        correction.fill(0)
        iterations, linear_norm, failure = solve_linear(rhs, correction, maximum, merit, iteration)
        history.append([iteration, maximum, iterations, linear_norm, 0.0])
        if not isfinite(_max_abs(correction)):
            reason = "nonfinite linear correction"
            break
        if failure:
            reason = f"GMRES: {failure}"
            break

        damping = 1.0
        for _ in range(max_trials):
            _trial_into(vector, correction, damping, trial)
            try:
                problem.residual_into(trial, residual)
                trial_merit = _norm(residual)
            except (ZeroDivisionError, OverflowError, np.linalg.LinAlgError):
                trial_merit = np.inf
            if trial_merit <= (1 - 1e-4 * damping) * merit:
                break
            damping *= 0.5
        else:
            reason = "Newton line search stalled"
            break

        np.copyto(vector, trial)
        merit = trial_merit
        maximum = _max_abs(residual)
        history[-1][-1] = damping
        if callback is not None:
            callback(iteration, maximum, iterations, damping, fields)
        if check_stagnation:
            merits.append(merit)

    problem.set_linearization(vector)
    return EquilibriumResult(
        fields, maximum <= tolerance, reason, maximum, np.asarray(history).reshape(-1, 5)
    )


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
