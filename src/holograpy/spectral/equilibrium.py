"""Static Einstein–Maxwell solve with insulating branes and optional wall axions.

Fields are modal coefficients in (field,r,x,y) order, and the even radial basis sets the
horizon value. We fix the boundary source and the physical wall.
"""

from dataclasses import replace
from math import isfinite, sqrt
from typing import NamedTuple

import numpy as np

from ._bulk import DisplacementBulk
from .batched_bulk import BatchedDisplacementBulk
from .linalg import operator, right_gmres
from .parameters import Parameters
from .preconditioning import RNPreconditioner
from .wall_axion import freeze_walls, subtract_junction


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
        self.interface_scale = np.ones((8, 1, 1))
        self.interface_scale[4:6] /= self.reference.zh

    def _match(self, coefficients, rows):
        """At patch crossings the radial conditions replace the transverse jumps."""
        g = self.grid
        V, W, R, _, Y, _, _ = g.real_matrices
        for j, k in g.transverse_interfaces:
            for target, matrix in ((j, W), (k, Y)):
                jump = coefficients @ (matrix[j] - matrix[k])
                rows[:, :-1, :, target] = self.interface_scale * (V[:-1] @ jump)
        columns = coefficients.reshape(8, len(g.r), -1)
        for j, k in g.radial_interfaces:
            for target, matrix in ((j, V), (k, R)):
                jump = (matrix[j] - matrix[k]) @ columns
                face = jump.reshape(8, len(g.x), len(g.y)) @ W.T
                rows[:, target] = self.interface_scale * face

    def residual_into(self, values, out):
        """Write the bulk, patch-matching and boundary equations into out."""
        coefficients = values.reshape(self.bulk_shape)
        rows = out.reshape(self.bulk_shape)
        self.bulk_operator.residual_into(coefficients, rows)
        self._match(coefficients, rows)
        if self.parameters.kw:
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
        if self.parameters.kw:
            self.walls = freeze_walls(self, Fields(self.current))

    def jvp_into(self, direction, out):
        """Add the imaginary perturbation only after differentiating the real fields."""
        direction = direction.reshape(self.bulk_shape)
        self.bulk_operator.linearized_residual_into(direction, self.complex_rows)
        np.multiply(self.complex_rows.reshape(-1).imag, 1e30, out=out)
        rows = out.reshape(self.bulk_shape)
        self._match(direction, rows)
        if self.parameters.kw:
            subtract_junction(self, Fields(direction), rows, frozen=self.walls)
        if self.parameters.mu == 0:
            np.copyto(rows[7], direction[7])
        return out


def solve_equilibrium(
    problem, fields, *, tolerance, max_steps, restart, cycles, callback, recycled=False
):
    """Backtrack on the L2 residual and stop on the largest assembled defect."""
    inverse = None
    outer = [] if recycled else None
    jacobian = operator(problem.size, problem.jvp_into)
    vector = fields.bulk.reshape(-1)
    residual = problem.residual(fields)
    trial = np.empty_like(vector)
    history = []
    merits = []
    maximum = np.max(np.abs(residual))
    merit = np.linalg.norm(residual)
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
        if inverse is None:
            inverse = operator(problem.size, RNPreconditioner(problem).precondition_into)
        linear = right_gmres(
            jacobian,
            rhs,
            inverse,
            restart=min(restart, problem.size),
            cycles=cycles,
            rtol=min(1e-2, max(1e-8, 0.1 * sqrt(maximum))),
            atol=0.01 * tolerance,
            outer=outer,
        )
        correction, iterations, linear_norm, _ = linear
        history.append([iteration, maximum, iterations, linear_norm, 0.0])
        if not np.isfinite(correction).all() or not isfinite(linear_norm):
            reason = "nonfinite linear correction"
            break
        if not linear.converged and (not recycled or iterations == 0):
            reason = "GMRES: iteration limit"
            break

        damping = 1.0
        for _ in range(18 if recycled else 14):
            np.multiply(correction, damping, out=trial)
            trial += vector
            try:
                problem.residual_into(trial, residual)
                trial_merit = np.linalg.norm(residual)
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
        maximum = np.max(np.abs(residual))
        history[-1][-1] = damping
        if callback is not None:
            callback(iteration, maximum, iterations, damping, fields)
        if recycled:
            merits.append(merit)

    return EquilibriumResult(
        fields, maximum <= tolerance, reason, maximum, np.asarray(history).reshape(-1, 5)
    )
