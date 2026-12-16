"""Static Einstein–Maxwell solve with insulating branes and optional wall axions.

Fields are modal coefficients in (field,r,x,y) order, and the even radial basis sets the
horizon value. We fix the boundary source and the physical wall.
"""

from dataclasses import replace
from math import isfinite, sqrt
from typing import NamedTuple

import numpy as np

from . import layout
from ._bulk import BulkOperator
from .linalg import operator, right_gmres
from .parameters import Parameters
from .preconditioning import RNPreconditioner
from .reference import RNReference
from .wall_axion import freeze_walls, subtract_junction


class Fields(NamedTuple):
    """Eight contiguous arrays of metric and electric coefficients."""

    bulk: np.ndarray

    @classmethod
    def zeros(cls, grid):
        """Allocate zero modal corrections to the reference brane."""
        return cls(np.zeros((layout.FIELD_COUNT, len(grid.r), len(grid.x), len(grid.y))))


class EquilibriumResult(NamedTuple):
    fields: Fields
    converged: bool
    reason: str
    residual_norm: float
    history: np.ndarray


class ChannelProblem:
    """Assemble the real residual and its split complex-step Jacobian products."""

    def __init__(self, grid, parameters=None):
        """Prepare the collocation operator and interface scalings.

        :param grid: Modal equilibrium grid.
        :param parameters: Physical sources and couplings, defaulting to a neutral brane.
        """
        self.grid = grid
        self.parameters = replace(parameters or Parameters(mu=0))
        self.reference = RNReference.from_parameters(self.parameters)
        self.bulk_operator = BulkOperator(self)
        self.bulk_shape = (layout.FIELD_COUNT, len(grid.r), len(grid.x), len(grid.y))
        self.size = int(np.prod(self.bulk_shape))
        self.newton_iterate = None
        self.wall_linearizations = None
        self.interface_scale = np.ones((layout.FIELD_COUNT, 1, 1))
        self.interface_scale[layout.RADIAL_SHIFTS, ...] /= self.reference.zh

    def _match_patch_interfaces(self, coefficients, rows):
        """At patch crossings the radial conditions replace the transverse jumps.

        :param coefficients: Modal fields in checkpoint order.
        :param rows: Equation array whose duplicate trace rows are replaced in place.
        """
        grid = self.grid
        radial_values, radial_derivative = grid.radial.V, grid.D_r
        transverse_values, transverse_derivative = grid.transverse.V, grid.transverse.D
        for left, right in grid.transverse.interfaces:
            for target, matrix in ((left, transverse_values), (right, transverse_derivative)):
                jump = coefficients @ (matrix[left] - matrix[right])
                rows[:, :-1, :, target] = self.interface_scale * (radial_values[:-1] @ jump)
        columns = coefficients.reshape(layout.FIELD_COUNT, len(grid.r), -1)
        for left, right in grid.radial.interfaces:
            for target, matrix in ((left, radial_values), (right, radial_derivative)):
                jump = (matrix[left] - matrix[right]) @ columns
                face = (
                    jump.reshape(layout.FIELD_COUNT, len(grid.x), len(grid.y)) @ transverse_values.T
                )
                rows[:, target] = self.interface_scale * face

    def _assemble_equations(self, values, out, *, linearized):
        """Assemble bulk, interface, wall and source conditions.

        :param values: Modal coefficients or a Newton direction.
        :param out: Destination for all residual rows.
        :param linearized: Evaluate the Jacobian at the stored iterate.
        :returns: The supplied output with all equation rows filled.
        """
        coefficients = values.reshape(self.bulk_shape)
        rows = out.reshape(self.bulk_shape)
        self.bulk_operator.apply(coefficients, rows, self.newton_iterate if linearized else None)
        self._match_patch_interfaces(coefficients, rows)
        if self.parameters.kw:
            frozen = self.wall_linearizations if linearized else None
            subtract_junction(self, Fields(coefficients), rows, frozen=frozen)
        if self.parameters.mu == 0:
            np.copyto(rows[layout.LOG_V], coefficients[layout.LOG_V])
        return out

    def residual_into(self, values, out):
        """Write the nonlinear collocation residual into the supplied output and return it."""
        return self._assemble_equations(values, out, linearized=False)

    def residual(self, fields):
        """Return the assembled equilibrium residual as a new flat vector."""
        return self.residual_into(fields.bulk, np.empty(self.size))

    def set_linearization(self, values):
        """Borrow the current iterate until GMRES finishes, before the line search updates it.

        :param values: Modal coefficients retained by reference during the linear solve.
        """
        self.newton_iterate = values.reshape(self.bulk_shape)
        if self.parameters.kw:
            self.wall_linearizations = freeze_walls(self, Fields(self.newton_iterate))

    def jvp_into(self, direction, out):
        """Differentiate the real fields before adding the imaginary perturbation.

        :param direction: Perturbation in modal coefficient space.
        :param out: Destination for the linearized equations.
        :returns: The output array containing the Jacobian product.
        :raises ValueError: If the linearization point has not been set.
        """
        if self.newton_iterate is None:
            raise ValueError("Set the Newton iterate before applying its Jacobian")
        return self._assemble_equations(direction, out, linearized=True)


def solve_equilibrium(
    problem, fields, *, tolerance, max_steps, restart, cycles, callback, recycled=False
):
    """Backtrack on the Euclidean residual norm and stop on the largest assembled defect.

    :param problem: Newton problem including the equilibrium operator.
    :param fields: Initial modal coefficients, updated in place.
    :param tolerance: Stopping threshold on the maximum absolute defect.
    :param max_steps: Maximum number of Newton corrections.
    :param restart: Krylov directions per restart.
    :param cycles: Maximum Krylov cycles per Newton correction.
    :param callback: Optional function receiving step index, new maximum defect, Krylov count,
        damping and live fields after an accepted step.
    :param recycled: Carry Krylov directions between steps and allow inexact corrections.
    :returns: Last iterate, convergence flag, termination reason, maximum defect and step history.
    """
    inverse = None
    recycled_directions = [] if recycled else None
    jacobian = operator(problem.size, problem.jvp_into)
    vector = fields.bulk.reshape(-1)
    residual = problem.residual(fields)
    trial = np.empty_like(vector)
    history = []
    merit_history = []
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
        if len(merit_history) >= 4 and merit > (1 - 1e-4) * merit_history[-4]:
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
            outer=recycled_directions,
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
            merit_history.append(merit)

    return EquilibriumResult(
        fields, maximum <= tolerance, reason, maximum, np.asarray(history).reshape(-1, 5)
    )
