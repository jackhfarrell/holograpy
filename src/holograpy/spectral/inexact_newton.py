"""Newton steps with recycled Krylov directions and an unscaled residual check."""

import logging

import numpy as np

from .equilibrium import _newton
from .linalg import GMRESWorkspace, gmres_into
from .preconditioning import RecycledPreconditioner, RNPreconditioner

logger = logging.getLogger(__name__)


def solve_recycled(
    problem,
    fields,
    *,
    tolerance=1e-6,
    max_steps=40,
    inner=24,
    linear_rounds=10,
    linear_fraction=0.5,
    callback=None,
):
    """Solve each Newton correction with up to linear_rounds GMRES cycles of inner
    directions.

    A cycle ends the linear solve once the residual of the original equations falls by
    linear_fraction. Between cycles, the inverse keeps the least amplified Krylov
    directions, and the Newton stopping test uses the largest unscaled residual. The
    callback runs after each accepted Newton step.
    """
    if not 0 < linear_fraction < 1:
        raise ValueError("The inexact linear fraction must lie between zero and one")
    workspace = inverse = None

    def solve_linear(rhs, correction, maximum, merit, iteration):
        nonlocal workspace, inverse
        if linear_rounds <= 0 or inner <= 0:
            return 0, merit, "iteration limit"
        if workspace is None:
            inverse = RecycledPreconditioner(RNPreconditioner(problem), rank=6)
            workspace = GMRESWorkspace.allocate(problem.size, inner, basis_dtype=np.float32)
        iterations = 0
        for cycle in range(linear_rounds):
            inverse.prepare(problem)
            result = gmres_into(
                problem.jvp_into,
                rhs,
                correction,
                workspace,
                precondition_into=inverse.precondition_into,
                rtol=max(1e-10, 0.1 ** (cycle + 1)),
                atol=0.1 * tolerance,
                maxiter=inner,
            )
            iterations += result.iterations
            linear_norm = result.residual_norm
            logger.debug(
                "Newton step %d, cycle %d, %d GMRES iterations, residual %.3g (relative %.3g)",
                iteration,
                cycle,
                iterations,
                linear_norm,
                linear_norm / merit,
            )
            if not result.converged and result.reason != "iteration limit":
                return iterations, linear_norm, result.reason
            inverse.remember(workspace, result.iterations)
            if linear_norm <= max(linear_fraction * merit, 0.25 * tolerance):
                break
        return iterations, linear_norm, None

    return _newton(
        problem,
        fields,
        solve_linear,
        tolerance,
        max_steps,
        callback,
        max_trials=18,
        check_stagnation=True,
    )
