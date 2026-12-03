"""Newton steps with recycled Krylov directions and an unscaled residual check."""

import logging

import numpy as np

from .equilibrium import EquilibriumResult, Fields
from .linalg import GMRESWorkspace, gmres_into

logger = logging.getLogger(__name__)


def solve_recycled(
    problem,
    fields,
    inverse,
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
    vector = fields.bulk.ravel()
    rows = problem.residual(fields)
    history, merits = [], []
    direction = np.empty(problem.size)
    reason = "maximum Newton steps"
    workspace = None
    for iteration in range(max_steps):
        maximum = float(np.max(abs(rows)))
        if maximum <= tolerance:
            reason = "assembled tolerance"
            break
        problem.set_linearization(vector)
        inverse.prepare(problem)
        calls = [0]

        def apply(values, out):
            problem.jvp_into(values, out)
            calls[0] += 1
            return out

        rhs = -rows
        merit = np.linalg.norm(rows)
        if workspace is None:
            # A single-precision basis halves the memory of the stored directions
            workspace = GMRESWorkspace.allocate(problem.size, inner, basis_dtype=np.float32)
        direction.fill(0)
        for cycle in range(linear_rounds):
            result = gmres_into(
                apply,
                rhs,
                direction,
                workspace,
                precondition_into=inverse.precondition_into,
                rtol=max(1e-10, 0.1 ** (cycle + 1)),
                atol=0.1 * tolerance,
                maxiter=inner,
            )
            linear_norm = result.residual_norm
            logger.debug(
                "Newton step %d, cycle %d, %d Jacobian products, residual %.3g (relative %.3g)",
                iteration,
                cycle,
                calls[0],
                linear_norm,
                linear_norm / merit,
            )
            if linear_norm <= max(linear_fraction * merit, 0.25 * tolerance):
                break
            if cycle + 1 < linear_rounds:
                inverse.remember(workspace, result.iterations)
                inverse.prepare(problem)
        inverse.remember(workspace, result.iterations)
        if not np.isfinite(direction).all():
            reason = "nonfinite linear correction"
            break
        damping = 1.0
        accepted = False
        for _ in range(18):
            trial = Fields((vector + damping * direction).reshape(problem.bulk_shape))
            try:
                trial_rows = problem.residual(trial)
                trial_merit = np.linalg.norm(trial_rows)
            except (ZeroDivisionError, OverflowError, np.linalg.LinAlgError):
                trial_merit = np.inf
            if np.isfinite(trial_merit) and trial_merit < (1 - 1e-4 * damping) * merit:
                np.copyto(vector, trial.bulk.ravel())
                rows = trial_rows
                accepted = True
                break
            damping *= 0.5
        history.append([iteration, maximum, calls[0], linear_norm, damping])
        if not accepted:
            reason = "Newton line search stalled"
            break
        if callback is not None:
            callback(iteration, float(np.max(abs(rows))), calls[0], damping, fields)
        merits.append(float(np.linalg.norm(rows)))
        if len(merits) >= 4 and merits[-1] > (1 - 1e-4) * merits[-4]:
            reason = "Newton merit stagnated across three accepted steps"
            break
    maximum = float(np.max(abs(rows)))
    if maximum <= tolerance:
        reason = "assembled tolerance"
    return EquilibriumResult(fields, maximum <= tolerance, reason, maximum, np.asarray(history))
