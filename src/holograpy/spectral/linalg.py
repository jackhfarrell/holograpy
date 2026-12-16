"""Matrix-free SciPy solves with residuals in the original equations."""

from typing import NamedTuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, gmres, lgmres


class LinearResult(NamedTuple):
    solution: np.ndarray
    iterations: int
    residual_norm: float
    tolerance: float

    @property
    def converged(self):
        """Check that the measured residual norm is finite and within tolerance."""
        return np.isfinite(self.residual_norm) and self.residual_norm <= self.tolerance


def operator(size, apply_into):
    """Give SciPy an independent vector even when the physics reuses work arrays.

    :param size: Number of scalar unknowns.
    :param apply_into: Function filling its second argument with the operator product.
    :returns: Square SciPy linear operator.
    """

    def apply(x):
        """Evaluate one matrix-free product."""
        out = np.empty(size)
        apply_into(x, out)
        return out

    return LinearOperator((size, size), matvec=apply, dtype=float)


def right_gmres(matrix_operator, rhs, preconditioner, *, restart, cycles, rtol, atol, outer=None):
    """Minimize the residual of A x = rhs by solving for x = M w.

    :param matrix_operator: Linear map in the original variables.
    :param rhs: Right-hand side of the linear system.
    :param preconditioner: Approximate inverse applied on the right.
    :param restart: Maximum Krylov dimension per cycle.
    :param cycles: Maximum number of cycles.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param outer: Optional mutable list of LGMRES directions retained across solves.
    :returns: Solution, iteration count, true residual norm and stopping tolerance.
    """
    norm = np.linalg.norm(rhs)
    tolerance = max(atol, rtol * norm)
    iterations = 0
    if norm <= tolerance or min(cycles, restart) <= 0:
        return LinearResult(np.zeros_like(rhs), 0, norm, tolerance)
    composed = matrix_operator @ preconditioner

    def count_iteration(_):
        """Count one inner GMRES iteration from the SciPy residual callback."""
        nonlocal iterations
        iterations += 1

    if outer is None:
        preconditioned_solution, _ = gmres(
            composed,
            rhs,
            rtol=rtol,
            atol=atol,
            restart=restart,
            maxiter=cycles,
            callback=count_iteration,
            callback_type="pr_norm",
        )
        solution = preconditioner @ preconditioned_solution
        norm = np.linalg.norm(rhs - matrix_operator @ solution)
    else:
        # LGMRES calls back once per cycle, so count the nonzero Arnoldi products
        # directly and include the recycled directions in the restart budget
        def counted_product(v):
            """Count nonzero operator products for the recycled solve."""
            if not v.any():
                return np.zeros_like(v)
            count_iteration(v)
            return composed @ v

        matrix = LinearOperator(matrix_operator.shape, matvec=counted_product, dtype=float)
        solution = np.zeros_like(rhs)
        residual = rhs
        for _ in range(cycles):
            # Only directions survive a change of Jacobian
            correction, _ = lgmres(
                matrix,
                residual,
                rtol=0,
                atol=tolerance,
                maxiter=1,
                inner_m=restart - len(outer),
                outer_k=min(3, restart - 1),
                outer_v=outer,
                store_outer_Av=False,
                prepend_outer_v=True,
            )
            solution += preconditioner @ correction
            residual = rhs - matrix_operator @ solution
            norm = np.linalg.norm(residual)
            if norm <= tolerance or not np.isfinite(norm):
                break
    return LinearResult(solution, iterations, norm, tolerance)


def conjugate_gradient(matrix_operator, rhs, preconditioner, *, rtol, atol, maxiter):
    """Check the weak equations independently of the recursive CG residual.

    :param matrix_operator: Symmetric positive definite operator.
    :param rhs: Right-hand side in the weak basis.
    :param preconditioner: Approximate inverse for conjugate gradients.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param maxiter: Maximum conjugate-gradient iterations.
    :returns: Solution, iteration count, true residual norm and stopping tolerance.
    """
    tolerance = max(atol, rtol * np.linalg.norm(rhs))
    iterations = 0

    def count_iteration(_):
        """Count one completed conjugate-gradient iteration."""
        nonlocal iterations
        iterations += 1

    solution, info = cg(
        matrix_operator,
        rhs,
        M=preconditioner,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        callback=count_iteration,
    )
    residual = rhs - matrix_operator @ solution
    if info == 0 and np.linalg.norm(residual) > tolerance and iterations < maxiter:
        # At high order, differentiating the sum can bury the small correction in roundoff
        correction, _ = cg(
            matrix_operator,
            residual,
            M=preconditioner,
            rtol=0,
            atol=tolerance / 10,
            maxiter=maxiter - iterations,
            callback=count_iteration,
        )
        residual -= matrix_operator @ correction
        solution += correction
    return LinearResult(solution, iterations, np.linalg.norm(residual), tolerance)
