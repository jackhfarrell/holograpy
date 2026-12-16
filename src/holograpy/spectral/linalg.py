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
        return np.isfinite(self.residual_norm) and self.residual_norm <= self.tolerance


def operator(size, apply_into):
    """Give SciPy an independent vector even when the physics reuses work arrays."""

    def apply(x):
        out = np.empty(size)
        apply_into(x, out)
        return out

    return LinearOperator((size, size), matvec=apply, dtype=float)


def right_gmres(A, rhs, M, *, restart, cycles, rtol, atol, outer=None):
    """Minimize the residual of A x = rhs by solving for x = M w."""
    norm = np.linalg.norm(rhs)
    tolerance = max(atol, rtol * norm)
    iterations = 0
    if norm <= tolerance or min(cycles, restart) <= 0:
        return LinearResult(np.zeros_like(rhs), 0, norm, tolerance)
    composed = A @ M

    def count(_):
        nonlocal iterations
        iterations += 1

    if outer is None:
        w, _ = gmres(
            composed,
            rhs,
            rtol=rtol,
            atol=atol,
            restart=restart,
            maxiter=cycles,
            callback=count,
            callback_type="pr_norm",
        )
        x = M @ w
        norm = np.linalg.norm(rhs - A @ x)
    else:
        # LGMRES calls back once per cycle, so count the nonzero Arnoldi products
        # directly and include the recycled directions in the restart budget
        def product(v):
            if not v.any():
                return np.zeros_like(v)
            count(v)
            return composed @ v

        matrix = LinearOperator(A.shape, matvec=product, dtype=float)
        x = np.zeros_like(rhs)
        residual = rhs
        for _ in range(cycles):
            # Only directions survive a change of Jacobian
            dw, _ = lgmres(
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
            x += M @ dw
            residual = rhs - A @ x
            norm = np.linalg.norm(residual)
            if norm <= tolerance or not np.isfinite(norm):
                break
    return LinearResult(x, iterations, norm, tolerance)


def conjugate_gradient(A, rhs, M, *, rtol, atol, maxiter):
    """Check the weak equations independently of the recursive CG residual."""
    tolerance = max(atol, rtol * np.linalg.norm(rhs))
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    x, info = cg(A, rhs, M=M, rtol=rtol, atol=atol, maxiter=maxiter, callback=count)
    residual = rhs - A @ x
    if info == 0 and np.linalg.norm(residual) > tolerance and iterations < maxiter:
        # At high order, differentiating the sum can bury the small correction in roundoff
        dx, _ = cg(
            A,
            residual,
            M=M,
            rtol=0,
            atol=tolerance / 10,
            maxiter=maxiter - iterations,
            callback=count,
        )
        residual -= A @ dx
        x += dx
    return LinearResult(x, iterations, np.linalg.norm(residual), tolerance)
