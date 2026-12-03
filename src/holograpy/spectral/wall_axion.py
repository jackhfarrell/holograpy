"""Massless wall scalar with fixed gradient chi=kw*x+psi.

At each trial geometry, we solve the linear Dirichlet problem on the induced wall metric,
and the stress uses K_ab=L*(chi_a chi_b-h_ab |dchi|²/4).
"""

from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve

from .warped import height_jets


class WallSolution(NamedTuple):
    horizon_gradient: np.ndarray
    covariant_stress: np.ndarray
    scaled_rows: np.ndarray
    scalar_residual: float


def scalar_stress(metric, gradient, L):
    """Evaluate the scalar contribution to the junction condition from the induced metric and
    the scalar gradient along the wall.
    """
    dual = np.linalg.solve(metric, gradient[..., None])[..., 0]
    norm = np.sum(gradient * dual, axis=-1)
    return L * (
        gradient[..., :, None] * gradient[..., None, :] - metric * norm[..., None, None] / 4
    )


def solve_wall(problem, fields, side):
    """Solve the anchored scalar on one wall and return its horizon gradient, junction
    stress and residual, with side=0 for the lower wall and side=-1 for the upper wall.
    """
    grid, p, ref = problem.grid, problem.parameters, problem.reference
    if not hasattr(grid, "channel"):
        raise ValueError("Wall axions require the periodic modal strip")
    V, W, R, RR, _, _, D = grid.real_matrices
    nr, nx = len(grid.r), len(grid.x)
    r = grid.r[:, None]
    s = 1 - r * r
    f = ref.fhat(r)
    wall = np.einsum("arxy,y->arx", fields.bulk, W[side])
    theta, lZ, lX, lY, U, F, B = (V @ value for value in wall[:7])
    tilt = grid.dh * grid.y[side] + B
    if grid.warp_roughness:
        geom = height_jets(grid, ref.zh)
        tilt = geom[1, :, :, 0] * grid.y[side] + B
        F = F + geom[2, :, :, 0] * grid.y[side]
        if len(geom) > 3:
            tilt += geom[3, :, :, 0]
            F += geom[4, :, :, 0]

    # The conformal factor drops out of the junction stress and factors out of the flux
    Z, X, Y = np.exp(lZ), np.exp(lX), np.exp(lY)
    xx = X + Y * tilt**2
    xr = r * (X * U + Y * tilt * F)
    rr = 4 * ref.zh**2 * Z / f + r * r * (X * U**2 + Y * F**2)
    time = f * Z * np.exp(r * r * theta)
    determinant = xx * rr - xr * xr
    weight = np.sqrt(time / determinant)
    arr, arx, axx = weight * xx, -weight * xr, weight * rr
    # Multiply by (1-r²)/r to cancel the scalar flux prefactor
    dr = grid.Dr
    regular_s = s.copy()
    regular_s[-1] = 1
    log_derivative = 1 / r + 2 * r / regular_s
    br = dr @ arr + arx @ D.T + log_derivative * arr
    bx = arx / r + r * (dr @ (arx / r)) + axx @ D.T + log_derivative * arx
    unit = eye(nx)

    def term(a, radial, longitudinal):
        return diags(a.ravel()) @ kron(csr_matrix(radial), longitudinal, format="csr")

    operator = (
        term(arr, RR, unit)
        + term(2 * arx, R, D)
        + term(axx, V, D @ D)
        + term(br, R, unit)
        + term(bx, V, D)
    ).tolil()
    rhs = -p.kw * bx.copy()

    # Match scalar value and normal derivative on the two rows at each interface
    def replace_row(i, radial_row):
        rows = slice(i * nx, (i + 1) * nx)
        operator[rows] = kron(radial_row[None, :], unit, format="csr")
        rhs[i] = 0

    for left, right in grid.radial_interfaces:
        replace_row(left, V[left] - V[right])
        replace_row(right, R[left] - R[right])
    replace_row(nr - 1, V[-1])
    operator = operator.tocsr()
    scale = 1 / np.asarray(abs(operator).max(axis=1).toarray()).ravel()
    scaled = (diags(scale) @ operator).tocsc()
    source = rhs.ravel() * scale
    psi = spsolve(scaled, source)
    error = float(np.max(abs(scaled @ psi - source)))
    psi = psi.reshape(nr, nx)
    chi_x = p.kw + (V @ psi) @ D.T
    chi_r = R @ psi
    count = grid.channel.radial_patches[0].stop - 1
    chi_h = p.kw + (((-1.0) ** np.arange(count)) @ psi[:count]) @ D.T

    metric = np.zeros((nr, nx, 3, 3), dtype=wall.dtype)
    metric[..., 0, 0] = -r * r * time
    metric[..., 1, 1], metric[..., 2, 2] = xx, rr
    metric[..., 1, 2] = metric[..., 2, 1] = xr
    gradient = np.stack((np.zeros_like(chi_x), chi_x, chi_r), axis=-1)
    stress = scalar_stress(metric, gradient, p.L)
    z = ref.zh * s
    rows = np.array(
        (
            z / r**2 * stress[..., 0, 0],
            z / ref.zh**2 * stress[..., 2, 2],
            z * stress[..., 1, 1],
            z / (ref.zh * r) * stress[..., 2, 1],
        )
    )
    rows[:, grid.radial_interfaces.ravel()] = 0
    rows[:, -1] = 0
    if not np.isfinite(psi).all():
        raise ArithmeticError("Nonfinite wall scalar on the induced metric")
    return WallSolution(chi_h, stress, rows, error)


def wall_solutions(problem, fields):
    """Yield the index and anchored scalar solution for each physical wall."""
    for side in (-1,) if problem.grid.half else (0, -1):
        yield side, solve_wall(problem, fields, side)


def subtract_junction(problem, fields, rows, *, imaginary_scale=None):
    """Subtract the scalar stress from the wall equations.

    For a complex-step Jacobian product, imaginary_scale selects and scales the imaginary
    stress.
    """
    for side, wall in wall_solutions(problem, fields):
        stress = wall.scaled_rows
        if imaginary_scale is not None:
            stress = stress.imag * imaginary_scale
        rows[[0, 1, 2, 4], :, :, side] -= stress
