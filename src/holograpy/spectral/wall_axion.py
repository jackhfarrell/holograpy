"""Massless wall scalar with fixed gradient chi=kw*x+psi.

At each trial geometry, we solve the linear Dirichlet problem on the induced wall metric,
and the stress uses K_ab=L*(chi_a chi_b-h_ab |dchi|²/4).
"""

from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import SuperLU, splu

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


class WallLinearization(NamedTuple):
    wall: np.ndarray
    psi: np.ndarray
    factor: SuperLU
    scale: np.ndarray
    residual: float


def _geometry(problem, wall, side):
    grid, ref = problem.grid, problem.reference
    V, _, _, _, _, _, D = grid.real_matrices
    nr, nx = len(grid.r), len(grid.x)
    r = grid.r[:, None]
    s = 1 - r * r
    f = ref.fhat(r)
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
    metric = np.zeros((nr, nx, 3, 3), dtype=wall.dtype)
    metric[..., 0, 0] = -r * r * time
    metric[..., 1, 1], metric[..., 2, 2] = xx, rr
    metric[..., 1, 2] = metric[..., 2, 1] = xr
    return metric, (arr, 2 * arx, axx, br, bx)


def _factor(problem, wall, coefficients):
    grid, p = problem.grid, problem.parameters
    V, _, R, RR, _, _, D = grid.real_matrices
    arr, cross, axx, br, bx = coefficients
    nr, nx = bx.shape
    unit = eye(nx)

    def term(a, radial, longitudinal):
        return diags(a.ravel()) @ kron(csr_matrix(radial), longitudinal, format="csr")

    operator = (
        term(arr, RR, unit)
        + term(cross, R, D)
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
    factor = splu(scaled)
    psi = factor.solve(source)
    error = float(np.max(abs(scaled @ psi - source)))
    return WallLinearization(wall, psi.reshape(nr, nx), factor, scale, error)


def _variation(grid, kw, frozen, coefficients):
    # Apply δA to the frozen polynomial directly, since the matching and AdS rows are fixed
    V, _, R, RR, _, _, D = grid.real_matrices
    arr, cross, axx, br, bx = (a.imag for a in coefficients)
    psi = frozen.psi
    dr = R @ psi
    dx = (V @ psi) @ D.T
    rhs = -(arr * (RR @ psi) + cross * (dr @ D.T) + axx * (dx @ D.T) + br * dr + bx * (kw + dx))
    rhs[grid.radial_interfaces.ravel()] = 0
    rhs[-1] = 0
    delta = frozen.factor.solve(frozen.scale * rhs.ravel())
    return psi + 1j * delta.reshape(psi.shape)


def _sides(grid):
    return (-1,) if grid.half else (0, -1)


def freeze_walls(problem, fields):
    """Factor each wall once at the current real Newton iterate."""
    frozen = {}
    for side in _sides(problem.grid):
        wall = fields.bulk @ problem.grid.real_matrices[1][side]
        _, coefficients = _geometry(problem, wall, side)
        frozen[side] = _factor(problem, wall, coefficients)
    return frozen


def solve_wall(problem, fields, side, *, frozen=None):
    """With a frozen wall, fields specifies the perturbation of the geometry."""
    grid, p, ref = problem.grid, problem.parameters, problem.reference
    V, W, R, _, _, _, D = grid.real_matrices
    r = grid.r[:, None]
    wall = fields.bulk @ W[side]
    if frozen is not None:
        wall = frozen.wall + 1e-30j * wall
    metric, coefficients = _geometry(problem, wall, side)
    if frozen is None:
        state = _factor(problem, wall, coefficients)
        psi, error = state.psi, state.residual
    else:
        psi = _variation(grid, p.kw, frozen, coefficients)
        error = frozen.residual
    chi_x = p.kw + (V @ psi) @ D.T
    chi_r = R @ psi
    count = grid.channel.radial_patches[0].stop - 1
    chi_h = p.kw + (((-1.0) ** np.arange(count)) @ psi[:count]) @ D.T

    gradient = np.stack((np.zeros_like(chi_x), chi_x, chi_r), axis=-1)
    stress = scalar_stress(metric, gradient, p.L)
    z = ref.zh * (1 - r * r)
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
    for side in _sides(problem.grid):
        yield side, solve_wall(problem, fields, side)


def subtract_junction(problem, fields, rows, *, frozen=None):
    """Subtract the scalar stress or its variation from the wall equations."""
    for side in _sides(problem.grid):
        state = None if frozen is None else frozen[side]
        stress = solve_wall(problem, fields, side, frozen=state).scaled_rows
        if frozen is not None:
            stress = stress.imag * 1e30
        rows[[0, 1, 2, 4], :, :, side] -= stress
