"""Massless wall scalar with fixed gradient chi=kw*x+psi.

At each trial geometry, we solve the linear Dirichlet problem on the induced wall metric,
and the stress uses K_ab=L*(chi_a chi_b-h_ab |dchi|²/4).
"""

from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import SuperLU, splu

from . import layout
from .warped import wall_profile_jets


class WallSolution(NamedTuple):
    horizon_gradient: np.ndarray
    covariant_stress: np.ndarray
    scaled_rows: np.ndarray
    scalar_residual: float


def scalar_stress(metric, gradient, L):
    """Evaluate the contribution of the wall scalar to the junction condition.

    :param metric: Induced metric in (t, x, r) order.
    :param gradient: Covariant gradient of the anchored scalar.
    :param L: AdS radius.
    :returns: Covariant stress entering the wall junction conditions.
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


def _induced_wall_geometry(problem, wall, side):
    """Pull the static metric back to one wall and form the scalar equation.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param wall: Radial modes of the fields evaluated on the wall.
    :param side: Wall index, 0 for the lower wall or -1 for the upper wall.
    :returns: Induced metric and five coefficients for the second and first derivatives.
    """
    grid, reference = problem.grid, problem.reference
    radial_values, longitudinal_derivative = grid.radial.V, grid.Dx
    nr, nx = len(grid.r), len(grid.x)
    r = grid.r[:, None]
    s = 1 - r * r
    fhat = reference.fhat(r)
    theta, log_Z, log_X, log_Y, U, F, B = (
        radial_values @ value for value in wall[: layout.METRIC_COUNT]
    )
    _, width_x, width_r_over_r, _, center_x, center_r_over_r = wall_profile_jets(
        grid, reference.zh
    )[..., 0]
    tilt = width_x * grid.y[side] + center_x + B
    F = F + width_r_over_r * grid.y[side] + center_r_over_r

    # The conformal factor drops out of the junction stress and factors out of the flux
    Z, X, Y = np.exp(log_Z), np.exp(log_X), np.exp(log_Y)
    metric_xx = X + Y * tilt**2
    metric_xr = r * (X * U + Y * tilt * F)
    metric_rr = 4 * reference.zh**2 * Z / fhat + r * r * (X * U**2 + Y * F**2)
    time_factor = fhat * Z * np.exp(r * r * theta)
    determinant = metric_xx * metric_rr - metric_xr * metric_xr
    weight = np.sqrt(time_factor / determinant)
    weight_rr, weight_rx, weight_xx = weight * metric_xx, -weight * metric_xr, weight * metric_rr
    # Multiply by (1-r²)/r to cancel the scalar flux prefactor
    dr = grid.radial.nodal_derivative
    regular_s = s.copy()
    regular_s[-1] = 1
    log_derivative = 1 / r + 2 * r / regular_s
    drift_r = dr @ weight_rr + weight_rx @ longitudinal_derivative.T + log_derivative * weight_rr
    drift_x = (
        weight_rx / r
        + r * (dr @ (weight_rx / r))
        + weight_xx @ longitudinal_derivative.T
        + log_derivative * weight_rx
    )
    metric = np.zeros((nr, nx, 3, 3), dtype=wall.dtype)
    metric[..., 0, 0] = -r * r * time_factor
    metric[..., 1, 1], metric[..., 2, 2] = metric_xx, metric_rr
    metric[..., 1, 2] = metric[..., 2, 1] = metric_xr
    return metric, (weight_rr, 2 * weight_rx, weight_xx, drift_r, drift_x)


def _factor_wall_operator(problem, wall, coefficients):
    """Solve the anchored wall equation and retain its sparse factors.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param wall: Radial modes of the fields evaluated on the wall.
    :param coefficients: Second derivative and drift weights from the induced metric.
    :returns: Wall trace, scalar coefficients, LU factorization, row scaling and residual.
    """
    grid, parameters = problem.grid, problem.parameters
    radial_values, radial_derivative, radial_second_derivative, longitudinal_derivative = (
        grid.radial.V,
        grid.D_r,
        grid.D_rr,
        grid.Dx,
    )
    weight_rr, cross, weight_xx, drift_r, drift_x = coefficients
    nr, nx = drift_x.shape
    unit = eye(nx)

    def term(a, radial, longitudinal):
        """Weight a tensor product of radial and longitudinal operators."""
        return diags(a.ravel()) @ kron(csr_matrix(radial), longitudinal, format="csr")

    operator = (
        term(weight_rr, radial_second_derivative, unit)
        + term(cross, radial_derivative, longitudinal_derivative)
        + term(weight_xx, radial_values, longitudinal_derivative @ longitudinal_derivative)
        + term(drift_r, radial_derivative, unit)
        + term(drift_x, radial_values, longitudinal_derivative)
    ).tolil()
    rhs = -parameters.kw * drift_x.copy()

    # Match scalar value and normal derivative on the two rows at each interface
    def replace_row(i, radial_row):
        """Impose one homogeneous radial condition at every longitudinal point."""
        rows = slice(i * nx, (i + 1) * nx)
        operator[rows] = kron(radial_row[None, :], unit, format="csr")
        rhs[i] = 0

    for left, right in grid.radial.interfaces:
        replace_row(left, radial_values[left] - radial_values[right])
        replace_row(right, radial_derivative[left] - radial_derivative[right])
    replace_row(nr - 1, radial_values[-1])
    operator = operator.tocsr()
    scale = 1 / np.asarray(abs(operator).max(axis=1).toarray()).ravel()
    scaled = (diags(scale) @ operator).tocsc()
    source = rhs.ravel() * scale
    factor = splu(scaled)
    psi = factor.solve(source)
    error = float(np.max(abs(scaled @ psi - source)))
    return WallLinearization(wall, psi.reshape(nr, nx), factor, scale, error)


def _vary_wall_scalar(grid, kw, frozen, coefficients):
    """Solve the first variation of the scalar equation with the stored factorization.

    :param grid: Modal equilibrium grid.
    :param kw: Prescribed longitudinal scalar gradient.
    :param frozen: Real wall solution and factors at the Newton iterate.
    :param coefficients: Perturbed equation coefficients from the induced metric.
    :returns: Frozen scalar with its imaginary complex-step variation.
    """
    # Apply δA to the frozen polynomial directly, since the matching and AdS rows are fixed
    radial_values, radial_derivative, radial_second_derivative, longitudinal_derivative = (
        grid.radial.V,
        grid.D_r,
        grid.D_rr,
        grid.Dx,
    )
    weight_rr, cross, weight_xx, drift_r, drift_x = (a.imag for a in coefficients)
    psi = frozen.psi
    psi_r = radial_derivative @ psi
    psi_x = (radial_values @ psi) @ longitudinal_derivative.T
    rhs = -(
        weight_rr * (radial_second_derivative @ psi)
        + cross * (psi_r @ longitudinal_derivative.T)
        + weight_xx * (psi_x @ longitudinal_derivative.T)
        + drift_r * psi_r
        + drift_x * (kw + psi_x)
    )
    rhs[grid.radial.interfaces.ravel()] = 0
    rhs[-1] = 0
    delta = frozen.factor.solve(frozen.scale * rhs.ravel())
    return psi + 1j * delta.reshape(psi.shape)


def _physical_wall_sides(grid):
    """Omit the reflection plane when enumerating physical walls."""
    return (-1,) if grid.half else (0, -1)


def freeze_walls(problem, fields):
    """Factor each wall once at the current real Newton iterate.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :returns: Wall linearizations keyed by transverse endpoint index.
    """
    frozen = {}
    for side in _physical_wall_sides(problem.grid):
        wall = fields.bulk @ problem.grid.transverse.V[side]
        _, coefficients = _induced_wall_geometry(problem, wall, side)
        frozen[side] = _factor_wall_operator(problem, wall, coefficients)
    return frozen


def solve_wall(problem, fields, side, *, frozen=None):
    """Solve the anchored scalar equation or its linearization on one brane.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Modal fields or a perturbation about the frozen state.
    :param side: Wall index, 0 for the lower wall or -1 for the upper wall.
    :param frozen: Optional wall linearization for a Jacobian product.
    :returns: Horizon gradient, covariant stress, scaled junction rows and scalar residual.
    :raises ArithmeticError: If the wall scalar is nonfinite.
    """
    grid, parameters, reference = problem.grid, problem.parameters, problem.reference
    radial_values, transverse_values, radial_derivative, longitudinal_derivative = (
        grid.radial.V,
        grid.transverse.V,
        grid.D_r,
        grid.Dx,
    )
    r = grid.r[:, None]
    wall = fields.bulk @ transverse_values[side]
    if frozen is not None:
        wall = frozen.wall + (1j * layout.COMPLEX_STEP) * wall
    metric, coefficients = _induced_wall_geometry(problem, wall, side)
    if frozen is None:
        state = _factor_wall_operator(problem, wall, coefficients)
        psi, error = state.psi, state.residual
    else:
        psi = _vary_wall_scalar(grid, parameters.kw, frozen, coefficients)
        error = frozen.residual
    chi_x = parameters.kw + (radial_values @ psi) @ longitudinal_derivative.T
    chi_r = radial_derivative @ psi
    count = grid.radial.patches[0].stop
    horizon_gradient = (
        parameters.kw + (((-1.0) ** np.arange(count)) @ psi[:count]) @ longitudinal_derivative.T
    )

    gradient = np.stack((np.zeros_like(chi_x), chi_x, chi_r), axis=-1)
    stress = scalar_stress(metric, gradient, parameters.L)
    z = reference.zh * (1 - r * r)
    rows = np.array(
        (
            z / r**2 * stress[..., 0, 0],
            z / reference.zh**2 * stress[..., 2, 2],
            z * stress[..., 1, 1],
            z / (reference.zh * r) * stress[..., 2, 1],
        )
    )
    rows[:, grid.radial.interfaces.ravel()] = 0
    rows[:, -1] = 0
    if not np.isfinite(psi).all():
        raise ArithmeticError("Nonfinite wall scalar on the induced metric")
    return WallSolution(horizon_gradient, stress, rows, error)


def wall_solutions(problem, fields):
    """Yield the index and anchored scalar solution for each physical wall.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :yields: Wall index and scalar solution in increasing transverse order.
    """
    for side in _physical_wall_sides(problem.grid):
        yield side, solve_wall(problem, fields, side)


def subtract_junction(problem, fields, rows, *, frozen=None):
    """Subtract the scalar stress or its variation from the wall equations.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Modal fields or a perturbation about the frozen state.
    :param rows: Residual array whose junction components are updated in place.
    :param frozen: Optional mapping of wall indices to real linearizations.
    """
    for side in _physical_wall_sides(problem.grid):
        state = None if frozen is None else frozen[side]
        stress = solve_wall(problem, fields, side, frozen=state).scaled_rows
        if frozen is not None:
            stress = stress.imag * layout.INVERSE_STEP
        rows[layout.JUNCTION_ROWS, :, :, side] -= stress
