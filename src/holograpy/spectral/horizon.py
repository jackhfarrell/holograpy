"""Check the horizon at u=v=0 in regular Euclidean coordinates.

We use (u,v,x,y), with rho=u²+v² and angle 2*pi*T*t_E, and the radial fields are even.
"""

import numpy as np

from . import layout
from ._tensor_reference import (
    _jet_exponential,
    _jet_reciprocal,
    _SpacetimeJet,
    levi_civita,
    spacetime_curvature,
)
from .reference import RNReference
from .warped import wall_profile_jets


def horizon_metric_jets(grid, fields, parameters, zh):
    """Evaluate the metric and its derivatives at the regular Euclidean horizon.

    :param grid: Modal equilibrium grid.
    :param fields: Array of modal fields in checkpoint order.
    :param parameters: Physical sources and couplings.
    :param zh: Reference horizon depth.
    :returns: Metric, gradient and Hessian in regular (u, v, x, y) coordinates.
    """
    modal = grid.transverse
    count = grid.radial.patches[0].stop
    orders = np.arange(count)
    trace = np.einsum("r,arxy->axy", (-1.0) ** orders, fields[:, :count])
    derivative = (
        np.einsum("r,arxy->axy", -((-1.0) ** orders) * orders**2, fields[:, :count])
        * 2
        / grid.radial.breaks[1]
    )
    nodal = trace @ modal.V.T
    drho = derivative @ modal.V.T
    dy, dyy = trace @ modal.D.T, trace @ modal.DD.T
    return _euclidean_metric_jets(grid, nodal, drho, dy, dyy, parameters, zh)


def _euclidean_metric_jets(grid, nodal, drho, dy, dyy, parameters, zh):
    """Assemble the smooth Cartesian limit of the polar metric.

    :param grid: Modal equilibrium grid.
    :param nodal: Field values on the horizon.
    :param drho: Derivatives with respect to squared radius at zero.
    :param dy: First transverse derivatives.
    :param dyy: Second transverse derivatives.
    :param parameters: Physical sources and couplings.
    :param zh: Reference horizon depth.
    :returns: Euclidean metric and its first two derivatives at the origin.
    """
    dx = np.einsum("ij,ajk->aik", grid.Dx, nodal)
    dxx = np.einsum("ij,ajk->aik", grid.Dx, dx)
    dxy = np.einsum("ij,ajk->aik", grid.Dx, dy)
    shape = (len(grid.x), len(grid.y))

    def jet(value):
        """Start a horizon jet with vanishing derivatives."""
        return _SpacetimeJet(
            np.broadcast_to(value, shape).copy(), np.zeros((*shape, 4)), np.zeros((*shape, 4, 4))
        )

    variables = []
    for a in range(layout.METRIC_COUNT):
        value = jet(nodal[a])
        value.first[..., 2], value.first[..., 3] = dx[a], dy[a]
        value.second[..., 0, 0] = value.second[..., 1, 1] = 2 * drho[a]
        value.second[..., 2, 2], value.second[..., 3, 3] = dxx[a], dyy[a]
        value.second[..., 2, 3] = value.second[..., 3, 2] = dxy[a]
        variables.append(value)
    theta, log_Z, log_X, log_Y, U, F, B = variables

    u, v, y = jet(0), jet(0), jet(grid.y[None, :])
    u.first[..., 0], v.first[..., 1], y.first[..., 3] = 1, 1, 1

    def at_origin(profile):
        """Express an even radial profile in regular horizon coordinates."""
        value, dx, _, dxx, _, drr = profile[0].T
        profile_jet = jet(value[:, None])
        profile_jet.first[..., 2] = dx[:, None]
        profile_jet.second[..., 2, 2] = dxx[:, None]
        profile_jet.second[..., 0, 0] = profile_jet.second[..., 1, 1] = drr[:, None]
        return profile_jet

    width, width_x, width_r_over_r, _, center_x, center_r_over_r = wall_profile_jets(
        grid, zh, radius=[0]
    )
    width_factor, width_gradient = at_origin(width), at_origin(width_x)
    F = F + at_origin(width_r_over_r) * y + at_origin(center_r_over_r)
    B = B + at_origin(center_x)
    rho = u * u + v * v
    s = 1 - rho
    X, Y, Z = _jet_exponential(log_X), _jet_exponential(log_Y), _jet_exponential(log_Z)
    Q2 = RNReference.from_parameters(parameters).Q2
    fhat = 1 + s + s * s - Q2 * s * s * s
    polar_factor = fhat * Z * _jet_exponential(rho * theta) / (2 * np.pi * parameters.T) ** 2
    radial_correction = jet(polar_factor.value * (6 * (1 - Q2) / (3 - Q2) - theta.value))
    tilt = width_gradient * y + B
    radial = radial_correction + X * U * U + Y * F * F
    cross = X * U + Y * tilt * F
    components = {
        (0, 0): polar_factor + radial * u * u,
        (1, 1): polar_factor + radial * v * v,
        (0, 1): radial * u * v,
        (0, 2): cross * u,
        (1, 2): cross * v,
        (0, 3): Y * width_factor * F * u,
        (1, 3): Y * width_factor * F * v,
        (2, 2): X + Y * tilt * tilt,
        (2, 3): Y * width_factor * tilt,
        (3, 3): Y * width_factor * width_factor,
    }
    conformal = (parameters.L / zh) ** 2 * _jet_reciprocal(s * s)
    metric, first, second = (
        np.zeros((*shape, 4, 4)),
        np.zeros((*shape, 4, 4, 4)),
        np.zeros((*shape, 4, 4, 4, 4)),
    )
    for (a, b), value in components.items():
        physical = conformal * value
        metric[..., a, b] = metric[..., b, a] = physical.value
        first[..., :, a, b] = first[..., :, b, a] = physical.first
        second[..., :, :, a, b] = second[..., :, :, b, a] = physical.second
    return metric, first, second


def audit(problem, fields):
    """Return the largest Einstein, DeTurck and wall junction residuals at the horizon.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :returns: Horizon defect maxima and wall checks.
    """
    grid, parameters, zh = problem.grid, problem.parameters, problem.reference.zh
    metric, first, second = horizon_metric_jets(grid, fields.bulk, parameters, zh)
    inverse, ricci, _, connection, _ = spacetime_curvature(metric, first, second)
    # Only the reference connection enters xi, so omit the reference curvature
    background = horizon_metric_jets(grid, np.broadcast_to(0.0, fields.bulk.shape), parameters, zh)
    reference_connection = levi_civita(*background[:2])[1]
    xi = np.einsum("...bc,...abc->...a", inverse, connection - reference_connection)
    einstein_tensor = ricci + 3 * metric / parameters.L**2
    if parameters.mu != 0:
        potential = (
            parameters.mu
            * np.exp(grid.horizon_values(fields.bulk[layout.LOG_V]))
            / (2 * np.pi * parameters.T)
        )
        electric = np.zeros(metric.shape, complex)
        electric[..., 0, 1], electric[..., 1, 0] = 2j * potential, -2j * potential
        raised = inverse @ electric @ inverse.swapaxes(-1, -2)
        stress = electric @ inverse @ electric.swapaxes(-1, -2)
        stress -= metric * np.sum(electric * raised, axis=(-2, -1))[..., None, None] / 4
        einstein_tensor -= parameters.kappa2 / parameters.gF2 * stress.real
    einstein_norm = parameters.L**2 * np.sqrt(
        np.maximum(
            0,
            np.einsum(
                "...ab,...cd,...ac,...bd->...", einstein_tensor, einstein_tensor, inverse, inverse
            ),
        )
    )
    gauge = parameters.L * np.sqrt(np.maximum(0, np.einsum("...a,...ab,...b->...", xi, metric, xi)))
    junction_defect = 0.0
    wall_gradients = {}
    if parameters.kw:
        from .wall_axion import scalar_stress, wall_solutions

        wall_gradients = {
            side: solution.horizon_gradient for side, solution in wall_solutions(problem, fields)
        }
    for side in (0, -1):
        normal = 1 / np.sqrt(inverse[:, side, 3, 3])
        extrinsic_curvature = -normal[:, None, None] * connection[:, side, 3, :3, :3]
        wall_metric = metric[:, side, :3, :3]
        if side in wall_gradients:
            scalar_gradient = np.zeros(wall_metric.shape[:-1])
            scalar_gradient[:, 2] = wall_gradients[side]
            extrinsic_curvature = (
                -extrinsic_curvature if side == 0 else extrinsic_curvature
            ) - scalar_stress(wall_metric, scalar_gradient, parameters.L)
        wall_inverse = np.linalg.inv(wall_metric)
        junction_defect = max(
            junction_defect,
            float(
                parameters.L
                * np.max(
                    np.sqrt(
                        np.maximum(
                            0,
                            np.einsum(
                                "...ab,...cd,...ac,...bd->...",
                                extrinsic_curvature,
                                extrinsic_curvature,
                                wall_inverse,
                                wall_inverse,
                            ),
                        )
                    )
                )
            ),
        )
    return dict(
        einstein_max=float(einstein_norm.max()),
        deturck_max=float(gauge.max()),
        junction_max=junction_defect,
    )
