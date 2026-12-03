"""Check the horizon at u=v=0 in regular Euclidean coordinates.

We use (u,v,x,y), with rho=u²+v² and angle 2*pi*T*t_E, and the radial fields are even.
"""

import numpy as np

from ._tensor_reference import _exp, _geometry, _Jet, _reciprocal
from .reference import RNReference


def metric_jets(grid, fields, p, zh):
    """Evaluate the metric and its derivatives at the regular Euclidean horizon of depth zh."""
    modal = grid.channel.modal_matrices
    assert modal is not None
    count = grid.channel.radial_patches[0].stop - 1
    orders = np.arange(count)
    trace = np.einsum("r,arxy->axy", (-1.0) ** orders, fields[:, :count])
    derivative = (
        np.einsum("r,arxy->axy", -((-1.0) ** orders) * orders**2, fields[:, :count])
        * 2
        / grid.channel.radial_breaks[1]
    )
    nodal = trace @ modal.Vy.T
    drho = derivative @ modal.Vy.T
    dy, dyy = trace @ modal.Dy.T, trace @ modal.Dyy.T
    return _trace_metric_jets(grid, nodal, drho, dy, dyy, p, zh)


def _trace_metric_jets(grid, nodal, drho, dy, dyy, p, zh):
    dx = np.einsum("ij,ajk->aik", grid.Dx, nodal)
    dxx = (
        np.einsum("ij,ajk->aik", grid.Dxx, nodal)
        if hasattr(grid, "Dxx")
        else (np.einsum("ij,ajk->aik", grid.Dx, dx))
    )
    dxy = np.einsum("ij,ajk->aik", grid.Dx, dy)
    shape = (len(grid.x), len(grid.y))

    def jet(value):
        return _Jet(
            np.broadcast_to(value, shape).copy(), np.zeros((*shape, 4)), np.zeros((*shape, 4, 4))
        )

    variables = []
    for a in range(7):
        value = jet(nodal[a])
        value.first[..., 2], value.first[..., 3] = dx[a], dy[a]
        value.second[..., 0, 0] = value.second[..., 1, 1] = 2 * drho[a]
        value.second[..., 2, 2], value.second[..., 3, 3] = dxx[a], dyy[a]
        value.second[..., 2, 3] = value.second[..., 3, 2] = dxy[a]
        variables.append(value)
    theta, lZ, lX, lY, U, F, B = variables
    u, v, y, h, dh = (
        jet(0),
        jet(0),
        jet(grid.y[None, :]),
        jet(grid.h[:, None]),
        jet(grid.dh[:, None]),
    )
    u.first[..., 0], v.first[..., 1], y.first[..., 3] = 1, 1, 1
    h.first[..., 2] = grid.dh[:, None]
    h.second[..., 2, 2] = (grid.Dx @ grid.dh)[:, None]
    dh.first[..., 2] = (grid.Dx @ grid.dh)[:, None]
    dh.second[..., 2, 2] = (grid.Dx @ grid.Dx @ grid.dh)[:, None]
    if getattr(grid, "warp_roughness", False):
        from .warped import height_jets

        geometry = height_jets(grid, zh, radius=[0])[:, 0]
        h.value[:] = geometry[0, :, 0, None]
        h.first[..., 2] = geometry[0, :, 2, None]
        h.second[..., 2, 2] = geometry[0, :, 10, None]
        h.second[..., 0, 0] = h.second[..., 1, 1] = geometry[2, :, 0, None]
        dh.value[:] = geometry[1, :, 0, None]
        dh.first[..., 2] = geometry[1, :, 2, None]
        dh.second[..., 2, 2] = geometry[1, :, 10, None]
        dh.second[..., 0, 0] = dh.second[..., 1, 1] = geometry[2, :, 2, None]
        P = jet(geometry[2, :, 0, None])
        P.first[..., 2] = geometry[2, :, 2, None]
        P.second[..., 2, 2] = geometry[2, :, 10, None]
        P.second[..., 0, 0] = P.second[..., 1, 1] = geometry[2, :, 15, None]
        F = F + P * y
        if len(geometry) > 3:
            Cx = jet(geometry[3, :, 0, None])
            Cx.first[..., 2] = geometry[3, :, 2, None]
            Cx.second[..., 2, 2] = geometry[3, :, 10, None]
            Cx.second[..., 0, 0] = Cx.second[..., 1, 1] = geometry[4, :, 2, None]
            Pc = jet(geometry[4, :, 0, None])
            Pc.first[..., 2] = geometry[4, :, 2, None]
            Pc.second[..., 2, 2] = geometry[4, :, 10, None]
            Pc.second[..., 0, 0] = Pc.second[..., 1, 1] = geometry[4, :, 15, None]
            F = F + Pc
            B = B + Cx
    rho = u * u + v * v
    s = 1 - rho
    X, Y, Z = _exp(lX), _exp(lY), _exp(lZ)
    Q2 = RNReference.from_parameters(p).Q2
    fhat = 1 + s + s * s - Q2 * s * s * s
    A = fhat * Z * _exp(rho * theta) / (2 * np.pi * p.T) ** 2
    D = jet(A.value * (6 * (1 - Q2) / (3 - Q2) - theta.value))
    wall = dh * y + B
    radial = D + X * U * U + Y * F * F
    cross = X * U + Y * wall * F
    components = {
        (0, 0): A + radial * u * u,
        (1, 1): A + radial * v * v,
        (0, 1): radial * u * v,
        (0, 2): cross * u,
        (1, 2): cross * v,
        (0, 3): Y * h * F * u,
        (1, 3): Y * h * F * v,
        (2, 2): X + Y * wall * wall,
        (2, 3): Y * h * wall,
        (3, 3): Y * h * h,
    }
    C = (p.L / zh) ** 2 * _reciprocal(s * s)
    g, first, second = (
        np.zeros((*shape, 4, 4)),
        np.zeros((*shape, 4, 4, 4)),
        np.zeros((*shape, 4, 4, 4, 4)),
    )
    for (a, b), value in components.items():
        physical = C * value
        g[..., a, b] = g[..., b, a] = physical.value
        first[..., :, a, b] = first[..., :, b, a] = physical.first
        second[..., :, :, a, b] = second[..., :, :, b, a] = physical.second
    return g, first, second


def audit(problem, fields):
    """Return the largest Einstein, DeTurck and wall junction residuals at the horizon."""
    grid, p, zh = problem.grid, problem.parameters, problem.reference.zh
    g, first, second = metric_jets(grid, fields.bulk, p, zh)
    inverse, ricci, _, gamma, _ = _geometry(g, first, second)
    background = metric_jets(grid, np.zeros_like(fields.bulk), p, zh)
    reference = _geometry(*background)[3]
    xi = np.einsum("...bc,...abc->...a", inverse, gamma - reference)
    E = ricci + 3 * g / p.L**2
    if p.mu != 0:
        potential = p.mu * np.exp(grid.horizon_values(fields.bulk[7])) / (2 * np.pi * p.T)
        electric = np.zeros(g.shape, complex)
        electric[..., 0, 1], electric[..., 1, 0] = 2j * potential, -2j * potential
        raised = inverse @ electric @ inverse.swapaxes(-1, -2)
        stress = electric @ inverse @ electric.swapaxes(-1, -2)
        stress -= g * np.sum(electric * raised, axis=(-2, -1))[..., None, None] / 4
        E -= p.kappa2 / p.gF2 * stress.real
    norm = p.L**2 * np.sqrt(
        np.maximum(0, np.einsum("...ab,...cd,...ac,...bd->...", E, E, inverse, inverse))
    )
    gauge = p.L * np.sqrt(np.maximum(0, np.einsum("...a,...ab,...b->...", xi, g, xi)))
    wall = 0.0
    wall_gradients = {}
    if p.kw:
        from .wall_axion import scalar_stress, wall_solutions

        wall_gradients = {j: sol.horizon_gradient for j, sol in wall_solutions(problem, fields)}
    for j in (0, -1):
        normal = 1 / np.sqrt(inverse[:, j, 3, 3])
        K = -normal[:, None, None] * gamma[:, j, 3, :3, :3]
        h = g[:, j, :3, :3]
        if j in wall_gradients:
            chi = np.zeros(h.shape[:-1])
            chi[:, 2] = wall_gradients[j]
            K = (-K if j == 0 else K) - scalar_stress(h, chi, p.L)
        H = np.linalg.inv(h)
        wall = max(
            wall,
            float(
                p.L
                * np.max(
                    np.sqrt(np.maximum(0, np.einsum("...ab,...cd,...ac,...bd->...", K, K, H, H)))
                )
            ),
        )
    return dict(einstein_max=float(norm.max()), deturck_max=float(gauge.max()), junction_max=wall)
