"""Check the point kernels against a direct metric and full spacetime contractions."""

import numpy as np
import pytest

import holograpy as hp
from holograpy.spectral import static_tensors as tensors
from holograpy.spectral._tensor_reference import spacetime_curvature
from holograpy.spectral.pointwise import field_jets_at
from holograpy.spectral.static_metric import evaluate_static_metric
from holograpy.spectral.warped import (
    planar_rn_geometry,
    pull_back_rn_connection,
    transverse_map_gradient,
    wall_profile_jets,
)

PARAMETERS = hp.Parameters(T=0.41, W=2.5, mu=1.6, L=1.2, kappa2=0.7, gF2=1.3)
REFERENCE = hp.RNReference.from_parameters(PARAMETERS)
POINT = np.array([0.73, 0.48, -0.39])


def sample_static_metric(scale, center):
    x, r, y = POINT
    channel = hp.Channel(
        2 * np.pi, hp.Wall(-1.25, (-0.05,), (center,)), hp.Wall(1.25, (0.05,), (center,))
    )
    grid = hp.Mesh().grid(channel)
    profiles = wall_profile_jets(grid, REFERENCE.zh, [r], [x])
    map_gradient = transverse_map_gradient(profiles[:, 0, 0], r, y)
    factors, planar_connection = planar_rn_geometry(np.array([r]), REFERENCE, PARAMETERS.L)
    field_derivatives = np.random.default_rng(42).normal(size=(8, 10, 1, 1, 1)) * scale
    fields = field_jets_at(field_derivatives, None, 0, 0, 0)
    metric, metric_gradient, metric_hessian = (
        np.empty((4, 4)),
        np.empty((4, 4, 4)),
        np.empty((3, 3, 4, 4)),
    )
    potential, volume = evaluate_static_metric(
        fields, map_gradient, factors[0], r, PARAMETERS.mu, metric, metric_gradient, metric_hessian
    )
    reference_connection, reference_gradient = (
        np.empty_like(metric_gradient),
        np.empty((4, 4, 4, 4)),
    )
    pull_back_rn_connection(
        planar_connection[0], map_gradient, reference_connection, reference_gradient
    )
    return (
        field_derivatives[:, :, 0, 0, 0],
        metric,
        metric_gradient,
        metric_hessian,
        potential,
        volume,
        reference_connection,
        reference_gradient,
    )


def direct_metric(point, field_derivatives, center):
    """Evaluate the squared one-forms on a quadratic Taylor field, without jets."""
    x, r, y = point
    dx, dr, dy = point - POINT
    theta, lZ, lX, lY, U, F, B, lV = field_derivatives @ np.array(
        [1, dr, dx, dy, dr**2 / 2, dx**2 / 2, dy**2 / 2, dr * dx, dr * dy, dx * dy]
    )
    z = REFERENCE.zh * (1 - r * r)
    q = 1 / np.sqrt(2)
    decay = (1 + q * z) * np.exp(-q * z)
    tilt = decay * (center * np.cos(x) - 0.04 * y * np.sin(x))
    radial = (
        2
        * r
        * REFERENCE.zh
        * q
        * q
        * z
        * np.exp(-q * z)
        * (center * np.sin(x) + 0.04 * y * np.cos(x))
    )
    h = 1 + 0.04 * decay * np.cos(x)
    frame = np.array(
        [[1, 0, 0, 0], [0, 1, r * U, 0], [0, 0, 1, 0], [0, tilt + B, radial + r * F, h]]
    )
    fhat = 1 + (1 - r * r) + (1 - r * r) ** 2 - REFERENCE.Q2 * (1 - r * r) ** 3
    diag = [
        -r * r * fhat * np.exp(lZ + r * r * theta),
        np.exp(lX),
        4 * REFERENCE.zh**2 * np.exp(lZ) / fhat,
        np.exp(lY),
    ]
    metric = (PARAMETERS.L / z) ** 2 * frame.T @ np.diag(diag) @ frame
    return np.r_[metric.ravel(), PARAMETERS.mu * r * r * np.exp(lV)]


@pytest.mark.parametrize("center", [0.0, 0.03, 1e-18])
def test_metric_derivatives(center):
    field_derivatives, metric, metric_gradient, metric_hessian, potential, volume, _, _ = (
        sample_static_metric(0.12, center)
    )
    np.testing.assert_allclose(
        np.r_[metric.ravel(), potential.value],
        direct_metric(POINT, field_derivatives, center),
        atol=2e-15,
    )
    np.testing.assert_allclose(volume, np.sqrt(-np.linalg.det(metric)), rtol=2e-15)
    gradients = [potential.dx, potential.dr, potential.dy]
    second = [
        [potential.dxx, potential.dxr, potential.dxy],
        [potential.dxr, potential.drr, potential.dry],
        [potential.dxy, potential.dry, potential.dyy],
    ]
    for i, axis in enumerate(np.eye(3)):

        def derivative(p):
            return direct_metric(p + 1e-25j * axis, field_derivatives, center).imag * 1e25

        np.testing.assert_allclose(
            np.r_[metric_gradient[i + 1].ravel(), gradients[i]], derivative(POINT), atol=2e-14
        )
        for j, step in enumerate(np.eye(3) * 1e-4):
            finite_difference = (
                sum(
                    c * derivative(POINT + n * step)
                    for n, c in [(-2, 1), (-1, -8), (1, 8), (2, -1)]
                )
                / 12e-4
            )
            np.testing.assert_allclose(
                np.r_[metric_hessian[i, j].ravel(), second[i][j]],
                finite_difference,
                rtol=2e-10,
                atol=2e-10,
            )


@pytest.mark.parametrize("scale", [0.0, 0.12])
@pytest.mark.parametrize("center", [0.0, 0.03])
def test_curvature_and_harmonic_reduction(scale, center):
    (
        _,
        metric,
        metric_gradient,
        metric_hessian,
        potential,
        volume,
        reference_connection,
        reference_gradient,
    ) = sample_static_metric(scale, center)
    second = np.zeros((4, 4, 4, 4))
    second[1:, 1:] = metric_hessian
    full_inverse, full_ricci, full_inverse_gradient, full_connection, full_connection_gradient = (
        spacetime_curvature(metric, metric_gradient, second)
    )
    if not scale:
        np.testing.assert_allclose(full_connection, reference_connection, atol=1e-14)
        np.testing.assert_allclose(full_connection_gradient, reference_gradient, atol=2e-14)
    xi = np.einsum("bc,abc->a", full_inverse, full_connection - reference_connection)
    dxi = np.einsum(
        "kbc,abc->ka", full_inverse_gradient, full_connection - reference_connection
    ) + np.einsum("bc,kabc->ka", full_inverse, full_connection_gradient - reference_gradient)
    lie_derivative = np.einsum("k,kab->ab", xi, metric_gradient) + dxi @ metric + metric @ dxi.T
    inverse, inverse_gradient = np.empty_like(full_inverse), np.empty_like(full_inverse_gradient)
    lowered_connection, connection, connection_gradient = (
        np.empty_like(full_connection),
        np.empty_like(full_connection),
        np.empty_like(full_connection_gradient),
    )
    tensors.invert_static_metric(metric, inverse)
    raised_gradient = tensors.differentiate_inverse_metric(
        metric_gradient, inverse, inverse_gradient
    )
    tensors.compute_christoffel_symbols(metric_gradient, inverse, lowered_connection, connection)
    tensors.differentiate_christoffel_symbols(
        metric_gradient,
        metric_hessian,
        inverse,
        inverse_gradient,
        lowered_connection,
        connection_gradient,
    )
    for actual, expected in [
        (inverse, full_inverse),
        (inverse_gradient, full_inverse_gradient),
        (connection, full_connection),
        (connection_gradient, full_connection_gradient),
    ]:
        np.testing.assert_allclose(actual, expected, atol=2e-14)
    gauge = np.empty(4)
    tensors.compute_deturck_vector(inverse, connection, reference_connection, gauge)
    np.testing.assert_allclose(gauge, xi, atol=1e-14)
    curvature = np.zeros_like(metric)
    tensors.compute_ricci_tensor(connection, connection_gradient, curvature)
    np.testing.assert_allclose(curvature, full_ricci, atol=2e-14)
    tensors.compute_harmonic_ricci(
        metric,
        metric_gradient,
        metric_hessian,
        inverse,
        inverse_gradient,
        raised_gradient,
        lowered_connection,
        connection,
        reference_connection,
        reference_gradient,
        curvature,
    )
    np.testing.assert_allclose(curvature, full_ricci - lie_derivative / 2, atol=3e-14)

    F = np.zeros_like(metric)
    F[1:, 0] = potential.dx, potential.dr, potential.dy
    F -= F.T.copy()
    stress = F @ full_inverse @ F.T - metric * np.sum(F * (full_inverse @ F @ full_inverse)) / 4
    expected = (
        full_ricci
        - lie_derivative / 2
        + 3 * metric / PARAMETERS.L**2
        - PARAMETERS.kappa2 / PARAMETERS.gF2 * stress
    )
    divergence = tensors.add_einstein_maxwell_terms(
        metric,
        inverse,
        inverse_gradient,
        connection,
        potential,
        volume,
        PARAMETERS.L,
        PARAMETERS.kappa2 / PARAMETERS.gF2,
        curvature,
    )
    np.testing.assert_allclose(curvature, expected, atol=4e-14)
    dF = np.zeros_like(metric_gradient)
    dF[1:, 1:, 0] = [
        [potential.dxx, potential.dxr, potential.dxy],
        [potential.dxr, potential.drr, potential.dry],
        [potential.dxy, potential.dry, potential.dyy],
    ]
    dF -= dF.swapaxes(1, 2).copy()
    covariant = (
        dF
        - np.einsum("dka,db->kab", full_connection, F)
        - np.einsum("dkb,ad->kab", full_connection, F)
    )
    np.testing.assert_allclose(
        divergence,
        volume * np.einsum("ka,b,kab", full_inverse, full_inverse[0], covariant),
        atol=5e-14,
    )
    if not scale:
        np.testing.assert_allclose(curvature, 0, atol=4e-14)
        assert abs(divergence) < 1e-13


def test_panel_derivatives_in_spacetime_order():
    # Distinct entries expose permutations of the mixed derivatives and the fields
    panel = np.arange(80.0).reshape(8, 10, 1, 1, 1)
    variation = field_jets_at(panel, panel + 1, 0, 0, 0)
    for index, jet in enumerate(variation):
        expected = 10 * index + np.array([0, 2, 1, 3, 5, 7, 9, 4, 8, 6])
        np.testing.assert_array_equal(np.real(jet), expected + 1)
        np.testing.assert_allclose(np.imag(jet) * 1e30, expected, atol=0, rtol=1e-15)


def test_parallel_audit_populates_every_tensor_component():
    from holograpy.spectral.equilibrium import ChannelProblem
    from holograpy.spectral.pointwise import (
        EquilibriumGeometry,
        PhysicalTensors,
        evaluate_equilibrium_panel,
    )

    channel = hp.Channel.mirrored(2 * np.pi, hp.Wall(1.25))
    problem = ChannelProblem(hp.Mesh().grid(channel), PARAMETERS)
    geometry = EquilibriumGeometry.from_problem(problem)
    nx, ny = len(problem.grid.x), len(problem.grid.y)
    panel = np.zeros((8, 10, 2, nx, ny))
    tensors = PhysicalTensors.allocate(2 * nx * ny)
    for components in tensors:
        components.fill(np.nan)
    evaluate_equilibrium_panel(
        geometry, panel, None, 0, np.arange(2), np.arange(ny), np.empty((0,) * 4), tensors
    )
    for components in tensors:
        assert np.isfinite(components).all()
    assert np.all(tensors.volume > 0)
    np.testing.assert_allclose(tensors.maxwell, 0, atol=1e-10)
