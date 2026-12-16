from math import pi

import numpy as np
import pytest

import holograpy as hp
from holograpy.spectral.equilibrium import ChannelProblem, Fields
from holograpy.spectral.preconditioning import (
    RNPreconditioner,
    _assemble_strip_operator,
    _derivative_stencils,
    _rn_linearization_coefficients,
)

RIPPLE = hp.Channel.mirrored(2 * pi, hp.Wall(1.25, (0.00125,)))
SMALL = hp.Mesh((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), 5)


@pytest.mark.parametrize("nx", [13, 315])
def test_modal_derivatives_on_thin_patch(nx):
    mesh = hp.Mesh((6,), (0, 1), (5, 5, 5, 5), (-1, -0.99999, 0, 0.99999, 1), nx)
    g = mesh.grid(RIPPLE)
    c = Fields.zeros(g).bulk[0].astype(complex)
    patch = g.transverse.patches[-1]
    c[0, :, patch.start] = np.sin(2 * g.x) + 1e-30j * np.cos(3 * g.x)
    c[0, :, patch.start + 2] = 1e-18
    d = g.differentiate(c)
    np.testing.assert_allclose(d.dx[0, :, -1].real, 2 * np.cos(2 * g.x), atol=1e-12)
    np.testing.assert_allclose(d.dxx[0, :, -1].imag * 1e30, -9 * np.cos(3 * g.x), atol=1e-10)
    np.testing.assert_allclose(d.dyy[:, :, patch], 16e-18 / np.ptp(g.y[patch]) ** 2, rtol=1e-12)


@pytest.mark.parametrize("mu", [0, 0.2])
def test_rn_inverse_recovers_strip_rhs(mu):
    g = SMALL.grid(RIPPLE)
    p = ChannelProblem(g, hp.Parameters(T=0.5, mu=mu, W=g.width))
    patches = g.radial.patches
    polynomial = _assemble_strip_operator(
        p,
        _rn_linearization_coefficients(p),
        _derivative_stencils(g.r, patches, 5, even=True),
        _derivative_stencils(g.y, g.transverse.patches, 5),
    )
    rhs = np.random.default_rng(11).normal(size=p.bulk_shape)
    correction = np.empty_like(rhs)
    RNPreconditioner(p).precondition_into(rhs.ravel(), correction.ravel())
    nodal = np.stack([g.evaluate(c) for c in correction])
    if not mu:
        np.testing.assert_array_equal(correction[7], rhs[7])
        nodal[7] = correction[7]
    for k in range(len(g.x) // 2 + 1):
        matrix = polynomial[0] + 1j * k * polynomial[1] - k * k * polynomial[2]
        x = np.fft.rfft(nodal, axis=2)[:, :, k].ravel()
        b = np.fft.rfft(rhs, axis=2)[:, :, k].ravel()
        np.testing.assert_allclose(matrix @ x, b, atol=2e-9, rtol=1e-10)


@pytest.mark.parametrize("recycled", [False, True])
def test_right_preconditioning_and_cycle_budget(recycled):
    from scipy.sparse.linalg import aslinearoperator

    from holograpy.spectral.linalg import right_gmres

    A = aslinearoperator(np.diag(np.arange(1.0, 9.0)) + np.eye(8, k=1))
    M = aslinearoperator(np.diag(np.linspace(1, 2, 8)))
    rhs = np.arange(1.0, 9.0)
    outer = [] if recycled else None
    result = right_gmres(A, rhs, M, restart=2, cycles=2, rtol=1e-12, atol=0, outer=outer)
    assert result.iterations == 4 and not result.converged
    assert result.residual_norm == pytest.approx(np.linalg.norm(rhs - A @ result.solution))
    if recycled:
        assert len(outer) == 1 and outer[0][1] is None
    result = right_gmres(A, rhs, M, restart=8, cycles=3, rtol=1e-12, atol=0, outer=outer)
    assert result.converged
    np.testing.assert_allclose(A @ result.solution, rhs, atol=1e-11)


def test_reflection_and_checkpoint_continuation(tmp_path):
    half = hp.solve_background(RIPPLE, T=0.5, mu=0.2).require_accepted()
    path = tmp_path / "half.npz"
    half.save(path)
    restored = hp.load_background(path)
    assert type(half.problem) is type(restored.problem)
    assert not hasattr(half.problem, "bulk_operator")
    continued = hp.solve_background(RIPPLE, T=0.5, mu=0.2, seed=path, mesh=hp.Mesh(nx=17))
    full = hp.solve_background(RIPPLE, T=0.5, mu=0.2, mesh=hp.Mesh(nx=17, half=False))
    for b in (continued, full):
        assert b.accepted and b.diagnostics["dense"]["einstein_max"] < 1e-3
        assert b.diagnostics["dense_horizon"]["deturck_max"] < 1e-4
    np.testing.assert_allclose(
        full.fields.bulk[..., -len(continued.grid.y) :], continued.fields.bulk, atol=1e-8, rtol=0
    )
    assert continued.mean_charge_density() == pytest.approx(full.mean_charge_density(), rel=1e-8)


def test_frozen_scalar_matches_full_complex_solve(monkeypatch):
    from holograpy.spectral import wall_axion

    channel = hp.Channel(2 * pi, hp.Wall(-1.25), hp.Wall(1.25, (0.002,)))
    g = SMALL.grid(channel)
    p = ChannelProblem(g, hp.Parameters(T=0.5, mu=0.2, W=g.width, kw=0.1))
    rng = np.random.default_rng(85)
    values = rng.normal(scale=1e-5, size=p.bulk_shape)
    direction = rng.normal(size=p.bulk_shape)
    perturbed = Fields(values + 1e-30j * direction)
    expected = dict(wall_axion.wall_solutions(p, perturbed))
    frozen = wall_axion.freeze_walls(p, Fields(values))
    monkeypatch.setattr(wall_axion, "splu", lambda _: pytest.fail("refactored a frozen wall"))
    for side in (0, -1):
        actual = wall_axion.solve_wall(p, Fields(direction), side, frozen=frozen[side])
        np.testing.assert_allclose(
            actual.scaled_rows.imag * 1e30,
            expected[side].scaled_rows.imag * 1e30,
            rtol=1e-10,
            atol=1e-12,
        )


@pytest.mark.parametrize("kw", [0, 0.1])
def test_jacobian_matches_centered_difference(kw):
    g = SMALL.grid(RIPPLE)
    p = ChannelProblem(g, hp.Parameters(T=0.5, mu=0.2, W=g.width, kw=kw))
    rng = np.random.default_rng(123)
    direction = rng.normal(scale=0.01, size=p.bulk_shape)
    for scale in (0, 1e-5):
        x = rng.normal(scale=scale, size=p.bulk_shape)
        p.set_linearization(x)
        jvp = p.jvp_into(direction.ravel(), np.empty(p.size))
        h = 1e-5
        fd = (p.residual(Fields(x + h * direction)) - p.residual(Fields(x - h * direction))) / (
            2 * h
        )
        assert np.linalg.norm(jvp - fd) < 1e-8 * np.linalg.norm(jvp)


def test_restriction_on_split_patches_and_shifted_periods():
    from holograpy.spectral.fourier import projection
    from holograpy.spectral.grid import transfer_fields

    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25))
    coarse = hp.Mesh((6,), (0, 1), (5, 5), (-1, 0, 1), 9).grid(channel)
    fine = hp.Mesh((7, 6), (0, 0.7, 1), (5, 6, 6, 5), (-1, -0.85, 0, 0.85, 1), 15).grid(channel)
    values = Fields.zeros(coarse).bulk
    values[0, 2, :, 3] = np.cos(3 * coarse.x)
    coeff = transfer_fields(coarse, values, fine)
    rho = 2 * fine.r**2 - 1
    y = 4 * fine.y / fine.width - 1
    expected = (2 * rho**2 - 1)[:, None, None] * np.cos(3 * fine.x)[:, None] * (4 * y**3 - 3 * y)
    np.testing.assert_allclose(fine.evaluate(coeff[0]), expected, atol=1e-13)
    np.testing.assert_allclose(
        fine.horizon_values(coeff[0]), np.cos(3 * fine.x)[:, None] * (4 * y**3 - 3 * y), atol=1e-13
    )
    with pytest.raises(ValueError, match="patch"):
        transfer_fields(fine, coeff, coarse)

    x = np.array([-4 * pi, 0.1, 2 * pi, 3 * pi + 0.01])
    transfer = projection(x, coarse.x, coarse.length, 2)
    samples = np.sin(2 * coarse.x) + np.cos(3 * coarse.x)
    np.testing.assert_allclose(transfer @ samples, np.sin(2 * x), atol=2e-14)


def test_tiny_centerline_keeps_its_amplitude():
    from holograpy.spectral.warped import wall_profile_jets

    g = hp.Mesh().grid(hp.Channel(2 * pi, hp.Wall(-1, (1e-19,)), hp.Wall(1, (1e-19,))))
    expected = 1e-19 * np.cos(g.x)
    np.testing.assert_allclose(g.center, expected, rtol=1e-14)
    np.testing.assert_allclose(wall_profile_jets(g, 0.4)[3, -1, :, 0], expected, rtol=1e-14)


@pytest.mark.parametrize("imaginary", [0.0, 0.5])
def test_shared_strip_solve_preserves_both_quadratures(imaginary):
    from scipy.sparse import csc_matrix

    from holograpy.spectral.fourier import solve_modes, sparse_inverse

    matrix = np.array([[2.0, -0.3], [0.4, 3.0]])
    if imaginary:
        matrix = matrix + 1j * imaginary * np.eye(2)
    solve = sparse_inverse(csc_matrix(matrix), np.array([0.25, 3.0]))
    x = np.random.default_rng(19).normal(size=(2, 11))
    modes = np.fft.rfft(x, axis=1)
    expected = np.fft.irfft(np.linalg.solve(matrix, modes), n=11, axis=1)
    np.testing.assert_allclose(solve_modes(x, 1, [solve] * 6), expected, atol=2e-15)
