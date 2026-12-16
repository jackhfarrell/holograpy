"""Independent checks of the weak horizon equations and the stream normalization."""

from pathlib import Path

import numpy as np
import pytest

import holograpy as hp
from holograpy.spectral._stokes import HorizonStokes

CHECKPOINT = Path(__file__).parents[1] / "examples/data/wall-slice.npz"


@pytest.mark.parametrize("slip", [0.0, 0.7])
def test_stokes_is_the_variation_of_dissipation(slip):
    background = hp.load_background(CHECKPOINT)
    stokes = HorizonStokes(
        background.problem,
        background.fields,
        longitudinal_points=7,
        transverse_intervals=8,
        inverse_slip=slip,
    )
    x, y = np.random.default_rng(37).normal(size=(2, stokes.size))
    Ax, Ay = stokes.apply(x), stokes.apply(y)
    assert x @ Ax > 0
    np.testing.assert_allclose(x @ Ay, y @ Ax, rtol=1e-12)

    def independent_power(coefficients):
        velocity_stream = stokes.reconstruct_stream(coefficients[: stokes.stream_size])
        charge_stream = stokes.reconstruct_stream(coefficients[stokes.stream_size :])
        velocity = stokes.velocity(velocity_stream)
        current = stokes.current(charge_stream)
        # Contract all four strain components, independently of the packed weak form
        covector = np.einsum("...ij,j...->i...", stokes.metric, velocity)
        partial = np.stack((stokes.grid.Dx @ covector, covector @ stokes.grid.Dy.T))
        derivative = partial - np.einsum("...kij,k...->ij...", stokes.connection, covector)
        strain = (derivative + derivative.swapaxes(0, 1)) / 2
        viscous = np.einsum(
            "ij...,kl...,...ik,...jl->...", strain, strain, stokes.inverse, stokes.inverse
        )
        relative = (current - stokes.density * velocity) / stokes.root
        ohmic = np.einsum("i...,...ij,j...->...", relative, stokes.metric, relative)
        parameters = background.parameters
        result = np.sum(
            stokes.root * stokes.weights * (viscous / parameters.kappa2 + parameters.gF2 * ohmic)
        )
        if slip:
            dx = stokes.grid.length / len(stokes.grid.x)
            drag = slip * background.problem.reference.zh / (2 * parameters.kappa2 * parameters.L)
            result += (
                drag
                * dx
                * np.sum(stokes.metric[:, [0, -1], 0, 0] ** 1.5 * velocity[0][:, [0, -1]] ** 2)
            )
        np.testing.assert_allclose(stokes.dissipated_power(velocity, current), result, rtol=2e-14)
        return result

    np.testing.assert_allclose(independent_power(x), x @ Ax, rtol=1e-13)
    np.testing.assert_allclose(
        (independent_power(x + y) - independent_power(x - y)) / 4, y @ Ax, rtol=1e-12
    )


def test_charged_profiles_converge_with_radial_resolution():
    background = hp.load_background(CHECKPOINT)
    flows = [
        hp.charged_current(
            background, radial_intervals=n, longitudinal_points=17, transverse_intervals=24
        )
        for n in (8, 16, 32)
    ]
    assert all(f.converged for f in flows)
    for name in ("cartesian_current", "cartesian_heat_current"):
        coarse, medium, fine = (getattr(f, name) for f in flows)
        assert np.max(abs(fine - medium)) < 0.2 * np.max(abs(medium - coarse))


def test_current_pushforward_on_moving_centerline():
    from holograpy.spectral._maxwell import _reconstruct_boundary_current
    from holograpy.spectral.grid import PeriodicGrid

    grid = PeriodicGrid.periodic(4, 13, 10, 2 * np.pi, 2.5)
    grid.h = 1 + 0.1 * np.cos(grid.x)
    grid.dh = -0.1 * np.sin(grid.x)
    grid.dcenter = 0.03 * np.cos(grid.x)
    # A stream equal to the physical Y coordinate generates unit Cartesian current
    dx = grid.dcenter[:, None] + grid.dh[:, None] * grid.y
    dy = np.broadcast_to(grid.h[:, None], dx.shape)
    mapped, cartesian = _reconstruct_boundary_current(grid, dx, dy)
    np.testing.assert_allclose(cartesian[0], 1, atol=1e-15)
    np.testing.assert_allclose(cartesian[1], 0, atol=1e-15)
    np.testing.assert_allclose(
        mapped[0] @ grid.integration_weights, grid.width * grid.h, rtol=1e-14
    )
