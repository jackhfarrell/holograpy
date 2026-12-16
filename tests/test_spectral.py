import json
from types import SimpleNamespace

import numpy as np
import pytest

from holograpy.spectral._charged import ChargedStreamProblem
from holograpy.spectral._maxwell import _transport_geometry, solve_neutral_boundary_current
from holograpy.spectral.background import load_background, save_background
from holograpy.spectral.equilibrium import ChannelProblem, Fields
from holograpy.spectral.grid import PeriodicGrid, make_grid
from holograpy.spectral.parameters import Parameters


def small_grid(**geometry):
    return make_grid((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), nx=5, width=2, **geometry)


def test_background_keeps_width_and_centerline(tmp_path):
    grid = small_grid(
        width_cosines=(0.01,), center_cosines=(0.02,), center_sines=(0.03,), warp_roughness=True
    )
    problem = ChannelProblem(grid, Parameters(T=0.5, W=grid.width))
    fields = Fields.zeros(grid)
    fields.bulk[2, 0, 1, 2] = 0.125
    path = tmp_path / "background.npz"
    save_background(path, problem, fields, {})

    restored, values = load_background(path, operators=False)
    assert restored.parameters == problem.parameters
    np.testing.assert_array_equal(restored.grid.h, grid.h)
    np.testing.assert_array_equal(restored.grid.center, grid.center)
    np.testing.assert_array_equal(values.bulk, fields.bulk)


def test_checkpoint_without_centerline_modes_is_straight(tmp_path):
    grid = small_grid(half=True)
    problem = ChannelProblem(grid)
    path = tmp_path / "background.npz"
    save_background(path, problem, Fields.zeros(grid), {})
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        bulk = saved["bulk"]
    del metadata["center_cosines"], metadata["center_sines"]
    np.savez(path, bulk=bulk, metadata=json.dumps(metadata))
    restored, _ = load_background(path, operators=False)
    np.testing.assert_array_equal(restored.grid.center, 0)

    np.savez(path, bulk=bulk[:, :, :-1], metadata=json.dumps(metadata))
    with pytest.raises(ValueError, match="checkpoint shape"):
        load_background(path, operators=False)

    metadata["corner_subtraction"] = dict(version=2)
    np.savez(path, bulk=bulk, metadata=json.dumps(metadata))
    with pytest.raises(ValueError, match="does not support"):
        load_background(path, operators=False)


def test_radial_derivatives_and_transport_interpolation():
    source = small_grid()
    fields = Fields.zeros(source)
    # The same polynomial is quartic in the physical radius and quadratic in rho
    coefficients = source.radial.projection @ source.r**4
    np.testing.assert_allclose(source.D_r @ coefficients, 4 * source.r**3, atol=1e-12)
    np.testing.assert_allclose(source.D_rr @ coefficients, 12 * source.r**2, atol=1e-10)
    for patch in source.transverse.patches:
        fields.bulk[0, :, :, patch.start] = coefficients[:, None]

    grid, bulk = _transport_geometry(ChannelProblem(source), fields, 8, 6, 5)
    np.testing.assert_array_equal(grid.rho[[0, -1]], [0, 1])
    values = bulk[0, :, 0, 0]
    np.testing.assert_allclose(values, grid.rho**2, atol=1e-14)
    np.testing.assert_allclose(grid.D_rho @ values, 2 * grid.rho, atol=1e-12)


def test_horizon_quadrature_with_legacy_radial_name():
    source = small_grid()
    fields = Fields.zeros(source)
    fields.bulk[0, 0, :, 0] = 1
    sample = SimpleNamespace(
        x=source.x,
        Dx=source.Dx,
        r=np.array([0.0]),
        y=source.y,
        logical_y=2 * source.y / source.width,
    )
    _, bulk = _transport_geometry(ChannelProblem(source), fields, 1, 1, 5, target_grid=sample)
    np.testing.assert_allclose(bulk[0, 0, :, 0], 1, atol=1e-14)


def test_planar_neutral_current():
    grid = small_grid(half=True)
    params = Parameters(T=0.5, W=grid.width, gF2=2.0)
    problem = ChannelProblem(grid, params)
    result = solve_neutral_boundary_current(problem, Fields.zeros(grid), drive=0.25)
    assert result.converged
    np.testing.assert_allclose(result.cartesian_current[0], 0.25 / params.gF2, atol=1e-12)
    np.testing.assert_allclose(result.cartesian_current[1], 0, atol=1e-12)
    np.testing.assert_allclose(result.section_current, 0.25 * grid.width / params.gF2, atol=1e-12)


def test_charged_bulk_equations_on_rn():
    source = small_grid()
    params = Parameters(T=0.5, W=source.width, mu=2.5)
    problem = ChannelProblem(source, params)
    grid = PeriodicGrid.periodic(18, 5, 4, source.length, source.width)
    shape = (len(grid.rho), len(grid.x), len(grid.y))
    operator = ChargedStreamProblem(problem, grid, np.zeros((8, *shape)))
    rho = grid.rho[:, None, None]
    wave = 2 * np.pi / grid.length
    mode = np.broadcast_to(np.cos(wave * grid.x)[None, :, None], shape)
    equations, _ = operator.stream_equations(np.stack((rho**2 * mode, rho**3 * mode)))

    zh, Q2 = problem.reference.zh, problem.reference.Q2
    mu = params.mu
    s = 1 - rho
    fhat = 1 + s + s**2 - Q2 * s**3
    twist_rho = (3 + 2 * mu) * rho**2 / zh
    inverse_lapse = (zh / params.L) ** 2 * s**2 / fhat
    electric = 2 * rho / zh - wave**2 * zh * rho**2 / fhat
    electric -= 2 * params.kappa2 / params.gF2 * mu * inverse_lapse * twist_rho
    heat = s * (2 * twist_rho - wave**2 * zh * (1 + mu) * rho**3 / fhat)
    heat += (-s - 2 * rho + s * rho * (1 + 2 * s - 3 * Q2 * s**2) / fhat) * twist_rho
    np.testing.assert_allclose(equations, np.stack((electric * mode, heat * mode)), atol=1e-9)


def test_transport_reflection_of_checkpoint_fields():
    source = small_grid(half=True)
    fields = Fields.zeros(source)
    for patch in source.radial.patches:
        fields.bulk[:, patch.start, :, 0] = np.arange(1, 9)[:, None]
    _, bulk = _transport_geometry(ChannelProblem(source), fields, 4, 6, 5)
    # In modal_fields_v1 the corrections F and B multiply one transverse differential
    np.testing.assert_allclose(bulk[:, 0, 0, -1], [1, 2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_allclose(bulk[:, 0, 0, 0], [1, 2, 3, 4, 5, -6, -7, 8])
