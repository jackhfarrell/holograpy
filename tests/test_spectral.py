import json
from os import environ

import numpy as np
import pytest

from holograpy.spectral._charged import ChargedStreamProblem
from holograpy.spectral._maxwell import solve_neutral_boundary_current
from holograpy.spectral._rn_assembly import assemble_bulk_polynomial
from holograpy.spectral.background import load_background, save_background
from holograpy.spectral.equilibrium import ChannelProblem, Fields
from holograpy.spectral.grid import PeriodicGrid, make_grid
from holograpy.spectral.parameters import Parameters
from holograpy.spectral.preconditioning import RNPreconditioner, _same_block


def small_grid(**geometry):
    return make_grid((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), nx=5, width=2, **geometry)


@pytest.mark.skipif(
    not environ.get("HOLOGRAPY_CPP_RN_ASSEMBLY"), reason="requires a built C++ assembly library"
)
@pytest.mark.parametrize(("half", "coupled", "mu"), [(True, False, 0.2), (False, True, 0.0)])
def test_cpp_rn_assembly_matches_python(half, coupled, mu):
    grid = small_grid(half=half)
    params = Parameters(T=0.5, W=grid.width, mu=mu)
    problem = ChannelProblem(grid, params, linearization=False)
    preconditioner = RNPreconditioner(problem, coupled=coupled, spectral=not half)
    fields = [[coupled or _same_block(eq, field) for field in range(8)] for eq in range(8)]
    bulk_matrices = assemble_bulk_polynomial(
        environ["HOLOGRAPY_CPP_RN_ASSEMBLY"],
        preconditioner.coefficients[0],
        preconditioner.radial_stencils,
        preconditioner.transverse_stencils,
        fields,
    )
    for power, bulk in enumerate(bulk_matrices):
        assert bulk is not None
        native = preconditioner.polynomial[power]
        reference = preconditioner.differential_operator(0, power=power)
        np.testing.assert_array_equal(native.indptr, reference.indptr)
        np.testing.assert_array_equal(native.indices, reference.indices)
        np.testing.assert_array_equal(native.data, reference.data)


def test_background_keeps_width_and_centerline(tmp_path):
    grid = small_grid(
        width_cosines=(0.01,), center_cosines=(0.02,), center_sines=(0.03,), warp_roughness=True
    )
    problem = ChannelProblem(grid, Parameters(T=0.5, W=grid.width), linearization=False)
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
    problem = ChannelProblem(grid, linearization=False)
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


def test_planar_neutral_current():
    grid = small_grid(half=True)
    params = Parameters(T=0.5, W=grid.width, gF2=2.0)
    problem = ChannelProblem(grid, params, linearization=False)
    result = solve_neutral_boundary_current(problem, Fields.zeros(grid), drive=0.25)
    assert result.converged
    np.testing.assert_allclose(result.cartesian_current[0], 0.25 / params.gF2, atol=1e-12)
    np.testing.assert_allclose(result.cartesian_current[1], 0, atol=1e-12)
    np.testing.assert_allclose(result.section_current, 0.25 * grid.width / params.gF2, atol=1e-12)


def test_charged_bulk_equations_on_rn():
    source = small_grid()
    params = Parameters(T=0.5, W=source.width, mu=2.5)
    problem = ChannelProblem(source, params, linearization=False)
    grid = PeriodicGrid.periodic(18, 5, 4, source.length, source.width)
    shape = (len(grid.r), len(grid.x), len(grid.y))
    operator = ChargedStreamProblem(problem, grid, np.zeros((8, *shape)))
    rho = grid.r[:, None, None]
    wave = 2 * np.pi / grid.length
    mode = np.broadcast_to(np.cos(wave * grid.x)[None, :, None], shape)
    equations, _ = operator.equation(np.stack((rho**2 * mode, rho**3 * mode)))

    zh, Q2 = problem.reference.zh, problem.reference.Q2
    mu = params.mu
    s = 1 - rho
    fhat = 1 + s + s**2 - Q2 * s**3
    twist_r = (3 + 2 * mu) * rho**2 / zh
    inverse_lapse = (zh / params.L) ** 2 * s**2 / fhat
    electric = 2 * rho / zh - wave**2 * zh * rho**2 / fhat
    electric -= 2 * params.kappa2 / params.gF2 * mu * inverse_lapse * twist_r
    heat = s * (2 * twist_r - wave**2 * zh * (1 + mu) * rho**3 / fhat)
    heat += (-s - 2 * rho + s * rho * (1 + 2 * s - 3 * Q2 * s**2) / fhat) * twist_r
    np.testing.assert_allclose(equations, np.stack((electric * mode, heat * mode)), atol=1e-9)
