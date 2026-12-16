from math import pi
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import holograpy as hp
from holograpy.spectral.preconditioning import RNPreconditioner


def test_physical_wall_harmonics():
    channel = hp.Channel(2 * pi, hp.Wall(-2, (0.1,)), hp.Wall(2, (0.3,), (0.04,)))
    grid = hp.Mesh().grid(channel)
    assert not grid.half
    np.testing.assert_allclose(grid.width_cosines, [0.05])
    np.testing.assert_allclose(grid.center_cosines, [0.2])
    np.testing.assert_allclose(grid.center_sines, [0.02])
    with pytest.raises(ValueError, match="centerline"):
        hp.Mesh(half=True).grid(channel)


@pytest.mark.parametrize(
    "width, T, distances",
    [
        (60, None, (2, 0.65, 0.075, 0.0075, 0.00075, 0.000075, 0)),
        (60, 0.1, (16, 0.7 / 0.1, 2, 0.65, 0.075, 0.0075, 0.00075, 0.000075, 0)),
        (20, 0.2, (0.7 / 0.2, 2, 0.65, 0.075, 0.0075, 0.00075, 0.000075, 0)),
        (4, None, (0.65, 0.075, 0.0075, 0.00075, 0.000075, 0)),
    ],
)
def test_near_wall_mesh(width, T, distances):
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(width / 2, (0.01,)))
    mesh = hp.Mesh.near_wall(channel, order=10, nx=13, T=T)
    upper = 1 - 2 * np.array(distances) / width
    np.testing.assert_array_equal(mesh.transverse_breaks, np.r_[-upper[::-1], 0, upper])
    assert mesh.transverse_orders == (10,) * (2 * len(distances))
    assert mesh.radial_orders == (18, 10, 10, 10, 10)
    assert mesh.radial_breaks == (0, 0.9, 0.99, 0.999, 0.9999, 1)
    grid = mesh.grid(channel)
    assert grid.half and len(grid.x) == 13


def test_near_wall_moving_centerline():
    channel = hp.Channel(2 * pi, hp.Wall(-2), hp.Wall(2, (0.1,)))
    assert not hp.Mesh.near_wall(channel, order=6, nx=7).grid(channel).half
    with pytest.raises(ValueError, match="temperature"):
        hp.Mesh.near_wall(channel, order=6, nx=7, T=0)


@pytest.fixture(scope="module")
def charged_background():
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25))
    mesh = hp.Mesh((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), 5)
    return hp.solve_background(channel, T=np.float64(0.5), mu=np.float64(0.2), mesh=mesh)


def test_public_checkpoint_and_rejection(tmp_path, charged_background):
    background = charged_background
    assert background.converged and background.accepted
    assert background.diagnostics["physics_accepted"]
    path = tmp_path / "flat.npz"
    background.save(path)
    restored = hp.load_background(path)
    assert restored.diagnostics == background.diagnostics
    np.testing.assert_array_equal(restored.history, background.history)
    np.testing.assert_array_equal(restored.fields.bulk, background.fields.bulk)
    p = restored.parameters
    assert restored.grid.half
    rho = p.mu / (p.gF2 * hp.RNReference.from_parameters(p).zh)
    assert restored.mean_charge_density() == pytest.approx(rho, rel=1e-12)
    restored.diagnostics["accepted_background"] = False
    with pytest.raises(ValueError, match="checks"):
        restored.mean_charge_density()
    for solve in (hp.horizon_transport, hp.driven_current, hp.neutral_current, hp.charged_current):
        with pytest.raises(ValueError, match="checks"):
            solve(restored)


@pytest.mark.parametrize("has_history", [True, False])
def test_legacy_empty_newton_history(tmp_path, charged_background, has_history):
    path = tmp_path / "flat.npz"
    charged_background.save(path)
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files if key != "history"}
    if has_history:
        # The 0.1.0 recycled solver saved a vector when no correction was needed.
        data["history"] = np.empty(0)
    np.savez(path, **data)

    restored = hp.load_background(path).require_accepted()
    assert restored.history.shape == (0, 5)
    assert not restored.history.flags.writeable


def test_recycled_newton_matches_default(charged_background):
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25))
    mesh = hp.Mesh((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), 5)
    recycled = hp.solve_background(channel, T=0.5, mu=0.2, mesh=mesh, recycled=True)
    assert recycled.accepted
    assert recycled.history.shape == charged_background.history.shape == (0, 5)
    np.testing.assert_allclose(recycled.fields.bulk, charged_background.fields.bulk, atol=1e-8)


def test_flux_normalization(charged_background):
    response = hp.horizon_transport(charged_background, nx=5, ny=8)
    horizon = response.horizon
    weights = horizon.grid.integration_weights
    velocity_profile, electric_profile = response.profiles
    assert velocity_profile is response.profiles.unit_velocity_flux
    assert electric_profile is response.profiles.unit_electric_flux
    p = charged_background.parameters
    for (vx, jx), heat, current in ((velocity_profile, 2 * pi, 0), (electric_profile, 0, 1)):
        heat_flux = (2 * pi * p.T / p.kappa2 * horizon.root * vx) @ weights
        electric_flux = (horizon.root * jx + horizon.density * vx) @ weights
        np.testing.assert_allclose(heat_flux, heat, atol=1e-12)
        np.testing.assert_allclose(electric_flux, current, atol=1e-12)


def test_driven_current(charged_background):
    assert hp.fixed_current is hp.driven_current
    grid = dict(longitudinal_points=5, transverse_intervals=8, inverse_slip=1)
    flow = hp.driven_current(charged_background, drive=0.5, **grid)
    assert flow.info == 0
    assert flow.residual_norm <= flow.tolerance
    assert flow.power_mismatch < 1e-8
    reverse = hp.driven_current(charged_background, drive=-1, **grid)
    np.testing.assert_allclose(reverse.current, -2 * flow.current, atol=1e-12)
    with pytest.raises(ValueError, match="driven_current"):
        hp.neutral_current(charged_background)


def test_charged_boundary_current():
    checkpoint = Path(__file__).resolve().parents[1] / "examples/data/wall-slice.npz"
    background = hp.load_background(checkpoint)
    resolution = dict(longitudinal_points=17, transverse_intervals=24)
    coarse = hp.charged_current(background, radial_intervals=12, **resolution)
    flow = hp.charged_current(background, radial_intervals=20, **resolution)
    reverse = hp.charged_current(background, drive=-0.5, radial_intervals=20, **resolution)
    assert coarse.converged and flow.converged and reverse.converged
    np.testing.assert_allclose(flow.cartesian_current, coarse.cartesian_current, atol=0.02)
    np.testing.assert_allclose(flow.cartesian_heat_current, coarse.cartesian_heat_current, atol=0.1)
    np.testing.assert_allclose(reverse.cartesian_current, -0.5 * flow.cartesian_current, atol=1e-8)
    np.testing.assert_allclose(
        reverse.cartesian_heat_current, -0.5 * flow.cartesian_heat_current, atol=1e-8
    )
    for boundary, sections, horizon in (
        (flow.boundary_current, flow.section_current, flow.horizon.current),
        (flow.boundary_heat_current, flow.section_heat_current, flow.horizon.heat_current),
    ):
        horizon_flux = horizon[0] @ flow.horizon.grid.integration_weights
        np.testing.assert_allclose(sections, horizon_flux.mean(), rtol=1e-10)
        np.testing.assert_allclose(boundary[1, :, [0, -1]], 0, atol=1e-9)
    assert np.max(abs(flow.charge_stream[-1] - flow.charge_stream[0])) > 1
    assert np.max(abs(flow.heat_stream[-1] - flow.heat_stream[0])) > 1


def test_neutral_ripple():
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25, cosines=(0.00125,)))
    background = hp.solve_background(channel, T=0.5)
    assert background.mean_charge_density() == 0.0
    flow = hp.neutral_current(background, transverse_intervals=48, atol=1e-8)
    assert flow.converged
    np.testing.assert_allclose(flow.section_current[-1], 2.49999816, rtol=1e-8)
    np.testing.assert_allclose(
        flow.stream[0], flow.horizon_stream, atol=flow.bulk_residual_tolerance
    )
    np.testing.assert_allclose(
        flow.stream[..., -1] - flow.stream[..., 0], flow.section_current, rtol=1e-12
    )
    reverse = hp.neutral_current(background, drive=-1, transverse_intervals=48, atol=1e-8)
    assert reverse.converged
    np.testing.assert_allclose(reverse.cartesian_current, -flow.cartesian_current, atol=1e-12)
    unresolved = hp.neutral_current(background, maxiter=0)
    assert not unresolved.converged
    assert unresolved.horizon_info != 0
    assert unresolved.horizon_residual_norm > unresolved.horizon_residual_tolerance
    with pytest.raises(ValueError, match="neutral_current"):
        hp.driven_current(background)
    with pytest.raises(ValueError, match="neutral_current"):
        hp.charged_current(background)
    dilute = hp.solve_background(channel, T=0.5, mu=1e-7, seed=background)
    charged = hp.charged_current(dilute, transverse_intervals=48, atol=1e-8)
    assert charged.converged
    np.testing.assert_allclose(charged.cartesian_current, flow.cartesian_current, atol=2e-8)


@pytest.mark.parametrize("recycled", [False, True])
def test_rn_setup_only_for_newton_corrections(recycled):
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25, cosines=(0.00125,)))
    mesh = hp.Mesh((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), 5)
    options = dict(T=0.5, mu=0.2, mesh=mesh, recycled=recycled)
    with patch.object(
        RNPreconditioner, "__init__", autospec=True, side_effect=RNPreconditioner.__init__
    ) as setup:
        stopped = hp.solve_background(channel, max_steps=0, **options)
        assert stopped.diagnostics["root_reason"] == "maximum Newton steps"
        setup.assert_not_called()
        solved = hp.solve_background(channel, **options)
        assert solved.converged and len(solved.history) >= 2
        setup.assert_called_once()
        seeded = hp.solve_background(channel, seed=solved, **options)
        assert seeded.converged and len(seeded.history) == 0
        setup.assert_called_once()


@pytest.mark.parametrize("recycled, restart", [(False, 25), (False, 1), (True, 1)])
def test_newton_step_history(recycled, restart):
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25, cosines=(0.00125,)))
    mesh = hp.Mesh((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), 5)
    steps = []

    def record(iteration, maximum, iterations, damping, fields):
        steps.append((iteration, maximum, iterations, damping, fields.bulk.copy()))

    background = hp.solve_background(
        channel,
        T=0.5,
        mesh=mesh,
        recycled=recycled,
        restart=restart,
        cycles=1,
        max_steps=1,
        callback=record,
    )
    assert background.history.shape == (1, 5)
    index, initial, iterations, _, damping = background.history[0]
    final = background.diagnostics["root_residual"]
    assert index == 0 and 0 < iterations <= restart
    if restart == 1 and not recycled:
        assert background.diagnostics["root_reason"] == "GMRES: iteration limit"
        assert not steps and damping == 0 and final == initial
        np.testing.assert_array_equal(background.fields.bulk, 0)
    else:
        assert background.diagnostics["root_reason"] == "maximum Newton steps"
        assert len(steps) == 1 and damping > 0 and final < initial
        assert steps[0][:4] == (index, final, iterations, damping)
        np.testing.assert_array_equal(steps[0][4], background.fields.bulk)


def test_charged_ripple_with_wall_scalar(tmp_path):
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25, cosines=(0.00125,)))
    standard = hp.solve_background(channel, T=0.5, mu=0.2, kw=0.01)
    recycled = hp.solve_background(channel, T=0.5, mu=0.2, kw=0.01, recycled=True)
    for background in (standard, recycled):
        assert background.accepted
        assert len(background.history) >= 2
        wall = background.wall_scalar(-1)
        assert wall.scalar_residual < 1e-12
        np.testing.assert_allclose(wall.horizon_gradient.mean(), 0.01, atol=1e-14, rtol=0)
    np.testing.assert_allclose(recycled.fields.bulk, standard.fields.bulk, atol=1e-8, rtol=0)

    path = tmp_path / "ripple.npz"
    standard.save(path)
    audit = hp.load_background(path).audit()
    assert audit["accepted_background"]
    for key in ("solved", "dense", "horizon", "dense_horizon"):
        for name, value in standard.diagnostics[key].items():
            np.testing.assert_allclose(audit[key][name], value, rtol=1e-10, atol=1e-13)


def test_neutral_planar_response_matches_master_field():
    response = hp.planar_response(2, chemical_potential=0, audit=True)
    tau = hp.neutral_profile(2)[0]
    np.testing.assert_allclose(response["horizon_metric"], 2 * tau, rtol=1e-9)
    assert response["S_electric_over_eta"] == 0
    assert response["residual_max"] < 1e-10
    coarse, fine = response["enriched_audit"]
    assert fine["einstein_max"] < 1e-3 * coarse["einstein_max"]


def test_editable_seed_loses_acceptance(tmp_path, charged_background):
    background = charged_background.require_accepted()
    path = tmp_path / "background.npz"
    background.save(path)
    for solution in (background, hp.load_background(path)):
        with pytest.raises(ValueError, match="read-only"):
            solution.fields.bulk[2, 1, 0, 0] += 0.05
        seed = solution.editable_copy()
        seed.fields.bulk[2, 1, 0, 0] += 0.05
        assert seed.history.shape == (0, 5) and not seed.diagnostics
        assert not seed.audit()["accepted_background"]
        assert not seed.accepted and seed.converged is None
        with pytest.raises(ValueError, match="checks"):
            hp.horizon_transport(seed)
        assert solution.accepted and solution.fields.bulk[2, 1, 0, 0] == 0

    seed.save(path)
    assert not hp.load_background(path).accepted
    seed.fields.bulk.fill(0)
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25))
    mesh = hp.Mesh((5, 5), (0, 0.85, 1), (5, 5), (-1, 0, 1), 5)
    continued = hp.solve_background(channel, T=0.5, mu=0.2, mesh=mesh, seed=seed)
    assert continued.accepted and not seed.accepted
