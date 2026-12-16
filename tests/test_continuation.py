"""Exercise Newton and both physical audits at the resolution of the bundled checkpoint."""

from math import pi
from pathlib import Path

import numpy as np

import holograpy as hp


def test_wall_slice_continuation():
    seed = hp.load_background(Path(__file__).parents[1] / "examples/data/wall-slice.npz")
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(6, (0.101,)))
    mesh = hp.Mesh.near_wall(channel, order=10, nx=17)
    result = hp.solve_background(channel, T=0.5, mu=2.5, seed=seed, mesh=mesh).require_accepted()
    assert result.fields.bulk.size == seed.fields.bulk.size == 649264
    assert result.diagnostics["root_residual"] <= 1e-8
    assert result.diagnostics["dense"]["einstein_max"] < 1e-4
    assert result.diagnostics["dense_horizon"]["einstein_max"] < 1e-4
    assert np.all(result.history[:, 4] > 0)
    assert not np.shares_memory(result.fields.bulk, seed.fields.bulk)
    assert np.max(abs(result.fields.bulk - seed.fields.bulk)) > 1e-6
