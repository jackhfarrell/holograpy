"""Compare the affine pullback and Ricci contractions on identical deformed RN grids."""

import numpy as np
from numba import njit, prange

import holograpy as hp
from holograpy.spectral import pointwise, static_tensors, warped

POLYNOMIAL = hasattr(warped, "reference_polynomials")


def prepare_reference(grid, parameters, reference):
    profiles = (warped.height_jets if POLYNOMIAL else warped.wall_profile_jets)(grid, reference.zh)
    if POLYNOMIAL:
        planar_connection = pointwise.reference_radial(grid, reference, parameters)
        return warped.reference_polynomials(*planar_connection, profiles, grid.r)
    return profiles, warped.planar_rn_geometry(grid.r[:-1], reference, parameters.L)[1]


@njit(parallel=True)
def evaluate_pullback(r, nx, y, table, connection, connection_gradient):
    for point in prange(len(connection)):
        i, x, j = point // (nx * len(y)), point // len(y) % nx, point % len(y)
        if POLYNOMIAL:
            warped.fill_reference(table, i, x, y[j], connection[point], connection_gradient[point])
        else:
            profiles, planar_connection = table
            map_gradient = warped.transverse_map_gradient(profiles[:, i, x], r[i], y[j])
            warped.pull_back_rn_connection(
                planar_connection[i], map_gradient, connection[point], connection_gradient[point]
            )


@njit(parallel=True)
def ricci_index_loops(connection, connection_gradient, ricci_tensor):
    for p in prange(len(connection)):
        for a in range(4):
            for b in range(4):
                value = 0.0
                for c in range(4):
                    value += connection_gradient[p, c, c, a, b] - connection_gradient[p, b, c, a, c]
                    for d in range(4):
                        value += (
                            connection[p, c, c, d] * connection[p, d, a, b]
                            - connection[p, c, b, d] * connection[p, d, a, c]
                        )
                ricci_tensor[p, a, b] = value


@njit(parallel=True)
def ricci_static_pairs(connection, connection_gradient, ricci_tensor):
    for p in prange(len(connection)):
        static_tensors.compute_ricci_tensor(connection[p], connection_gradient[p], ricci_tensor[p])


def ricci_einsum(connection, connection_gradient):
    ricci_tensor = np.einsum("pccab->pab", connection_gradient) - np.einsum(
        "pbcac->pab", connection_gradient
    )
    ricci_tensor += np.einsum("pccd,pdab->pab", connection, connection)
    ricci_tensor -= np.einsum("pcbd,pdac->pab", connection, connection)
    return ricci_tensor


def measure_contractions(time):
    parameters = hp.Parameters(T=0.5, W=2.5, mu=2.5)
    reference = hp.RNReference.from_parameters(parameters)
    for name, center in (("width", ()), ("affine", (0.03,))):
        channel = hp.Channel(
            2 * np.pi, hp.Wall(-1.25, (-0.05,), center), hp.Wall(1.25, (0.05,), center)
        )
        grid = hp.Mesh().grid(channel)
        count = (len(grid.r) - 1) * len(grid.x) * len(grid.y)
        connection = np.empty((count, 4, 4, 4))
        connection_gradient = np.empty((count, 4, 4, 4, 4))
        time(name + "_setup", lambda: prepare_reference(grid, parameters, reference), 5)
        args = (
            grid.r,
            len(grid.x),
            grid.y,
            prepare_reference(grid, parameters, reference),
            connection,
            connection_gradient,
        )
        time(name + "_pullback", lambda: evaluate_pullback(*args), 10)

    ricci_tensor = np.zeros((len(connection), 4, 4))
    time("ricci_einsum", lambda: ricci_einsum(connection, connection_gradient), 5)
    time(
        "ricci_direct", lambda: ricci_index_loops(connection, connection_gradient, ricci_tensor), 10
    )
    expected = ricci_einsum(connection, connection_gradient)
    np.testing.assert_allclose(ricci_tensor, expected, rtol=1e-11, atol=1e-10)
    if not POLYNOMIAL:
        ricci_tensor.fill(0)
        time(
            "ricci_static",
            lambda: ricci_static_pairs(connection, connection_gradient, ricci_tensor),
            10,
        )
        np.testing.assert_allclose(ricci_tensor, expected, rtol=1e-11, atol=1e-10)
