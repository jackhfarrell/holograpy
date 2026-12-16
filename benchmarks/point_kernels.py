"""Time the compiled local contractions independently of modal differentiation."""

import numpy as np
from numba import njit, prange

from holograpy.spectral import static_tensors as t
from holograpy.spectral.pointwise import field_jets_at
from holograpy.spectral.static_metric import evaluate_static_metric, radial_jet
from holograpy.spectral.warped import (
    planar_rn_geometry,
    pull_back_rn_connection,
    transverse_map_gradient,
)


@njit(parallel=True)
def evaluate_metrics(
    r, mu, factors, profiles, fields, metric, metric_gradient, metric_hessian, volume
):
    for i in prange(len(r)):
        map_gradient = transverse_map_gradient(profiles, r[i], 0.0)
        jets = field_jets_at(fields, None, i, 0, 0)
        _, volume[i] = evaluate_static_metric(
            jets,
            map_gradient,
            factors[i],
            r[i],
            mu,
            metric[i],
            metric_gradient[i],
            metric_hessian[i],
        )


@njit(parallel=True)
def evaluate_reference_connections(
    r, profiles, planar_connection, reference_connection, reference_gradient
):
    for i in prange(len(r)):
        map_gradient = transverse_map_gradient(profiles, r[i], 0.0)
        pull_back_rn_connection(
            planar_connection[i], map_gradient, reference_connection[i], reference_gradient[i]
        )


@njit(parallel=True)
def evaluate_tensors(
    stage,
    r,
    mu,
    L,
    coupling,
    metric,
    metric_gradient,
    metric_hessian,
    volume,
    reference_connection,
    reference_gradient,
    inverse,
    connection,
    deturck_vector,
    einstein_tensor,
    maxwell,
):
    for i in prange(len(r)):
        lowered_connection = np.empty((4, 4, 4))
        inverse_gradient = np.empty((4, 4, 4))
        connection_gradient = np.empty((4, 4, 4, 4))
        t.invert_static_metric(metric[i], inverse[i])
        t.compute_christoffel_symbols(
            metric_gradient[i], inverse[i], lowered_connection, connection[i]
        )
        if stage == 1:
            continue
        raised_gradient = t.differentiate_inverse_metric(
            metric_gradient[i], inverse[i], inverse_gradient
        )
        t.compute_deturck_vector(
            inverse[i], connection[i], reference_connection[i], deturck_vector[i]
        )
        if stage == 4:
            t.compute_harmonic_ricci(
                metric[i],
                metric_gradient[i],
                metric_hessian[i],
                inverse[i],
                inverse_gradient,
                raised_gradient,
                lowered_connection,
                connection[i],
                reference_connection[i],
                reference_gradient[i],
                einstein_tensor[i],
            )
        else:
            t.differentiate_christoffel_symbols(
                metric_gradient[i],
                metric_hessian[i],
                inverse[i],
                inverse_gradient,
                lowered_connection,
                connection_gradient,
            )
            if stage == 2:
                einstein_tensor[i, 0, 0] = connection_gradient[2, 2, 0, 0]
                continue
            t.compute_ricci_tensor(connection[i], connection_gradient, einstein_tensor[i])
        potential = radial_jet(mu * r[i] ** 2, 2 * mu * r[i], 2 * mu)
        maxwell[i] = t.add_einstein_maxwell_terms(
            metric[i],
            inverse[i],
            inverse_gradient,
            connection[i],
            potential,
            volume[i],
            L,
            coupling,
            einstein_tensor[i],
        )


def measure_points(time, r, reference, parameters):
    n = len(r)
    factors, planar_connection = planar_rn_geometry(r, reference, parameters.L)
    profiles = np.zeros((6, 6))
    profiles[0, 0] = 1
    derivatives = np.zeros((8, 10, n, 1, 1))
    metric, metric_gradient, metric_hessian = (
        np.empty((n, 4, 4)),
        np.empty((n, 4, 4, 4)),
        np.empty((n, 3, 3, 4, 4)),
    )
    volume = np.empty(n)
    reference_connection, reference_gradient = (
        np.zeros_like(metric_gradient),
        np.zeros((n, 4, 4, 4, 4)),
    )
    time(
        "metric",
        lambda: evaluate_metrics(
            r,
            parameters.mu,
            factors,
            profiles,
            derivatives,
            metric,
            metric_gradient,
            metric_hessian,
            volume,
        ),
        5,
    )
    time(
        "mapped_connection",
        lambda: evaluate_reference_connections(
            r, profiles, planar_connection, reference_connection, reference_gradient
        ),
        5,
    )
    args = (
        r,
        parameters.mu,
        parameters.L,
        parameters.kappa2 / parameters.gF2,
        metric,
        metric_gradient,
        metric_hessian,
        volume,
        reference_connection,
        reference_gradient,
        np.empty_like(metric),
        np.empty_like(metric_gradient),
        np.empty((n, 4)),
        np.zeros_like(metric),
        np.empty(n),
    )
    for i, name in enumerate(("connection", "connection_gradient", "tensors", "harmonic"), 1):
        time(name, lambda: evaluate_tensors(i, *args), 5)
    return metric, metric_gradient, metric_hessian
