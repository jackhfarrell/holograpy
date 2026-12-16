"""Static Einstein–Maxwell tensors, in (t,x,r,y) order.

The inverse metric raises the first index of connection[a,b,c]. Derivative
indices come first. Only the metric Hessian omits both time derivative slices.
The Newton kernel contracts the principal part directly. The physical audit
forms dGamma and Ricci without using the harmonic reduction.
"""

import numpy as np
from numba import njit

from .static_metric import HESSIAN

SPATIAL = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
STATIC = ((0, 0),) + SPATIAL


@njit(cache=True)
def invert_static_metric(metric, inverse):
    """Invert the symmetric spatial block by cofactors, without a pointwise LAPACK call.

    :param metric: Covariant static metric in (t, x, r, y) order.
    :param inverse: Destination for the contravariant metric.
    """
    g_xx, g_xr, g_xy = metric[1, 1], metric[1, 2], metric[1, 3]
    g_rr, g_ry, g_yy = metric[2, 2], metric[2, 3], metric[3, 3]
    determinant = (
        g_xx * (g_rr * g_yy - g_ry * g_ry)
        - g_xr * (g_xr * g_yy - g_xy * g_ry)
        + g_xy * (g_xr * g_ry - g_xy * g_rr)
    )
    inverse.fill(0)
    inverse[0, 0] = 1 / metric[0, 0]
    inverse[1, 1], inverse[2, 2], inverse[3, 3] = (
        (g_rr * g_yy - g_ry * g_ry) / determinant,
        (g_xx * g_yy - g_xy * g_xy) / determinant,
        (g_xx * g_rr - g_xr * g_xr) / determinant,
    )
    inverse[1, 2] = inverse[2, 1] = (g_xy * g_ry - g_xr * g_yy) / determinant
    inverse[1, 3] = inverse[3, 1] = (g_xr * g_ry - g_xy * g_rr) / determinant
    inverse[2, 3] = inverse[3, 2] = (g_xr * g_xy - g_xx * g_ry) / determinant


@njit(cache=True)
def compute_christoffel_symbols(metric_gradient, inverse, lowered_connection, connection):
    """Lower the leading index first, then raise it once per symmetric pair.

    :param metric_gradient: Metric gradient with the derivative index first.
    :param inverse: Contravariant metric.
    :param lowered_connection: Destination for the connection of the first kind.
    :param connection: Destination for the connection with its leading index raised.
    """
    lowered_connection.fill(0)
    connection.fill(0)
    for i in range(1, 4):
        lowered_connection[0, 0, i] = lowered_connection[0, i, 0] = metric_gradient[i, 0, 0] / 2
        connection[0, 0, i] = connection[0, i, 0] = inverse[0, 0] * lowered_connection[0, 0, i]
    for b, c in STATIC:
        for d in range(1, 4):
            lowered_connection[d, b, c] = lowered_connection[d, c, b] = (
                metric_gradient[b, d, c] + metric_gradient[c, d, b] - metric_gradient[d, b, c]
            ) / 2
        for a in range(1, 4):
            for d in range(1, 4):
                connection[a, b, c] += inverse[a, d] * lowered_connection[d, b, c]
            connection[a, c, b] = connection[a, b, c]


@njit(cache=True)
def differentiate_inverse_metric(metric_gradient, inverse, inverse_gradient):
    """Differentiate the inverse metric, retaining a raised index for the Ricci terms.

    :param metric_gradient: Metric gradient with the derivative index first.
    :param inverse: Contravariant metric.
    :param inverse_gradient: Destination for derivatives of the contravariant metric.
    :returns: Metric gradient with the first metric index raised on the spatial derivative slices.
    """
    raised_gradient = np.empty_like(metric_gradient)
    inverse_gradient.fill(0)
    for k in range(1, 4):
        raised_gradient[k, 0, 0] = inverse[0, 0] * metric_gradient[k, 0, 0]
        inverse_gradient[k, 0, 0] = -raised_gradient[k, 0, 0] * inverse[0, 0]
        for a in range(1, 4):
            for b in range(1, 4):
                raised_gradient[k, a, b] = 0
                for c in range(1, 4):
                    raised_gradient[k, a, b] += inverse[a, c] * metric_gradient[k, c, b]
        for a, b in SPATIAL:
            for c in range(1, 4):
                inverse_gradient[k, a, b] -= raised_gradient[k, a, c] * inverse[c, b]
            inverse_gradient[k, b, a] = inverse_gradient[k, a, b]
    return raised_gradient


@njit(cache=True)
def compute_deturck_vector(inverse, connection, reference_connection, deturck_vector):
    """Trace the connection difference with the physical inverse metric.

    :param inverse: Contravariant metric.
    :param connection: Christoffel symbols with the first index raised.
    :param reference_connection: Pulled-back planar connection.
    :param deturck_vector: Destination for the contravariant gauge vector.
    """
    deturck_vector.fill(0)
    for a in range(1, 4):
        for b, c in STATIC:
            deturck_vector[a] += (
                (1 if b == c else 2)
                * inverse[b, c]
                * (connection[a, b, c] - reference_connection[a, b, c])
            )


@njit(cache=True)
def differentiate_christoffel_symbols(
    metric_gradient,
    metric_hessian,
    inverse,
    inverse_gradient,
    lowered_connection,
    connection_gradient,
):
    """Differentiate the static connection by the product rule.

    :param metric_gradient: Metric gradient with the derivative index first.
    :param metric_hessian: Metric Hessian with the two spatial derivative indices first.
    :param inverse: Contravariant metric.
    :param inverse_gradient: First derivatives of the inverse metric.
    :param lowered_connection: Christoffel symbols of the first kind.
    :param connection_gradient: Destination for the connection derivatives, with derivative index
        first.
    """
    connection_gradient.fill(0)
    for k in range(1, 4):
        second_derivatives = metric_hessian[k - 1]
        for i in range(1, 4):
            connection_gradient[k, 0, 0, i] = connection_gradient[k, 0, i, 0] = (
                inverse_gradient[k, 0, 0] * metric_gradient[i, 0, 0]
                + inverse[0, 0] * second_derivatives[i - 1, 0, 0]
            ) / 2
        for b, c in STATIC:
            for d in range(1, 4):
                derivative = -second_derivatives[d - 1, b, c]
                if b:
                    derivative += second_derivatives[b - 1, d, c] + second_derivatives[c - 1, d, b]
                for a in range(1, 4):
                    connection_gradient[k, a, b, c] += (
                        inverse_gradient[k, a, d] * lowered_connection[d, b, c]
                        + inverse[a, d] * derivative / 2
                    )
            for a in range(1, 4):
                connection_gradient[k, a, c, b] = connection_gradient[k, a, b, c]


@njit(cache=True)
def compute_ricci_tensor(connection, connection_gradient, ricci_tensor):
    """Contract the connection and its derivatives to obtain the ungauged Ricci tensor.

    :param connection: Christoffel symbols with the first index raised.
    :param connection_gradient: Connection derivatives, with the derivative index first.
    :param ricci_tensor: Destination for the covariant Ricci tensor.
    """
    for a, b in STATIC:
        value = 0.0
        for c in range(4):
            value += connection_gradient[c, c, a, b] - connection_gradient[b, c, a, c]
            for d in range(4):
                value += (
                    connection[c, c, d] * connection[d, a, b]
                    - connection[c, b, d] * connection[d, a, c]
                )
        ricci_tensor[a, b] = ricci_tensor[b, a] = value


@njit(cache=True)
def compute_harmonic_ricci(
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
    harmonic_ricci,
):
    """Form the harmonic Ricci tensor after cancelling mixed principal derivatives.

    With T^i = g^cd barGamma^i_cd, the reference contributes L_T g/2. The remaining
    first derivatives give g^cd Gamma_iad Gamma^i_bc minus (partial_(a g^cd) Gamma_b)cd,
    with the leading index lowered.

    :param metric: Covariant static metric in (t, x, r, y) order.
    :param metric_gradient: Metric gradient with the derivative index first.
    :param metric_hessian: Metric Hessian with the two spatial derivative indices first.
    :param inverse: Contravariant metric.
    :param inverse_gradient: First derivatives of the inverse metric.
    :param raised_gradient: Metric gradient with the first metric index raised.
    :param lowered_connection: Christoffel symbols of the first kind.
    :param connection: Christoffel symbols with the first index raised.
    :param reference_connection: Pulled-back planar connection.
    :param reference_gradient: Derivatives of the planar connection in channel coordinates.
    :param harmonic_ricci: Destination for the harmonic Ricci tensor.
    """
    reference_trace = np.zeros(4, dtype=metric.dtype)
    trace_gradient = np.zeros((4, 4), dtype=metric.dtype)
    for c, d in STATIC:
        multiplicity = 1 if c == d else 2
        for i in range(1, 4):
            reference_trace[i] += multiplicity * inverse[c, d] * reference_connection[i, c, d]
            for a in range(1, 4):
                trace_gradient[a, i] += multiplicity * (
                    inverse_gradient[a, c, d] * reference_connection[i, c, d]
                    + inverse[c, d] * reference_gradient[a, i, c, d]
                )
    for a, b in STATIC:
        value = 0.0
        for i in range(1, 4):
            value += (
                reference_trace[i] * metric_gradient[i, a, b]
                + metric[b, i] * trace_gradient[a, i]
                + metric[a, i] * trace_gradient[b, i]
            ) / 2
        for c, d in SPATIAL:
            value -= (0.5 if c == d else 1.0) * inverse[c, d] * metric_hessian[c - 1, d - 1, a, b]
        if a == 0:
            for i in range(1, 4):
                value -= 2 * connection[0, 0, i] * connection[i, 0, 0]
        else:
            # g^cd Gamma_iad = (g^{-1} partial_a g)^c_i - Gamma^c_ai
            value += connection[0, 0, a] * connection[0, 0, b]
            for i in range(1, 4):
                for c in range(1, 4):
                    value += (raised_gradient[a, c, i] - connection[c, a, i]) * connection[i, b, c]
            for c, d in STATIC:
                value -= (0.5 if c == d else 1.0) * (
                    inverse_gradient[a, c, d] * lowered_connection[b, c, d]
                    + inverse_gradient[b, c, d] * lowered_connection[a, c, d]
                )
        harmonic_ricci[a, b] = harmonic_ricci[b, a] = value


@njit(cache=True)
def add_einstein_maxwell_terms(
    metric, inverse, inverse_gradient, connection, potential, volume, L, coupling, einstein_tensor
):
    """Add the cosmological and electric terms to the curvature in place.

    :param metric: Covariant static metric in (t, x, r, y) order.
    :param inverse: Contravariant metric.
    :param inverse_gradient: First derivatives of the inverse metric.
    :param connection: Christoffel symbols with the first index raised.
    :param potential: Spatial jet of the electrostatic potential.
    :param volume: Square root of minus the metric determinant.
    :param L: AdS radius.
    :param coupling: Ratio of gravitational to Maxwell coupling squared.
    :param einstein_tensor: Curvature tensor updated in place with the cosmological and electric
        terms.
    :returns: Densitized time component of the Maxwell divergence.
    """
    electric_norm_squared, divergence = 0.0, 0.0
    for i in range(1, 4):
        # d_i log(sqrt(-g) |g^tt|) flips the sign of the time connection
        log_weight_gradient = -connection[0, 0, i]
        for c in range(1, 4):
            log_weight_gradient += connection[c, c, i]
        for j in range(1, 4):
            electric_norm_squared += inverse[i, j] * potential[i] * potential[j]
            divergence += (
                inverse[i, j] * potential[HESSIAN[i][j]]
                + (inverse_gradient[i, i, j] + log_weight_gradient * inverse[i, j]) * potential[j]
            )
    einstein_tensor[0, 0] += 3 * metric[0, 0] / L**2 - coupling * electric_norm_squared / 2
    for a, b in SPATIAL:
        stress = inverse[0, 0] * (
            potential[a] * potential[b] - metric[a, b] * electric_norm_squared / 2
        )
        einstein_tensor[a, b] += 3 * metric[a, b] / L**2 - coupling * stress
        einstein_tensor[b, a] = einstein_tensor[a, b]
    return volume * inverse[0, 0] * divergence
