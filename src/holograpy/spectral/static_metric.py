"""The regular static ansatz, in coordinates (t,x,r,y), with rho=r².

A SpatialJet holds the ten independent entries of a static scalar through second
order. Only the point kernel uses this algebra. Its coefficients can be real
or complex, including the imaginary variation of the complete metric.
"""

import operator
from typing import NamedTuple

import numpy as np
from numba import njit, types
from numba.extending import overload


class SpatialJet(NamedTuple):
    value: float
    dx: float
    dr: float
    dy: float
    dxx: float
    dxr: float
    dxy: float
    drr: float
    dry: float
    dyy: float


def _is_jet(t):
    """Recognize the Numba tuple type for a spatial jet."""
    return isinstance(t, types.BaseNamedTuple) and t.instance_class is SpatialJet


@overload(operator.add)
def _overload_jet_addition(a, b):
    """Specialize addition only when both operands are spatial jets."""
    if _is_jet(a) and _is_jet(b):

        def add(a, b):
            """Add the two values, gradients and Hessians componentwise."""
            return SpatialJet(
                a.value + b.value,
                a.dx + b.dx,
                a.dr + b.dr,
                a.dy + b.dy,
                a.dxx + b.dxx,
                a.dxr + b.dxr,
                a.dxy + b.dxy,
                a.drr + b.drr,
                a.dry + b.dry,
                a.dyy + b.dyy,
            )

        return add


@overload(operator.mul)
def _overload_jet_product(a, b):
    """Specialize multiplication only when both operands are spatial jets."""
    if _is_jet(a) and _is_jet(b):

        def multiply(a, b):
            """Apply the product rule to the value and all nine derivatives."""
            return SpatialJet(
                a.value * b.value,
                a.dx * b.value + a.value * b.dx,
                a.dr * b.value + a.value * b.dr,
                a.dy * b.value + a.value * b.dy,
                a.dxx * b.value + 2 * a.dx * b.dx + a.value * b.dxx,
                a.dxr * b.value + a.dx * b.dr + a.dr * b.dx + a.value * b.dxr,
                a.dxy * b.value + a.dx * b.dy + a.dy * b.dx + a.value * b.dxy,
                a.drr * b.value + 2 * a.dr * b.dr + a.value * b.drr,
                a.dry * b.value + a.dr * b.dy + a.dy * b.dr + a.value * b.dry,
                a.dyy * b.value + 2 * a.dy * b.dy + a.value * b.dyy,
            )

        return multiply


@njit(cache=True)
def jet_exp(field):
    """Apply the exponential chain rule to the spatial gradient and Hessian."""
    exponential = np.exp(field.value)
    return SpatialJet(
        exponential,
        exponential * field.dx,
        exponential * field.dr,
        exponential * field.dy,
        exponential * (field.dxx + field.dx * field.dx),
        exponential * (field.dxr + field.dx * field.dr),
        exponential * (field.dxy + field.dx * field.dy),
        exponential * (field.drr + field.dr * field.dr),
        exponential * (field.dry + field.dr * field.dy),
        exponential * (field.dyy + field.dy * field.dy),
    )


@njit(cache=True)
def radial_jet(value, dr, drr):
    """Embed a purely radial function in the spatial jet basis."""
    return SpatialJet(value, 0.0, dr, 0.0, 0.0, 0.0, 0.0, drr, 0.0, 0.0)


# The first row and column are unused since all time derivatives vanish
HESSIAN = ((0, 0, 0, 0), (0, 4, 5, 6), (0, 5, 7, 8), (0, 6, 8, 9))


@njit(cache=True)
def evaluate_static_metric(
    fields, map_gradient, planar_factors, r, mu, metric, metric_gradient, metric_hessian
):
    """Expand X(dx+rU dr)² + Y(dY+B dx+rF dr)² and the diagonal RN terms.

    :param fields: Scalar jets in checkpoint order.
    :param map_gradient: Components of dY in (t, x, r, y) order.
    :param planar_factors: RN metric factors and their first two radial derivatives.
    :param r: Physical radial coordinate.
    :param mu: Chemical potential.
    :param metric: Output for the covariant metric.
    :param metric_gradient: Output with the spacetime derivative index first.
    :param metric_hessian: Output with two leading spatial derivative indices.
    :returns: The electric potential jet and the invariant volume density.
    """
    theta, log_Z, log_X, log_Y, U, F, B, log_V = fields
    Z, X, Y = jet_exp(log_Z), jet_exp(log_X), jet_exp(log_Y)
    rho = radial_jet(r * r, 2 * r, 2.0)
    radius = radial_jet(r, 1.0, 0.0)
    planar_tt, conformal, planar_rr = (
        radial_jet(planar_factors[0, 0], planar_factors[0, 1], planar_factors[0, 2]),
        radial_jet(planar_factors[1, 0], planar_factors[1, 1], planar_factors[1, 2]),
        radial_jet(planar_factors[2, 0], planar_factors[2, 1], planar_factors[2, 2]),
    )
    time_factor = jet_exp(rho * theta)
    x_shift_r, y_shift_x, y_shift_r, width_scale = (
        radius * U,
        map_gradient[1] + B,
        map_gradient[2] + radius * F,
        map_gradient[3],
    )

    metric_tt = planar_tt * Z * time_factor
    metric_xx = conformal * (X + Y * y_shift_x * y_shift_x)
    metric_rr = planar_rr * Z + conformal * (X * x_shift_r * x_shift_r + Y * y_shift_r * y_shift_r)
    metric_yy = conformal * Y * width_scale * width_scale
    metric_xr = conformal * (X * x_shift_r + Y * y_shift_x * y_shift_r)
    metric_xy = conformal * Y * width_scale * y_shift_x
    metric_ry = conformal * Y * width_scale * y_shift_r

    metric.fill(0)
    metric_gradient.fill(0)
    metric_hessian.fill(0)
    for a, b, component in (
        (0, 0, metric_tt),
        (1, 1, metric_xx),
        (2, 2, metric_rr),
        (3, 3, metric_yy),
        (1, 2, metric_xr),
        (1, 3, metric_xy),
        (2, 3, metric_ry),
    ):
        metric[a, b] = metric[b, a] = component.value
        for i in range(1, 4):
            metric_gradient[i, a, b] = metric_gradient[i, b, a] = component[i]
            for j in range(i, 4):
                entry = component[HESSIAN[i][j]]
                metric_hessian[i - 1, j - 1, a, b] = metric_hessian[j - 1, i - 1, a, b] = entry
                metric_hessian[i - 1, j - 1, b, a] = metric_hessian[j - 1, i - 1, b, a] = entry

    # Both shears drop out of the triangular frame determinant
    volume = (
        np.sqrt(-planar_tt.value * planar_rr.value * X.value * Y.value * time_factor.value)
        * conformal.value
        * Z.value
        * width_scale.value
    )
    return radial_jet(mu * r * r, 2 * mu * r, 2 * mu) * jet_exp(log_V), volume
