"""Independent NumPy geometry for the regular horizon and tensor checks.

Coordinate axes follow the sample axes, with derivative indices first.
The Euclidean horizon uses all four coordinates, including the polar plane.
"""

from typing import NamedTuple

import numpy as np


# Differentiate the fundamental fields so nonlinear factors keep their exact chain rules
class _SpacetimeJet(NamedTuple):
    """Carry a scalar and its first two coordinate derivatives through the metric."""

    value: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def __add__(self, other):
        """Add a field or a constant to the jet."""
        if isinstance(other, _SpacetimeJet):
            return _SpacetimeJet(
                self.value + other.value,
                self.first + other.first,
                self.second + other.second,
            )
        return _SpacetimeJet(self.value + other, self.first, self.second)

    __radd__ = __add__

    def __neg__(self):
        """Reverse the sign of the field."""
        return _SpacetimeJet(-self.value, -self.first, -self.second)

    def __sub__(self, other):
        """Subtract a field or constant from the jet."""
        return self + -other

    def __rsub__(self, other):
        """Subtract this jet from the left operand."""
        return other + -self

    def __mul__(self, other):
        """Apply the product rule through second order."""
        if not isinstance(other, _SpacetimeJet):
            return _SpacetimeJet(self.value * other, self.first * other, self.second * other)
        value = self.value * other.value
        first = self.first * other.value[..., None] + self.value[..., None] * other.first
        second = self.second * other.value[..., None, None]
        second += self.first[..., :, None] * other.first[..., None, :]
        second += other.first[..., :, None] * self.first[..., None, :]
        second += self.value[..., None, None] * other.second
        return _SpacetimeJet(value, first, second)

    __rmul__ = __mul__

    def __truediv__(self, other):
        """Divide the jet by a scalar or a second jet."""
        if isinstance(other, _SpacetimeJet):
            return self * _jet_reciprocal(other)
        return self * (1 / other)


def _jet_reciprocal(value):
    """Differentiate the reciprocal twice."""
    inverse = 1 / value.value
    first = -(inverse[..., None] ** 2) * value.first
    second = (
        2 * inverse[..., None, None] ** 3 * (value.first[..., :, None] * value.first[..., None, :])
        - inverse[..., None, None] ** 2 * value.second
    )
    return _SpacetimeJet(inverse, first, second)


def _jet_exponential(value):
    """Apply the exponential chain rule."""
    exponential = np.exp(value.value)
    return _SpacetimeJet(
        exponential,
        exponential[..., None] * value.first,
        exponential[..., None, None]
        * (value.second + value.first[..., :, None] * value.first[..., None, :]),
    )


def lower_connection(dg):
    """Compute the Christoffel symbols of the first kind.

    :param dg: Metric gradient, with the derivative index first.
    :returns: Connection with all three indices lowered.
    """
    return (dg.swapaxes(-3, -2) + np.moveaxis(dg, -3, -1) - dg) / 2


def levi_civita(metric, first):
    """Raise the first Christoffel index, with the symmetric pair as matrix columns.

    :param metric: Covariant metric at each sample.
    :param first: Metric gradient, with the derivative index first.
    :returns: Inverse metric, connection and flattened lower connection.
    """
    n = metric.shape[-1]
    inverse = np.linalg.inv(metric)
    lower = lower_connection(first).reshape(*metric.shape[:-2], n, n * n)
    connection = (inverse @ lower).reshape(first.shape)
    return inverse, connection, lower


def spacetime_curvature(metric, first, second):
    """Full spacetime curvature, without the static or harmonic simplifications.

    :param metric: Covariant spacetime metric.
    :param first: Metric gradient, with the derivative index first.
    :param second: Metric Hessian, with both derivative indices first.
    :returns: Inverse metric, Ricci tensor, inverse gradient, connection and connection gradient.
    """
    inverse, connection, lower_flat = levi_civita(metric, first)
    inverse_first = -(inverse[..., None, :, :] @ first @ inverse[..., None, :, :])
    lower_first = lower_connection(second)
    connection_first = (inverse_first @ lower_flat[..., None, :, :]).reshape(lower_first.shape)
    connection_first += (
        inverse[..., None, :, :] @ lower_first.reshape(*lower_first.shape[:-4], 4, 4, 16)
    ).reshape(lower_first.shape)
    ricci = np.einsum("...ccab->...ab", connection_first)
    ricci -= np.einsum("...bcac->...ab", connection_first)
    ricci += np.einsum("...ccd,...dab->...ab", connection, connection)
    ricci -= np.einsum("...cbd,...dac->...ab", connection, connection)
    return inverse, ricci, inverse_first, connection, connection_first
