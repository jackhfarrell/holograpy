"""Physical Einstein–Maxwell–DeTurck tensors for a channel with curved walls.

Indices are (t,x,r,y), and the input has shape (8,nr,nx,ny) with fields
(theta,lZ,lX,lY,U,F,B,lV). We skip the radial endpoints.
"""

from typing import NamedTuple

import numpy as np


class BulkState(NamedTuple):
    """Physical tensors on the active radial nodes.

    In first and potential_first, the derivative index comes first, and Maxwell is
    partial_a(sqrt(-g) F^{at}) before multiplying by 1/gF2.
    """

    metric: np.ndarray
    inverse: np.ndarray
    first: np.ndarray
    connection: np.ndarray
    deturck: np.ndarray
    einstein: np.ndarray
    deturck_term: np.ndarray
    maxwell: np.ndarray
    potential_first: np.ndarray


# Differentiate the fundamental fields so nonlinear factors keep their exact chain rules
class _Jet(NamedTuple):
    """Carry a scalar and its first two coordinate derivatives through the metric."""

    value: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def __add__(self, other):
        if isinstance(other, _Jet):
            return _Jet(
                self.value + other.value,
                self.first + other.first,
                self.second + other.second,
            )
        return _Jet(self.value + other, self.first, self.second)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.value, -self.first, -self.second)

    def __sub__(self, other):
        return self + (-other if isinstance(other, _Jet) else -other)

    def __rsub__(self, other):
        return other + -self

    def __mul__(self, other):
        if not isinstance(other, _Jet):
            return _Jet(self.value * other, self.first * other, self.second * other)
        value = self.value * other.value
        first = self.first * other.value[..., None] + self.value[..., None] * other.first
        second = self.second * other.value[..., None, None]
        second += self.first[..., :, None] * other.first[..., None, :]
        second += other.first[..., :, None] * self.first[..., None, :]
        second += self.value[..., None, None] * other.second
        return _Jet(value, first, second)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, _Jet):
            return self * _reciprocal(other)
        return self * (1 / other)


def _reciprocal(value):
    inverse = 1 / value.value
    first = -(inverse[..., None] ** 2) * value.first
    second = (
        2 * inverse[..., None, None] ** 3 * (value.first[..., :, None] * value.first[..., None, :])
        - inverse[..., None, None] ** 2 * value.second
    )
    return _Jet(inverse, first, second)


def _exp(value):
    exponential = np.exp(value.value)
    return _Jet(
        exponential,
        exponential[..., None] * value.first,
        exponential[..., None, None]
        * (value.second + value.first[..., :, None] * value.first[..., None, :]),
    )


def _geometry(metric, first, second):
    inverse = np.linalg.inv(metric)
    lower = first.swapaxes(-3, -2) + np.moveaxis(first, -3, -1) - first
    # Flatten the lower index pair so BLAS can do the contractions in batches
    connection = (inverse @ lower.reshape(*lower.shape[:-3], 4, 16)).reshape(lower.shape) / 2
    inverse_first = -(inverse[..., None, :, :] @ first @ inverse[..., None, :, :])
    lower_first = np.empty_like(second)
    for k in range(4):
        part = second[..., k, :, :, :]
        lower_first[..., k, :, :, :] = part.swapaxes(-3, -2) + np.moveaxis(part, -3, -1) - part
    lower_flat = lower.reshape(*lower.shape[:-3], 4, 16)
    connection_first = (inverse_first @ lower_flat[..., None, :, :]).reshape(lower_first.shape) / 2
    connection_first += (
        inverse[..., None, :, :] @ lower_first.reshape(*lower_first.shape[:-4], 4, 4, 16)
    ).reshape(lower_first.shape) / 2
    ricci = np.einsum("...ccab->...ab", connection_first)
    ricci -= np.einsum("...bcac->...ab", connection_first)
    ricci += np.einsum("...ccd,...dab->...ab", connection, connection)
    ricci -= np.einsum("...cbd,...dac->...ab", connection, connection)
    return inverse, ricci, inverse_first, connection, connection_first
