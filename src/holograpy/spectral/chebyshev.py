"""Piecewise Chebyshev expansions in rho=r² and eta=2y/W, and nodal transport grids."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval, chebvander


def lobatto(order, lo, hi):
    """Return physical nodes and the barycentric derivative for nodal transport fields.

    :param order: Number of subintervals.
    :param lo: Lower coordinate.
    :param hi: Upper coordinate.
    :returns: Increasing endpoint-inclusive nodes and their differentiation matrix.
    """
    j = np.arange(order + 1)
    nodes = lo + (hi - lo) * (1 - np.cos(np.pi * j / order)) / 2
    nodes[0], nodes[-1] = lo, hi
    weights = np.where(j % 2 == 0, 1.0, -1.0)
    weights[[0, -1]] *= 0.5
    delta = nodes[:, None] - nodes
    np.fill_diagonal(delta, 1.0)
    derivative = weights[None, :] / weights[:, None] / delta
    np.fill_diagonal(derivative, 0.0)
    np.fill_diagonal(derivative, -derivative.sum(axis=1))
    return nodes, derivative


@dataclass
class ChebyshevAxis:
    """Each patch owns both endpoints, except for the omitted horizon.

    V, D and DD act on coefficients, with physical derivatives in r or y.
    The patch breaks and interpolation arguments use rho or eta.
    """

    nodes: np.ndarray
    breaks: tuple
    orders: tuple
    patches: tuple
    V: np.ndarray
    D: np.ndarray
    DD: np.ndarray

    @cached_property
    def interfaces(self):
        """Pair the left and right traces at each patch interface."""
        return np.array(
            [(patch.stop - 1, patch.stop) for patch in self.patches[:-1]], dtype=int
        ).reshape(-1, 2)

    @cached_property
    def projection(self):
        """Map nodal samples to modal coefficients on each patch."""
        return np.linalg.inv(self.V)

    @cached_property
    def nodal_derivative(self):
        """Differentiate a product given by its values at the collocation nodes."""
        return self.D @ self.projection

    def interpolate(self, points):
        """Assign each point to a single patch, taking the right trace at a join.

        :param points: Coordinates in rho for radial patches or eta for transverse patches.
        :returns: Matrix evaluating the patch coefficients at the requested points.
        """
        indices = np.searchsorted(self.breaks[1:-1], points, side="right")
        matrix = np.zeros((len(points), len(self.nodes)))
        for i, patch in enumerate(self.patches):
            lo, hi = self.breaks[i : i + 2]
            selected = indices == i
            x = 2 * (points[selected] - lo) / (hi - lo) - 1
            matrix[selected, patch] = chebvander(x, patch.stop - patch.start - 1)
        return matrix


def modal_axis(orders, breaks, *, width=None):
    """Use Radau points on the first radial patch and Lobatto points elsewhere.

    :param orders: Polynomial orders by patch.
    :param breaks: Patch boundaries in rho or eta.
    :param width: Full strip width for a transverse axis, or ``None`` for the radial axis.
    :returns: Piecewise modal axis with physical nodes and two derivative matrices.
    """
    radial = width is None
    size = sum(orders) + len(orders) - int(radial)
    nodes = np.empty(size)
    values, first_derivative, second_derivative = (np.zeros((size, size)) for _ in range(3))
    patches = []
    start = 0
    for order, lo, hi in zip(orders, breaks[:-1], breaks[1:], strict=True):
        if radial and start == 0:
            local_nodes = np.cos(2 * np.pi * np.arange(order - 1, -1, -1) / (2 * order - 1))
        else:
            local_nodes = -np.cos(np.pi * np.arange(order + 1) / order)
        patch = slice(start, start + len(local_nodes))
        patches.append(patch)
        start = patch.stop
        # Differentiate in the local coordinate before rescaling, so tiny patches
        # do not lose high modes in a subtraction of nearly equal physical nodes
        basis = np.eye(len(local_nodes))
        values[patch, patch] = chebvander(local_nodes, len(local_nodes) - 1)
        local_first = chebval(local_nodes, chebder(basis)).T
        local_second = chebval(local_nodes, chebder(basis, m=2)).T
        if radial:
            rho = lo + (hi - lo) * (1 + local_nodes) / 2
            r = np.sqrt(rho)
            nodes[patch] = r
            first_derivative[patch, patch] = 4 * r[:, None] / (hi - lo) * local_first
            second_derivative[patch, patch] = (
                4 / (hi - lo) * local_first + 16 * rho[:, None] / (hi - lo) ** 2 * local_second
            )
        else:
            half_width = (hi - lo) * width / 4
            nodes[patch] = (lo + hi) * width / 4 + half_width * local_nodes
            # Scale by the actual endpoint separation, including rounding on thin patches
            half_width = np.ptp(nodes[patch]) / 2
            first_derivative[patch, patch], second_derivative[patch, patch] = (
                local_first / half_width,
                local_second / half_width**2,
            )
    return ChebyshevAxis(
        nodes,
        tuple(breaks),
        tuple(orders),
        tuple(patches),
        values,
        first_derivative,
        second_derivative,
    )
