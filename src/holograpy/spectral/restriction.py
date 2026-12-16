"""Restrict in coefficient space to preserve small differences between fields."""

import numpy as np
from numpy.polynomial.chebyshev import chebmul


def affine_matrix(source_count, target_count, scale, shift):
    """Expand the source Chebyshev polynomials after an affine coordinate change.

    :param source_count: Number of source modes.
    :param target_count: Number of retained target modes.
    :param scale: Slope of the affine coordinate change.
    :param shift: Offset in the source coordinate.
    :returns: Matrix mapping source coefficients to the target interval.
    """
    result = np.zeros((target_count, source_count))
    older = np.array([1.0])
    result[0, 0] = 1
    if source_count == 1:
        return result
    previous = np.array([shift, scale])
    result[: min(2, target_count), 1] = previous[:target_count]
    for degree in range(2, source_count):
        current = 2 * chebmul(np.array([shift, scale]), previous)
        current[: len(older)] -= older
        result[: min(len(current), target_count), degree] = current[:target_count]
        older, previous = previous, current
    return result


def _patch_restriction_matrix(source, target):
    """One block per target patch, which must lie entirely in one source patch.

    :param source: Original piecewise Chebyshev axis.
    :param target: Axis obtained by subdivision or a change of order.
    :returns: Block matrix mapping source modes to target modes.
    :raises ValueError: If a target patch crosses a source interface or leaves the domain.
    """
    matrix = np.zeros((len(target.nodes), len(source.nodes)))
    for i, target_patch in enumerate(target.patches):
        lo, hi = target.breaks[i : i + 2]
        j = np.searchsorted(source.breaks, (lo + hi) / 2) - 1
        if j < 0 or j >= len(source.patches):
            raise ValueError("Refinement must keep each new patch inside one old patch")
        left, right = source.breaks[j : j + 2]
        if lo < left - 1e-15 or hi > right + 1e-15:
            raise ValueError("Refinement must keep each new patch inside one old patch")
        source_patch = source.patches[j]
        target_count, source_count = matrix[target_patch, source_patch].shape
        if (lo, hi) == (left, right):
            matrix[target_patch, source_patch] = np.eye(target_count, source_count)
        else:
            scale = (hi - lo) / (right - left)
            shift = ((lo - left) + (hi - right)) / (right - left)
            matrix[target_patch, source_patch] = affine_matrix(
                source_count, target_count, scale, shift
            )
    return matrix


def restrict(source, target, values):
    """Restrict the radial and transverse expansions, without sampling the field.

    :param source: Original equilibrium grid.
    :param target: Grid with compatible radial and transverse subdivisions.
    :param values: Modal fields in checkpoint order.
    :returns: Coefficients on the new patches at the original longitudinal points.
    """
    radial_restriction = _patch_restriction_matrix(source.radial, target.radial)
    transverse_restriction = _patch_restriction_matrix(source.transverse, target.transverse)
    radial = radial_restriction @ values.reshape(len(values), len(source.r), -1)
    return radial.reshape(len(values), len(target.r), *values.shape[2:]) @ transverse_restriction.T
