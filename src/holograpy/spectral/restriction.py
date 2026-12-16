"""Restrict in coefficient space to preserve small differences between fields."""

import numpy as np
from numpy.polynomial.chebyshev import chebmul


def affine_matrix(source_count, target_count, scale, shift):
    """Expand each source T_n(scale*x+shift) in the target Chebyshev basis."""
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


def restrict(source, target, values):
    """Restrict modal coefficients to nested target patches, returning None if the patches cross."""
    sr, tr = source.radial_breaks, target.radial_breaks
    sy, ty = source.transverse_breaks, target.transverse_breaks
    radial = np.searchsorted(sr, (np.array(tr[:-1]) + tr[1:]) / 2) - 1
    transverse = np.searchsorted(sy, (np.array(ty[:-1]) + ty[1:]) / 2) - 1
    for indices, new, old in ((radial, tr, sr), (transverse, ty, sy)):
        if any(
            new[i] < old[j] - 1e-15 or new[i + 1] > old[j + 1] + 1e-15
            for i, j in enumerate(indices)
        ):
            return None
    out = np.zeros(
        (len(values), len(target.r) - 1, values.shape[2], len(target.y)), dtype=values.dtype
    )
    for i, j in enumerate(radial):
        a, b = target.radial_patches[i], source.radial_patches[j]
        scale = (tr[i + 1] - tr[i]) / (sr[j + 1] - sr[j])
        shift = ((tr[i] - sr[j]) + (tr[i + 1] - sr[j + 1])) / (sr[j + 1] - sr[j])
        R = affine_matrix(b.stop - b.start, a.stop - a.start, scale, shift)
        for k, source_y in enumerate(transverse):
            c, d = target.transverse_patches[k], source.transverse_patches[source_y]
            scale = (ty[k + 1] - ty[k]) / (sy[source_y + 1] - sy[source_y])
            shift = ((ty[k] - sy[source_y]) + (ty[k + 1] - sy[source_y + 1])) / (
                sy[source_y + 1] - sy[source_y]
            )
            Y = affine_matrix(d.stop - d.start, c.stop - c.start, scale, shift)
            local = values[:, b.start - 1 : b.stop - 1, :, d]
            radial_values = (R @ local.reshape(len(values), R.shape[1], -1)).reshape(
                len(values), R.shape[0], *local.shape[2:]
            )
            out[:, a.start - 1 : a.stop - 1, :, c] = radial_values @ Y.T
    return out
