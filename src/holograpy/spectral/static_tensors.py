"""Static Einstein–Maxwell tensors from metric derivatives.

We use (t,x,r,y) with derivative indices first, g_ti=0 and A=V dt. Complex inputs support
complex-step products, but the caller handles the endpoints.
"""

from typing import NamedTuple

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange


class StaticTensors(NamedTuple):
    """Tensor outputs at a flattened set of points."""

    inverse: np.ndarray
    connection: np.ndarray
    deturck: np.ndarray
    einstein: np.ndarray
    deturck_term: np.ndarray
    maxwell: np.ndarray

    @classmethod
    def workspace(cls, count, dtype=float):
        """Allocate the metric contractions and residuals at each point."""
        return cls(
            np.empty((count, 4, 4), dtype),
            np.empty((count, 4, 4, 4), dtype),
            np.empty((count, 4), dtype),
            np.empty((count, 4, 4), dtype),
            np.empty((count, 4, 4), dtype),
            np.empty(count, dtype),
        )


class StaticScratch(NamedTuple):
    """One set of tensor buffers per Numba thread."""

    inverse_first: np.ndarray
    connection_first: np.ndarray
    vector_first: np.ndarray
    lowered: np.ndarray
    lowered_first: np.ndarray

    @classmethod
    def workspace(cls, dtype=float):
        """Allocate temporary tensors for each Numba thread."""
        workers = get_num_threads()
        return cls(
            np.empty((workers, 4, 4, 4), dtype),
            np.empty((workers, 4, 4, 4, 4), dtype),
            np.empty((workers, 4, 4), dtype),
            np.empty((workers, 4), dtype),
            np.empty((workers, 4, 4), dtype),
        )


@njit(cache=True, parallel=True)
def static_tensors(
    metric,
    first,
    second,
    potential_first,
    potential_second,
    volume,
    reference_connection,
    reference_first,
    L,
    coupling,
    out,
    scratch,
    connection_first_out=None,
):
    """Evaluate the Einstein, DeTurck and Maxwell terms at the supplied reference
    connection.

    The Einstein equations use coupling=kappa2/gF2, and the Maxwell term is
    partial_i(sqrt(-g) F^{it}) before division by gF2.

    Each call overwrites out and scratch, so concurrent calls need separate arrays, and
    connection_first_out, if supplied, retains the derivatives of the physical connection.
    """
    for p in prange(len(metric)):
        _static_point_reduced(
            p,
            metric,
            first,
            second,
            potential_first,
            potential_second,
            volume,
            reference_connection,
            reference_first,
            L,
            coupling,
            out,
            scratch,
        )
        if connection_first_out is not None:
            worker = get_thread_id()
            for k in range(4):
                for a in range(4):
                    for b in range(4):
                        for c in range(4):
                            connection_first_out[p, k, a, b, c] = scratch.connection_first[
                                worker, k, a, b, c
                            ]


@njit(cache=True)
def _static_point_reduced(
    p,
    metric,
    first,
    second,
    potential_first,
    potential_second,
    volume,
    reference_connection,
    reference_first,
    L,
    coupling,
    out,
    scratch,
    metric_index=-1,
    reference_index=-1,
):
    """Split the lapse and spatial metric before contracting the tensors."""
    worker = get_thread_id()
    m = np.int64(p) if metric_index < 0 else np.int64(metric_index)
    ref = np.int64(p) if reference_index < 0 else np.int64(reference_index)
    g, dg, ddg = metric[m], first[m], second[m]
    offset = 4 - ddg.shape[0]
    H, gamma = out.inverse[p], out.connection[p]
    dH, dgamma = scratch.inverse_first[worker], scratch.connection_first[worker]
    dxi = scratch.vector_first[worker]
    lowered, dlowered = scratch.lowered[worker], scratch.lowered_first[worker]
    H.fill(0)
    H[0, 0] = 1 / g[0, 0]
    a, b, c = g[1, 1], g[1, 2], g[1, 3]
    d, e, f = g[2, 2], g[2, 3], g[3, 3]
    determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
    H[1, 1], H[2, 2], H[3, 3] = (
        (d * f - e * e) / determinant,
        (a * f - c * c) / determinant,
        (a * d - b * b) / determinant,
    )
    H[1, 2] = H[2, 1] = (c * e - b * f) / determinant
    H[1, 3] = H[3, 1] = (b * e - c * d) / determinant
    H[2, 3] = H[3, 2] = (b * c - a * e) / determinant
    dH.fill(0)
    for k in range(1, 4):
        dH[k, 0, 0] = -(H[0, 0] ** 2) * dg[k, 0, 0]
        for a in range(1, 4):
            for b in range(1, 4):
                for c in range(1, 4):
                    for d in range(1, 4):
                        dH[k, a, b] -= H[a, c] * dg[k, c, d] * H[d, b]
    gamma.fill(0)
    dgamma.fill(0)
    for i in range(1, 4):
        gamma[0, 0, i] = gamma[0, i, 0] = dg[i, 0, 0] * H[0, 0] / 2
        for k in range(1, 4):
            dgamma[k, 0, 0, i] = dgamma[k, 0, i, 0] = (
                ddg[k - offset, i - offset, 0, 0] * H[0, 0] + dg[i, 0, 0] * dH[k, 0, 0]
            ) / 2
        for j in range(1, 4):
            gamma[i, 0, 0] -= H[i, j] * dg[j, 0, 0] / 2
            for k in range(1, 4):
                dgamma[k, i, 0, 0] -= (
                    dH[k, i, j] * dg[j, 0, 0] + H[i, j] * ddg[k - offset, j - offset, 0, 0]
                ) / 2
        for b in range(1, 4):
            for c in range(1, 4):
                for d in range(1, 4):
                    lower = dg[b, d, c] + dg[c, d, b] - dg[d, b, c]
                    gamma[i, b, c] += H[i, d] * lower / 2
                    for k in range(1, 4):
                        dgamma[k, i, b, c] += (
                            dH[k, i, d] * lower
                            + H[i, d]
                            * (
                                ddg[k - offset, b - offset, d, c]
                                + ddg[k - offset, c - offset, d, b]
                                - ddg[k - offset, d - offset, b, c]
                            )
                        ) / 2
    xi = out.deturck[p]
    xi.fill(0)
    dxi.fill(0)
    for a in range(1, 4):
        delta = gamma[a, 0, 0] - reference_connection[ref, a, 0, 0]
        xi[a] = H[0, 0] * delta
        for k in range(1, 4):
            dxi[k, a] = dH[k, 0, 0] * delta + H[0, 0] * (
                dgamma[k, a, 0, 0] - reference_first[ref, k, a, 0, 0]
            )
        for b in range(1, 4):
            for c in range(1, 4):
                delta = gamma[a, b, c] - reference_connection[ref, a, b, c]
                xi[a] += H[b, c] * delta
                for k in range(1, 4):
                    dxi[k, a] += dH[k, b, c] * delta + H[b, c] * (
                        dgamma[k, a, b, c] - reference_first[ref, k, a, b, c]
                    )
    lowered.fill(0)
    dlowered.fill(0)
    for a in range(1, 4):
        for b in range(1, 4):
            lowered[a] += g[a, b] * xi[b]
            for k in range(1, 4):
                dlowered[k, a] += dg[k, a, b] * xi[b] + g[a, b] * dxi[k, b]
    electric_norm = 0 * g[0, 0]
    for i in range(1, 4):
        for j in range(1, 4):
            electric_norm += H[i, j] * potential_first[m, i, 0] * potential_first[m, j, 0]
    out.einstein[p].fill(0)
    out.deturck_term[p].fill(0)
    ricci_tt = 0 * g[0, 0]
    for i in range(1, 4):
        ricci_tt += dgamma[i, i, 0, 0] - gamma[0, 0, i] * gamma[i, 0, 0]
        for j in range(1, 4):
            ricci_tt += gamma[j, j, i] * gamma[i, 0, 0]
        out.deturck_term[p, 0, 0] -= gamma[i, 0, 0] * lowered[i]
    out.einstein[p, 0, 0] = ricci_tt + 3 * g[0, 0] / L**2 - coupling * electric_norm / 2
    for a in range(1, 4):
        for b in range(1, 4):
            ricci = -dgamma[b, 0, a, 0] - gamma[0, a, 0] * gamma[0, b, 0]
            harmonic = (dlowered[a, b] + dlowered[b, a]) / 2
            for c in range(1, 4):
                ricci += dgamma[c, c, a, b] - dgamma[b, c, a, c] + gamma[0, 0, c] * gamma[c, a, b]
                harmonic -= gamma[c, a, b] * lowered[c]
                for d in range(1, 4):
                    ricci += gamma[c, c, d] * gamma[d, a, b] - gamma[c, b, d] * gamma[d, a, c]
            stress = H[0, 0] * (
                potential_first[m, a, 0] * potential_first[m, b, 0] - g[a, b] * electric_norm / 2
            )
            out.einstein[p, a, b] = ricci + 3 * g[a, b] / L**2 - coupling * stress
            out.deturck_term[p, a, b] = harmonic
    divergence = 0 * g[0, 0]
    for i in range(1, 4):
        trace = -gamma[0, 0, i]
        for c in range(1, 4):
            trace += gamma[c, c, i]
        for j in range(1, 4):
            divergence += (
                H[i, j] * potential_second[m, i, j, 0]
                + (dH[i, i, j] + trace * H[i, j]) * potential_first[m, j, 0]
            )
    out.maxwell[p] = volume[m] * H[0, 0] * divergence


@njit(cache=True)
def _static_point_harmonic(
    p,
    metric,
    first,
    second,
    potential_first,
    potential_second,
    volume,
    reference_connection,
    reference_first,
    L,
    coupling,
    out,
    scratch,
    metric_index,
    reference_index,
):
    """Combine Ricci and DeTurck before contracting the second derivatives.

    We use this form for Jacobian products. The physical checks compute the two tensors
    separately.
    """
    w = get_thread_id()
    g, dg, ddg = metric[metric_index], first[metric_index], second[metric_index]
    ref = reference_index
    offset = 4 - ddg.shape[0]
    H, G = out.inverse[p], out.connection[p]
    dH = scratch.inverse_first[w]
    lower = scratch.connection_first[w, 0]
    dS = scratch.vector_first[w]
    xi_lower = scratch.lowered[w]
    H.fill(0)
    H[0, 0] = 1 / g[0, 0]
    a, b, c, d, e, f = g[1, 1], g[1, 2], g[1, 3], g[2, 2], g[2, 3], g[3, 3]
    det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
    H[1, 1], H[2, 2], H[3, 3] = (d * f - e * e) / det, (a * f - c * c) / det, (a * d - b * b) / det
    H[1, 2] = H[2, 1] = (c * e - b * f) / det
    H[1, 3] = H[3, 1] = (b * e - c * d) / det
    H[2, 3] = H[3, 2] = (b * c - a * e) / det
    dH.fill(0)
    for k in range(1, 4):
        dH[k, 0, 0] = -(H[0, 0] ** 2) * dg[k, 0, 0]
        temporary = scratch.lowered_first[w]
        for a in range(1, 4):
            for c in range(1, 4):
                value = 0 * g[0, 0]
                for d in range(1, 4):
                    value += H[a, d] * dg[k, d, c]
                temporary[a, c] = value
        for a in range(1, 4):
            for b in range(a, 4):
                value = 0 * g[0, 0]
                for c in range(1, 4):
                    value -= temporary[a, c] * H[c, b]
                dH[k, a, b] = dH[k, b, a] = value
    G.fill(0)
    lower.fill(0)
    for i in range(1, 4):
        lower[0, 0, i] = lower[0, i, 0] = dg[i, 0, 0] / 2
        lower[i, 0, 0] = -dg[i, 0, 0] / 2
        G[0, 0, i] = G[0, i, 0] = H[0, 0] * dg[i, 0, 0] / 2
        for j in range(1, 4):
            G[i, 0, 0] -= H[i, j] * dg[j, 0, 0] / 2
        for j in range(1, 4):
            for k in range(1, 4):
                lower[i, j, k] = (dg[j, i, k] + dg[k, i, j] - dg[i, j, k]) / 2
    for i in range(1, 4):
        for j in range(1, 4):
            for k in range(1, 4):
                for ell in range(1, 4):
                    G[i, j, k] += H[i, ell] * lower[ell, j, k]
    xi = out.deturck[p]
    xi.fill(0)
    for i in range(1, 4):
        xi[i] = H[0, 0] * (G[i, 0, 0] - reference_connection[ref, i, 0, 0])
        for j in range(1, 4):
            for k in range(1, 4):
                xi[i] += H[j, k] * (G[i, j, k] - reference_connection[ref, i, j, k])
    xi_lower.fill(0)
    for i in range(1, 4):
        for j in range(1, 4):
            xi_lower[i] += g[i, j] * xi[j]
    # Trace the reference connection once before differentiating its product with g_bm
    reference_terms = scratch.lowered_first[w]
    for m in range(1, 4):
        value = H[0, 0] * reference_connection[ref, m, 0, 0]
        for c in range(1, 4):
            for d in range(1, 4):
                value += H[c, d] * reference_connection[ref, m, c, d]
        reference_terms[0, m] = value
    for a in range(1, 4):
        for m in range(1, 4):
            value = dH[a, 0, 0] * reference_connection[ref, m, 0, 0]
            value += H[0, 0] * reference_first[ref, a, m, 0, 0]
            for c in range(1, 4):
                for d in range(1, 4):
                    value += dH[a, c, d] * reference_connection[ref, m, c, d]
                    value += H[c, d] * reference_first[ref, a, m, c, d]
            reference_terms[a, m] = value
    dS.fill(0)
    for a in range(1, 4):
        for b in range(1, 4):
            for m in range(1, 4):
                dS[a, b] += dg[a, b, m] * reference_terms[0, m]
                dS[a, b] += g[b, m] * reference_terms[a, m]
    electric = 0 * g[0, 0]
    for i in range(1, 4):
        for j in range(1, 4):
            electric += (
                H[i, j] * potential_first[metric_index, i, 0] * potential_first[metric_index, j, 0]
            )
    out.einstein[p].fill(0)
    out.deturck_term[p].fill(0)
    reduced = 0 * g[0, 0]
    for i in range(1, 4):
        trace = G[0, 0, i]
        for j in range(1, 4):
            trace += G[j, j, i]
            reduced += (
                -H[i, j] * ddg[i - offset, j - offset, 0, 0] / 2 + dH[i, i, j] * lower[j, 0, 0]
            )
        reduced += (trace - 2 * G[0, 0, i] + xi_lower[i]) * G[i, 0, 0]
    out.einstein[p, 0, 0] = reduced + 3 * g[0, 0] / L**2 - coupling * electric / 2
    for a in range(1, 4):
        for b in range(a, 4):
            reduced = (dS[a, b] + dS[b, a]) / 2 - G[0, a, 0] * G[0, b, 0]
            reduced -= dH[b, 0, 0] * dg[a, 0, 0] / 2
            reduced -= (dH[a, 0, 0] * lower[b, 0, 0] + dH[b, 0, 0] * lower[a, 0, 0]) / 2
            for c in range(1, 4):
                trace = G[0, 0, c]
                for d in range(1, 4):
                    trace += G[d, d, c]
                    reduced -= H[c, d] * ddg[c - offset, d - offset, a, b] / 2
                    reduced += dH[c, c, d] * lower[d, a, b]
                    reduced -= dH[b, c, d] * dg[a, c, d] / 2
                    reduced -= (dH[a, c, d] * lower[b, c, d] + dH[b, c, d] * lower[a, c, d]) / 2
                    reduced -= G[c, b, d] * G[d, a, c]
                reduced += (trace + xi_lower[c]) * G[c, a, b]
            stress = H[0, 0] * (
                potential_first[metric_index, a, 0] * potential_first[metric_index, b, 0]
                - g[a, b] * electric / 2
            )
            out.einstein[p, a, b] = out.einstein[p, b, a] = (
                reduced + 3 * g[a, b] / L**2 - coupling * stress
            )
    divergence = 0 * g[0, 0]
    for i in range(1, 4):
        trace = -G[0, 0, i]
        for c in range(1, 4):
            trace += G[c, c, i]
        for j in range(1, 4):
            divergence += (
                H[i, j] * potential_second[metric_index, i, j, 0]
                + (dH[i, i, j] + trace * H[i, j]) * potential_first[metric_index, j, 0]
            )
    out.maxwell[p] = volume[metric_index] * H[0, 0] * divergence
