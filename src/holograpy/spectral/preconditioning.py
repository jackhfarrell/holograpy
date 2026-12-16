"""Precondition Newton with the local RN operator.

We factor each Fourier mode with short radial and transverse stencils and keep the interface
rows. Only the preconditioner uses the stencils. The Newton operator keeps the full spectral
derivatives. Repeated applications reuse the work arrays.
"""

import numpy as np
from numba import njit
from scipy.sparse import csc_matrix

from ._stencils import _stencil_indices, _stencil_weights
from .fourier import solve_modes, sparse_inverse
from .static_metric import MetricJets, MetricJetScratch, static_metric_jets
from .static_tensors import StaticScratch, StaticTensors, static_tensors


class RNPreconditioner:
    """Factor the coupled RN block and the two separate U and B equations by mode."""

    def __init__(self, problem):
        self.problem = problem
        grid = problem.grid
        stencil_points = 3 if len(grid.r) * len(grid.y) >= 2000 else 5
        self.shape = problem.bulk_shape
        modal = grid.channel.modal_matrices
        self.radial_projection = np.ascontiguousarray(modal.Ir[1:, 1:])
        self.transverse_projection = np.ascontiguousarray(modal.Iy.T)
        patches = tuple(slice(p.start - 1, p.stop - 1) for p in grid.channel.radial_patches)
        radial = _derivatives(grid.r, patches, stencil_points, even=True)
        transverse = _derivatives(grid.y, grid.channel.transverse_patches, stencil_points)
        polynomial = _differential_operator(problem, _rn_coefficients(problem), radial, transverse)
        maximum = len(grid.x) // 2
        if len(grid.x) < 65:
            selected = list(range(maximum + 1))
        else:
            selected = list(range(9))
            while selected[-1] < maximum:
                selected.append(min(maximum, round(selected[-1] * 1.35)))
        inverses = []
        for mode in selected:
            wave = 2 * np.pi * mode / grid.length
            matrix = polynomial[0] + 1j * wave * polynomial[1] - wave**2 * polynomial[2]
            if not np.any(matrix.data.imag):
                matrix = matrix.real
            norms = np.asarray(abs(matrix).max(axis=1).toarray()).ravel()
            scale = 1 / norms
            inverses.append(sparse_inverse(matrix, scale))
        frequencies = np.log1p(selected)
        self.inverses = [
            inverses[np.argmin(abs(frequencies - np.log1p(mode)))] for mode in range(maximum + 1)
        ]

    def precondition_into(self, vector, out):
        """Solve the independent strips and project back to patch coefficients."""
        values = vector.reshape(self.shape)
        nodal = solve_modes(values, 2, self.inverses)
        target = out.reshape(self.shape)
        nr = self.shape[1]
        projected = self.radial_projection @ nodal.reshape(8, nr, -1)
        np.matmul(projected.reshape(self.shape), self.transverse_projection, out=target)
        if self.problem.parameters.mu == 0:
            np.copyto(target[7], vector.reshape(self.shape)[7])
        return out


def _differential_operator(problem, coefficients, radial, transverse):
    """Assemble the three coefficients of the strip operator in powers of ik."""
    grid = problem.grid
    bulk, wall = coefficients
    nr, ny = len(grid.r), len(grid.y)
    size = 8 * nr * ny
    index = np.arange(size, dtype=np.int32).reshape(8, nr, ny)
    fields = 7 if problem.parameters.mu == 0 else 8
    terms = [[], [], []]

    def add(row, column, value, power=0):
        if not np.any(value):
            return
        row, column, value = np.broadcast_arrays(row, column, value)
        keep = value != 0
        terms[power].append((row[keep], column[keep], value[keep]))

    # At a patch corner the radial matching equations take precedence
    interior = np.ones(nr, bool)
    interior[-1] = False
    interior[grid.radial_interfaces] = False
    active = np.ones(ny, bool)
    active[[0, -1]] = False
    active[grid.transverse_interfaces] = False
    radii = np.flatnonzero(interior)
    ri, dr, drr = radial
    yj, dy, dyy = transverse

    def equations(coef, columns, *, boundary=False):
        i, j = np.repeat(radii, len(columns)), np.tile(columns, len(radii))
        for equation in range(fields):
            row = index[equation, i, j]
            for field in range(8):
                if not _same_block(equation, field):
                    continue
                c = coef[:, equation, field]
                if not np.any(c):
                    continue
                c = c[i].T
                col = index[field, i, j]
                add(row, col, c[2], 1)
                radial_values = c[1, :, None] * dr[i]
                transverse_values = c[3, :, None] * dy[j]
                if not boundary:
                    add(row, col, c[5], 2)
                    radial_values += c[4, :, None] * drr[i]
                    transverse_values += c[6, :, None] * dyy[j]
                add(row, col, c[0] + radial_values[:, 0] + transverse_values[:, 0])
                add(row[:, None], index[field, ri[i, 1:], j[:, None]], radial_values[:, 1:])
                add(row[:, None], index[field, i[:, None], yj[j, 1:]], transverse_values[:, 1:])

    equations(bulk, np.flatnonzero(active))
    if not grid.half:
        equations(wall[0], [0], boundary=True)
    equations(wall[1], [ny - 1], boundary=True)

    def match(rows, interfaces, nodes, derivative, scale):
        for left, right in interfaces:
            add(rows[left], rows[left], scale)
            add(rows[left], rows[right], -scale)
            for k, sign in ((left, 1), (right, -1)):
                add(rows[right], rows[nodes[k]], sign * scale * derivative[k, :, None])

    for field in range(fields):
        scale = 1 / problem.reference.zh if field in (4, 5) else 1
        rows = index[field]
        add(rows[-1], rows[-1], scale)
        if grid.half:
            row = rows[radii, 0]
            if field in (5, 6):
                add(row, row, scale)
            else:
                add(row[:, None], rows[radii[:, None], yj[0]], scale * dy[0])
        match(rows[interior].T, grid.transverse_interfaces, yj, dy, scale)
        match(rows, grid.radial_interfaces, ri, dr, scale)
    if fields == 7:
        add(index[7], index[7], 1)

    def assemble(entries):
        if not entries:
            return csc_matrix((size, size))
        row, column, data = map(np.concatenate, zip(*entries))
        matrix = csc_matrix((data, (row, column)), shape=(size, size))
        matrix.eliminate_zeros()
        return matrix

    return tuple(assemble(entries) for entries in terms)


def _same_block(equation, field):
    if equation in (4, 6) or field in (4, 6):
        return equation == field
    return True


def _derivatives(nodes, patches, count, *, even=False):
    shape = (len(nodes), count)
    columns = np.zeros(shape, dtype=np.int32)
    d = np.zeros(shape)
    dd = np.zeros(shape)
    for patch in patches:
        selected = nodes[patch]
        coordinate = selected**2 if even else selected
        for local, point in enumerate(coordinate):
            indices = _stencil_indices(len(selected), local, count=count)
            first = _stencil_weights(coordinate[indices], point, 1)
            second = _stencil_weights(coordinate[indices], point, 2)
            if even:
                second = 2 * first + 4 * point * second
                first = 2 * selected[local] * first
            # Put the center first so the two stencils sum in a fixed order
            center = local - indices[0]
            for weights in (indices, first, second):
                weights[0], weights[center] = weights[center], weights[0]
            row = patch.start + local
            columns[row, : len(indices)] = patch.start + indices
            d[row, : len(indices)] = first
            dd[row, : len(indices)] = second
    return columns, d, dd


def _rn_coefficients(problem):
    """Differentiate the local metric at RN before applying any grid matrices."""
    p, ref = problem.parameters, problem.reference
    radius = problem.grid.r[:-1]
    nr = len(radius)
    values = np.zeros((8, nr, 1, 1), complex)
    derivatives = np.zeros((8, 9, nr, 1, 1), complex)
    jets = MetricJets.workspace(nr, complex)
    tensors = StaticTensors.workspace(nr, complex)
    metric_scratch = MetricJetScratch.workspace(complex)
    tensor_scratch = StaticScratch.workspace(complex)
    reference_connection = np.zeros((nr, 4, 4, 4), complex)
    reference_first = np.zeros((nr, 4, 4, 4, 4), complex)
    coordinate = np.zeros(1)
    height = np.ones(1)

    def evaluate(connection_first=None):
        static_metric_jets(
            radius,
            coordinate,
            height,
            coordinate,
            coordinate,
            coordinate,
            values,
            derivatives,
            0,
            ref.zh,
            ref.Q2,
            p.mu,
            p.L,
            jets,
            metric_scratch,
        )
        static_tensors(
            *jets[:5],
            jets.volume,
            reference_connection,
            reference_first,
            p.L,
            p.kappa2 / p.gF2,
            tensors,
            tensor_scratch,
            connection_first,
        )

    evaluate(reference_first)
    reference_connection[:] = tensors.connection
    # At RN the metric is diagonal, so the mixed principal derivatives vanish.
    bulk = np.empty((nr, 8, 8, 7))
    wall = np.empty((2, nr, 8, 8, 7))
    epsilon = 1e-30
    for field in range(8):
        for derivative in range(7):
            values.fill(0)
            derivatives.fill(0)
            if derivative == 0:
                values[field] = 1j * epsilon
            else:
                derivatives[field, derivative - 1] = 1j * epsilon
            evaluate()
            _coefficient_rows(
                radius,
                ref.zh,
                p.L,
                values,
                tensors,
                jets.potential_first,
                epsilon,
                bulk[:, :, field, derivative],
                wall[:, :, :, field, derivative],
            )
    # Use matching derivative inputs so small near-boundary terms survive
    for coefficients in (bulk, wall):
        scale = np.max(abs(coefficients), axis=-2, keepdims=True)
        coefficients[abs(coefficients) < 2e-13 * scale] = 0
    return bulk, wall


@njit(cache=True)
def _coefficient_rows(radius, zh, L, values, tensors, potential_first, epsilon, bulk, wall):
    components = ((0, 0), (2, 2), (1, 1), (3, 3), (2, 1), (2, 3), (1, 3))
    for i in range(len(radius)):
        r = radius[i]
        s, z = 1 - r * r, zh * (1 - r * r)
        weights = (z * z / (r * r), s * s, z * z, z * z, zh * s * s / r, zh * s * s / r, z * z)
        for a in range(7):
            j, k = components[a]
            bulk[i, a] = (
                (tensors.einstein[i, j, k] - tensors.deturck_term[i, j, k]).imag
                * weights[a]
                / epsilon
            )
        bulk[i, 7] = tensors.maxwell[i].imag * zh * zh / r / epsilon
        inverse, connection = tensors.inverse[i], tensors.connection[i]
        for side in range(2):
            normal = (-1 if side == 0 else 1) / np.sqrt(inverse[3, 3])
            wall[side, i, 0] = (-normal * connection[3, 0, 0]).imag * z / (r * r) / epsilon
            wall[side, i, 1] = (-normal * connection[3, 2, 2]).imag * z / (zh * zh) / epsilon
            wall[side, i, 2] = (-normal * connection[3, 1, 1]).imag * z / epsilon
            wall[side, i, 3] = tensors.deturck[i, 3].imag * L * L / (zh * s * s) / epsilon
            wall[side, i, 4] = (-normal * connection[3, 2, 1]).imag * z / (zh * r) / epsilon
            wall[side, i, 5] = values[5, i, 0, 0].imag / zh / epsilon
            wall[side, i, 6] = values[6, i, 0, 0].imag / epsilon
            flux = 0j
            for k in range(1, 4):
                flux += inverse[3, k] * potential_first[i, k, 0]
            wall[side, i, 7] = (
                (normal * inverse[0, 0] * flux).imag * L**3 * zh * zh / z**3 / epsilon
            )
