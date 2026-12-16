"""Precondition Newton with the local RN operator.

We factor each Fourier mode with short radial and transverse stencils and keep the interface
rows. Only the preconditioner uses the stencils. The Newton operator keeps the full spectral
derivatives. Repeated applications reuse the work arrays.
"""

import numpy as np
from scipy.sparse import csc_matrix

from . import layout
from ._stencils import _stencil_indices, _stencil_weights
from .fourier import solve_modes, sparse_inverse
from .pointwise import EquilibriumGeometry, evaluate_equilibrium_panel
from .warped import planar_rn_geometry


class RNPreconditioner:
    """Factor the coupled RN block and the two separate U and B equations by mode."""

    def __init__(self, problem):
        """Factor the planar strip equations and group harmonics sharing an inverse."""
        self.problem = problem
        grid = problem.grid
        stencil_points = 3 if len(grid.r) * len(grid.y) >= 2000 else 5
        self.shape = problem.bulk_shape
        self.radial_projection = grid.radial.projection
        self.transverse_projection = np.ascontiguousarray(grid.transverse.projection.T)
        patches = grid.radial.patches
        radial = _derivative_stencils(grid.r, patches, stencil_points, even=True)
        transverse = _derivative_stencils(grid.y, grid.transverse.patches, stencil_points)
        polynomial = _assemble_strip_operator(
            problem, _rn_linearization_coefficients(problem), radial, transverse
        )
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
        """Solve the independent strips and project back to patch coefficients.

        :param vector: Flat collocation residual.
        :param out: Destination for the correction.
        :returns: The output vector of modal corrections.
        """
        values = vector.reshape(self.shape)
        nodal = solve_modes(values, 2, self.inverses)
        target = out.reshape(self.shape)
        nr = self.shape[1]
        projected = self.radial_projection @ nodal.reshape(layout.FIELD_COUNT, nr, -1)
        np.matmul(projected.reshape(self.shape), self.transverse_projection, out=target)
        if self.problem.parameters.mu == 0:
            np.copyto(target[layout.LOG_V], values[layout.LOG_V])
        return out


def _assemble_strip_operator(problem, coefficients, radial, transverse):
    """Assemble the three coefficients of the strip operator in powers of ik.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param coefficients: Bulk and wall coefficients of the planar linearization.
    :param radial: Column indices and radial derivative weights.
    :param transverse: Column indices and transverse derivative weights.
    :returns: Sparse constant, first and second derivative blocks in the periodic direction.
    """
    grid = problem.grid
    bulk, wall = coefficients
    nr, ny = len(grid.r), len(grid.y)
    size = layout.FIELD_COUNT * nr * ny
    index = np.arange(size, dtype=np.int32).reshape(layout.FIELD_COUNT, nr, ny)
    field_count = layout.METRIC_COUNT if problem.parameters.mu == 0 else layout.FIELD_COUNT
    terms = [[], [], []]

    def add_entry(row, column, value, power=0):
        """Append nonzero entries to the block for one power of the Fourier wave number."""
        if not np.any(value):
            return
        row, column, value = np.broadcast_arrays(row, column, value)
        keep = value != 0
        terms[power].append((row[keep], column[keep], value[keep]))

    # At a patch corner the radial matching equations take precedence
    interior = np.ones(nr, bool)
    interior[-1] = False
    interior[grid.radial.interfaces] = False
    active = np.ones(ny, bool)
    active[[0, -1]] = False
    active[grid.transverse.interfaces] = False
    radii = np.flatnonzero(interior)
    radial_columns, dr, drr = radial
    transverse_columns, dy, dyy = transverse

    def assemble_equations(coefficients, columns, *, boundary=False):
        """Combine the local RN coefficients with the patch differentiation stencils."""
        i, j = np.repeat(radii, len(columns)), np.tile(columns, len(radii))
        for equation in range(field_count):
            row = index[equation, i, j]
            for field in range(layout.FIELD_COUNT):
                if not _same_block(equation, field):
                    continue
                weights = coefficients[:, equation, field]
                if not np.any(weights):
                    continue
                weights = weights[i].T
                column = index[field, i, j]
                add_entry(row, column, weights[layout.DX], 1)
                radial_values = weights[layout.DR, :, None] * dr[i]
                transverse_values = weights[layout.DY, :, None] * dy[j]
                if not boundary:
                    add_entry(row, column, weights[layout.DXX], 2)
                    radial_values += weights[layout.DRR, :, None] * drr[i]
                    transverse_values += weights[layout.DYY, :, None] * dyy[j]
                add_entry(
                    row,
                    column,
                    weights[layout.VALUE] + radial_values[:, 0] + transverse_values[:, 0],
                )
                add_entry(
                    row[:, None],
                    index[field, radial_columns[i, 1:], j[:, None]],
                    radial_values[:, 1:],
                )
                add_entry(
                    row[:, None],
                    index[field, i[:, None], transverse_columns[j, 1:]],
                    transverse_values[:, 1:],
                )

    assemble_equations(bulk, np.flatnonzero(active))
    if not grid.half:
        assemble_equations(wall[0], [0], boundary=True)
    assemble_equations(wall[1], [ny - 1], boundary=True)

    def match_interfaces(rows, interfaces, nodes, derivative, scale):
        """Match the values and first derivatives at duplicated patch endpoints."""
        for left, right in interfaces:
            add_entry(rows[left], rows[left], scale)
            add_entry(rows[left], rows[right], -scale)
            for k, sign in ((left, 1), (right, -1)):
                add_entry(rows[right], rows[nodes[k]], sign * scale * derivative[k, :, None])

    for field in range(field_count):
        scale = 1 / problem.reference.zh if field in layout.RADIAL_SHIFTS else 1
        rows = index[field]
        add_entry(rows[-1], rows[-1], scale)
        if grid.half:
            row = rows[radii, 0]
            if field in layout.REFLECTION_ODD_FIELDS:
                add_entry(row, row, scale)
            else:
                add_entry(row[:, None], rows[radii[:, None], transverse_columns[0]], scale * dy[0])
        match_interfaces(
            rows[interior].T, grid.transverse.interfaces, transverse_columns, dy, scale
        )
        match_interfaces(rows, grid.radial.interfaces, radial_columns, dr, scale)
    if problem.parameters.mu == 0:
        add_entry(index[layout.LOG_V], index[layout.LOG_V], 1)

    def assemble_matrix(entries):
        """Combine duplicate matrix entries in one sparse Fourier block."""
        if not entries:
            return csc_matrix((size, size))
        row, column, data = map(np.concatenate, zip(*entries))
        matrix = csc_matrix((data, (row, column)), shape=(size, size))
        matrix.eliminate_zeros()
        return matrix

    return tuple(assemble_matrix(entries) for entries in terms)


def _same_block(equation, field):
    """Keep the U and B equations separate from the coupled planar block."""
    if equation in (layout.U, layout.B) or field in (layout.U, layout.B):
        return equation == field
    return True


def _derivative_stencils(nodes, patches, count, *, even=False):
    """Differentiate on each patch with the central node in the first column.

    :param nodes: Physical coordinates, including both traces at a join.
    :param patches: Slices delimiting individual patches.
    :param count: Maximum nodes in each stencil.
    :param even: Interpolate in squared radius and apply the chain rule for r.
    :returns: Stencil indices and weights for the first two physical derivatives.
    """
    shape = (len(nodes), count)
    columns = np.zeros(shape, dtype=np.int32)
    first_weights = np.zeros(shape)
    second_weights = np.zeros(shape)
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
            first_weights[row, : len(indices)] = first
            second_weights[row, : len(indices)] = second
    return columns, first_weights, second_weights


def _rn_linearization_coefficients(problem):
    """Differentiate the local metric at RN before applying any grid matrices.

    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :returns: Bulk and wall responses to the value, gradient and pure second derivatives of each
        field.
    """
    parameters, reference = problem.parameters, problem.reference
    radius = problem.grid.r[:-1]
    nr = len(radius)
    # At RN the principal symbol is diagonal in coordinates. Probe the value
    # and six pure derivatives for each field, using x to batch the directions
    probes = layout.RN_PROBES_PER_FIELD
    direction_count = layout.FIELD_COUNT * probes
    variations = np.zeros((layout.FIELD_COUNT, layout.COMPONENT_COUNT, nr, direction_count, 3))
    for field in range(layout.FIELD_COUNT):
        for derivative in range(probes):
            variations[field, derivative, :, probes * field + derivative] = 1
    profiles = np.zeros((6, nr, direction_count, 6))
    profiles[0, :, :, 0] = 1
    geometry = EquilibriumGeometry(
        radius,
        np.array([-1.0, 0.0, 1.0]),
        profiles,
        *planar_rn_geometry(radius, reference, parameters.L),
        reference.zh,
        parameters.mu,
        parameters.L,
        parameters.kappa2 / parameters.gF2,
        False,
    )
    rows = np.empty((layout.FIELD_COUNT, nr, direction_count, 3), complex)
    evaluate_equilibrium_panel(
        geometry, variations, np.zeros_like(variations), 0, np.arange(nr), np.arange(3), rows
    )
    response = (
        rows.imag.transpose(3, 1, 0, 2).reshape(
            3, nr, layout.FIELD_COUNT, layout.FIELD_COUNT, probes
        )
        * layout.INVERSE_STEP
    )
    bulk, wall = response[1], response[[0, 2]]
    # Use matching derivative inputs so small near-boundary terms survive
    for coefficients in (bulk, wall):
        scale = np.max(abs(coefficients), axis=-2, keepdims=True)
        coefficients[abs(coefficients) < 2e-13 * scale] = 0
    return bulk, wall
