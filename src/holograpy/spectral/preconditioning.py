"""Precondition Newton with the local RN operator.

We factor each Fourier mode with short radial and transverse stencils and keep the interface
rows. Only the preconditioner uses the stencils. The Newton operator keeps the full spectral
derivatives. Repeated applications reuse the work arrays.
"""

from os import environ
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange
from numba.typed import List
from scipy.linalg import qr
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spilu

from ._stencils import _stencil_indices, _stencil_weights
from .linalg import RealFourier, SparseLU, _sparse_solve
from .static_metric import MetricJets, MetricJetScratch, static_metric_jets
from .static_tensors import StaticScratch, StaticTensors, static_tensors


@njit(cache=True, parallel=True)
def _combine_basis_into(basis, weights, out):
    for point in prange(out.shape[0]):
        for column in range(out.shape[1]):
            value = 0.0
            for row in range(len(basis)):
                value += basis[row, point] * weights[row, column]
            out[point, column] = value


@njit(cache=True, parallel=True)
def _recycled_spaces(directions, images, permutation, right, left, out, scratch):
    for point in prange(len(images)):
        row = scratch[get_thread_id()]
        for j in range(len(permutation)):
            row[j] = images[point, j]
        for column in range(right.shape[1]):
            direction, image = 0.0, 0.0
            for j in range(len(permutation)):
                direction += directions[point, permutation[j]] * right[j, column]
                image += row[j] * left[j, column]
            out[point, column] = direction
            images[point, column] = image


class RecycledPreconditioner:
    """Improve the fixed inverse with a few directions from the last Krylov solve.

    Before solving, we reapply the current Jacobian to those directions. For the image basis
    Q and matching directions Z, M=M0+(Z-M0 Q) Q.T is exact on Q. Only the small correction
    changes, and it stays fixed within each GMRES solve.
    """

    def __init__(self, base, rank=8):
        if rank < 1:
            raise ValueError("The recycling rank must be positive")
        self.base = base
        self.rank = rank
        size = int(np.prod(base.shape))
        self.directions = np.empty((size, rank))
        self.images = np.empty((size, rank), order="F")
        self.corrections = np.empty((size, rank))
        self.weights = np.empty(rank)
        self.work = np.empty(size)
        self.capture = np.empty(size)
        self.small_scratch = np.empty((get_num_threads(), rank))
        self.pending = 0
        self.active = 0

    def prepare(self, problem):
        """Update the Jacobian images and drop dependent directions."""
        if self.pending == 0:
            return
        for j in range(self.pending):
            problem.jvp_into(self.directions[:, j], self.images[:, j])
        # The triangular factor has the same singular values as the full matrix
        q, r, permutation = qr(
            self.images[:, : self.pending],
            mode="economic",
            pivoting=True,
            overwrite_a=True,
            check_finite=False,
        )
        small_q, singular, vh = np.linalg.svd(r, full_matrices=False)
        keep = singular > singular[0] * 1e-10
        self.active = int(np.count_nonzero(keep))
        if self.active == 0:
            return
        if not np.shares_memory(q, self.images):
            np.copyto(self.images[:, : self.pending], q)
        _recycled_spaces(
            self.directions,
            self.images,
            permutation,
            vh[keep].T / singular[keep],
            small_q[:, keep],
            self.corrections,
            self.small_scratch,
        )
        for j in range(self.active):
            self.base.precondition_into(self.images[:, j], self.work)
            np.subtract(self.corrections[:, j], self.work, out=self.corrections[:, j])

    def remember(self, krylov, iterations):
        """Keep the least amplified directions among the completed Arnoldi iterations."""
        if iterations == 0:
            return
        # The original residual can force a restart before the basis is full
        columns = np.flatnonzero(np.any(krylov.hessenberg != 0, axis=0))
        if not len(columns):
            return
        count = int(columns[-1]) + 1
        _, _, vh = np.linalg.svd(krylov.hessenberg[:count, :count], full_matrices=False)
        pending = min(self.rank, count)
        if krylov.basis.dtype == np.float32:
            _combine_basis_into(krylov.basis[:count], vh[-pending:].T, self.directions[:, :pending])
        else:
            np.matmul(krylov.basis[:count].T, vh[-pending:].T, out=self.directions[:, :pending])
        # Apply the old inverse before replacing its saved directions
        for j in range(pending):
            self.precondition_into(self.directions[:, j], self.capture)
            self.directions[:, j] = self.capture
        self.pending = pending

    def precondition_into(self, vector, out):
        """Apply the base inverse and its saved correction."""
        if vector.dtype == np.float32:
            np.copyto(self.capture, vector)
            vector = self.capture
        self.base.precondition_into(vector, out)
        if self.active:
            np.matmul(self.images[:, : self.active].T, vector, out=self.weights[: self.active])
            np.matmul(
                self.corrections[:, : self.active], self.weights[: self.active], out=self.work
            )
            np.add(out, self.work, out=out)
        return out


class RNInverseWorkspace(NamedTuple):
    values: np.ndarray
    modes: np.ndarray
    corrections: np.ndarray
    nodal: np.ndarray
    scratch: np.ndarray
    rhs: np.ndarray
    solution: np.ndarray

    @classmethod
    def allocate(cls, shape):
        """Allocate the Fourier, strip-solve and modal correction buffers."""
        fields, nr, nx, ny = shape
        return cls(
            np.empty((nx, fields, nr, ny)),
            np.empty((nx, fields, nr, ny)),
            np.empty((nx, fields, nr, ny)),
            np.empty(shape),
            np.empty((nr, nx, ny)),
            np.empty((nx // 2 + 1, fields * nr * ny), complex),
            np.empty((nx // 2 + 1, fields * nr * ny), complex),
        )


class RNPreconditioner:
    """Factor each Fourier mode at setup.

    The six metric and electric fields stay coupled, while U and B are inverted separately.
    Setting coupled=True keeps all local RN couplings, and spectral=True uses full patch
    derivatives. With both options and mode_spacing=1, the factors invert the clean spectral
    Jacobian.
    """

    def __init__(
        self,
        problem,
        *,
        stencil_points=None,
        coupled=False,
        mode_spacing=None,
        incomplete=False,
        incomplete_from=9,
        drop_tolerance=1e-4,
        fill_factor=3,
        incomplete_probe_limit=0.5,
        spectral=False,
        progress=None,
        bounded_incomplete=False,
        maximum_factor_bytes=None,
        coefficient_data=None,
    ):
        if incomplete_from < 0 or drop_tolerance < 0 or fill_factor < 1:
            raise ValueError("Incomplete factors need nonnegative cutoff/drop and fill >= 1")
        if not np.isfinite(incomplete_probe_limit) or incomplete_probe_limit <= 0:
            raise ValueError("The incomplete inverse probe limit must be finite and positive")
        self.problem = SimpleNamespace(
            grid=problem.grid,
            parameters=problem.parameters,
            reference=problem.reference,
            bulk_shape=problem.bulk_shape,
        )
        self.coupled = coupled
        self.spectral = spectral
        self.incomplete = incomplete
        self.incomplete_fallbacks = []
        self.incomplete_modes = []
        grid = problem.grid
        if stencil_points is None:
            stencil_points = 3 if len(grid.r) * len(grid.y) >= 2000 else 5
        self.stencil_points = stencil_points
        self.shape = problem.bulk_shape
        self.work = RNInverseWorkspace.allocate(self.shape)
        self.fourier = RealFourier.allocate(len(grid.x))
        channel = getattr(grid, "channel", None)
        modal = None if channel is None else channel.modal_matrices
        self.radial_projection = None
        self.transverse_projection = None
        if modal is not None:
            self.radial_projection = np.ascontiguousarray(modal.Ir[1:, 1:])
            self.transverse_projection = np.ascontiguousarray(modal.Iy.T)
        self.radial_patches = _patches(grid, "radial")
        self.transverse_patches = _patches(grid, "transverse")
        if spectral:
            self.radial_stencils = _spectral_rows(grid.r, grid.Dr, grid.Drr, self.radial_patches)
            self.transverse_stencils = _spectral_rows(
                grid.y, grid.Dy, grid.Dyy, self.transverse_patches
            )
        else:
            self.radial_stencils = _derivatives(
                grid.r, self.radial_patches, stencil_points, even=True
            )
            self.transverse_stencils = _derivatives(grid.y, self.transverse_patches, stencil_points)
        coefficients = _rn_coefficients(problem) if coefficient_data is None else coefficient_data
        self.coefficients = coefficients
        self.factors = []
        self.scales = []
        self.factor_nnz = 0
        self.factor_storage_bytes = 0
        self.incomplete_probe_defects = {}
        # The optional kernel builds bulk rows once at setup, while Python keeps the
        # boundary and interface rows and handles custom or unsupported coefficients
        library = environ.get("HOLOGRAPY_CPP_RN_ASSEMBLY")
        if library and coefficient_data is None:
            from ._rn_assembly import assemble_bulk_polynomial

            fields = [[coupled or _same_block(eq, field) for field in range(8)] for eq in range(8)]
            bulk_polynomial = assemble_bulk_polynomial(
                library, coefficients[0], self.radial_stencils, self.transverse_stencils, fields
            )
            polynomial = tuple(
                self.differential_operator(
                    0, coefficients, power=k, bulk_matrix=bulk_matrix
                ).tocsc()
                for k, bulk_matrix in enumerate(bulk_polynomial)
            )
        else:
            polynomial = tuple(
                self.differential_operator(0, coefficients, power=k).tocsc() for k in range(3)
            )
        self.polynomial = polynomial
        maximum = len(grid.x) // 2
        if mode_spacing is None:
            mode_spacing = 1.35 if len(grid.x) >= 65 else 1.0
        selected = list(range(min(8, maximum) + 1))
        if mode_spacing <= 1:
            selected = list(range(maximum + 1))
        else:
            while selected[-1] < maximum:
                selected.append(
                    min(maximum, max(selected[-1] + 1, int(round(selected[-1] * mode_spacing))))
                )
        self.factor_modes = np.array(selected, dtype=int)
        self.mode_factor_indices = np.array(
            [
                int(np.argmin(abs(np.log1p(self.factor_modes) - np.log1p(mode))))
                for mode in range(maximum + 1)
            ]
        )
        unique_factors, unique_scales = [], []
        for mode in selected:
            wave = 2 * np.pi * mode / grid.length
            matrix = self.factor_matrix(mode, wave, polynomial)
            if not coupled and not np.any(matrix.data.imag):
                matrix = matrix.real
            norms = np.asarray(abs(matrix).max(axis=1).toarray()).ravel()
            scale = 1 / norms
            matrix = matrix.multiply(scale[:, None]).tocsc()
            if incomplete and mode >= incomplete_from:
                try:
                    lu = spilu(
                        matrix,
                        drop_tol=drop_tolerance,
                        fill_factor=fill_factor,
                        diag_pivot_thresh=0.1,
                    )
                    # Check for tiny pivots even when factorization succeeds
                    probe = np.column_stack(
                        (np.ones(matrix.shape[0]), np.sin(np.arange(matrix.shape[0]) + 0.5))
                    ).astype(matrix.dtype)
                    solved = lu.solve(probe)
                    defect = np.linalg.norm(matrix @ solved - probe, axis=0) / np.linalg.norm(
                        probe, axis=0
                    )
                    self.incomplete_probe_defects[int(mode)] = defect.tolist()
                    if not np.isfinite(defect).all():
                        raise RuntimeError("Incomplete inverse produced nonfinite setup probes")
                    if np.max(defect) > incomplete_probe_limit:
                        raise RuntimeError("Incomplete inverse failed its setup probes")
                    factor = SparseLU.from_factor(lu)
                    self.incomplete_modes.append(mode)
                except RuntimeError:
                    if bounded_incomplete:
                        raise RuntimeError(
                            f"Bounded incomplete factor failed for Fourier mode {mode}"
                        )
                    self.incomplete_fallbacks.append(mode)
                    factor = SparseLU.from_matrix(matrix)
            else:
                factor = SparseLU.from_matrix(matrix)
            self.factor_storage_bytes += sum(a.nbytes for a in factor)
            if (
                maximum_factor_bytes is not None
                and self.factor_storage_bytes > maximum_factor_bytes
            ):
                raise MemoryError(f"RN factors exceed the {maximum_factor_bytes}-byte budget")
            unique_factors.append(factor)
            unique_scales.append(scale)
            self.factor_nnz += len(factor.lower_data) + len(factor.upper_data)
            if progress is not None:
                progress(int(mode), self.factor_nnz)
        for index in self.mode_factor_indices:
            factor = unique_factors[index]
            owned = factor._replace(
                real_scratch=np.empty_like(factor.real_scratch),
                complex_scratch=np.empty_like(factor.complex_scratch),
            )
            self.factors.append(owned)
            self.scales.append(unique_scales[index])
        self.mode_factors = tuple(self.factors)
        self.mode_scales = tuple(self.scales)
        self.parallel_modes = _homogeneous_factors(self.mode_factors)
        self.parallel_factors = List(self.mode_factors) if self.parallel_modes else None
        self.parallel_scales = np.stack(self.scales) if self.parallel_modes else None

    def factor_matrix(self, mode, wave, polynomial):
        """Evaluate the sparse matrix polynomial at the given longitudinal wave number."""
        return polynomial[0] + 1j * wave * polynomial[1] - wave**2 * polynomial[2]

    def precondition_into(self, vector, out):
        """Solve the independent Fourier strips."""
        work = self.work
        _to_fourier_layout(vector.reshape(self.shape), work.values)
        self.fourier.forward_into(work.values, work.modes)
        self.rotate_rhs_modes()
        if self.parallel_modes:
            _solve_modes_into(
                self.parallel_factors,
                self.parallel_scales,
                work.modes,
                work.corrections,
                work.rhs,
                work.solution,
            )
        else:
            for mode, (factor, scale) in enumerate(zip(self.factors, self.scales)):
                _mode_rhs(work.modes, mode, scale, work.rhs[mode])
                factor.solve_into(work.rhs[mode], work.solution[mode])
                _store_mode(work.solution[mode], mode, work.corrections)
        self.refine_fourier_modes()
        self.rotate_solution_modes()
        self.fourier.inverse_into(work.corrections, work.values)
        _from_fourier_layout(work.values, work.nodal)
        target = out.reshape(self.shape)
        if self.radial_projection is None:
            np.copyto(target, work.nodal)
        else:
            nr = self.shape[1]
            if getattr(self.problem.grid, "block_contractions", False):
                from .modal_contract import radial_apply, transverse_apply

                for field in range(8):
                    radial_apply(
                        work.nodal[field],
                        self.radial_projection,
                        self.problem.grid.radial_bounds,
                        work.scratch,
                    )
                    transverse_apply(
                        work.scratch,
                        self.transverse_projection.T,
                        self.problem.grid.transverse_bounds,
                        target[field],
                    )
            else:
                for field in range(8):
                    np.matmul(
                        self.radial_projection,
                        work.nodal[field].reshape(nr, -1),
                        out=work.scratch.reshape(nr, -1),
                    )
                    np.matmul(work.scratch, self.transverse_projection, out=target[field])
        if self.problem.parameters.mu == 0:
            np.copyto(target[7], vector.reshape(self.shape)[7])
        return out

    def refine_fourier_modes(self):
        """Allow a small spectral correction before transforming back."""

    def rotate_rhs_modes(self):
        """Override to rotate the Fourier right-hand side for real factors."""

    def rotate_solution_modes(self):
        """Override to restore the physical phase before transforming back."""

    def differential_operator(self, wave, coefficients=None, *, power=None, bulk_matrix=None):
        """Assemble the strip operator at a given wave number with fixed local coefficients.

        Supplying power selects A0, A1, or A2 in A(k) = A0 + ik A1 - k² A2,
        while bulk_matrix supplies its bulk rows before boundary and interface rows replace
        them. Without a bulk matrix, this method also assembles the bulk rows.
        """
        if coefficients is None:
            coefficients = self.coefficients
        bulk, wall = coefficients
        constant = 1 if power in (None, 0) else 0
        linear = 1j * wave if power is None else int(power == 1)
        quadratic = -(wave**2) if power is None else int(power == 2)
        grid, p = self.problem.grid, self.problem.parameters
        nr, ny = len(grid.r), len(grid.y)
        points = nr * ny
        matrix = (
            lil_matrix((8 * points, 8 * points), dtype=complex)
            if bulk_matrix is None
            else bulk_matrix.tolil()
        )
        radial, transverse = self.radial_stencils, self.transverse_stencils
        for i in range(nr - 1) if bulk_matrix is None else ():
            ri, dr, drr = radial[i]
            for j in range(ny):
                yj, dy, dyy = transverse[j]
                for equation in range(8):
                    row = equation * points + i * ny + j
                    local = {}
                    for field in range(8):
                        if not self.coupled and not _same_block(equation, field):
                            continue
                        c = (
                            bulk[i, j, equation, field]
                            if bulk.ndim == 5
                            else bulk[i, equation, field]
                        )
                        _add(
                            local,
                            field * points + i * ny + j,
                            constant * c[0] + linear * c[2] + quadratic * c[5],
                        )
                        for k, d, dd in zip(ri, dr, drr):
                            _add(
                                local,
                                field * points + k * ny + j,
                                (constant * c[1] + linear * c[7]) * d + constant * c[4] * dd,
                            )
                        for k, d, dd in zip(yj, dy, dyy):
                            _add(
                                local,
                                field * points + i * ny + k,
                                (constant * c[3] + linear * c[9]) * d + constant * c[6] * dd,
                            )
                        if constant and c[8] != 0:
                            for k, d in zip(ri, dr):
                                for ell, e in zip(yj, dy):
                                    _add(local, field * points + k * ny + ell, c[8] * d * e)
                    _set_row(matrix, row, local)
        for side, j in enumerate((0, ny - 1)):
            for i in range(nr - 1):
                if side == 0 and getattr(grid, "half", False):
                    for equation in range(8):
                        row = equation * points + i * ny + j
                        scale = constant * (
                            1 / self.problem.reference.zh if equation in (4, 5) else 1
                        )
                        if equation in (5, 6):
                            _set_row(matrix, row, {row: scale})
                        else:
                            yj, dy, _ = transverse[j]
                            _set_row(
                                matrix,
                                row,
                                {equation * points + i * ny + k: scale * d for k, d in zip(yj, dy)},
                            )
                    continue
                ri, dr, _ = radial[i]
                yj, dy, _ = transverse[j]
                for equation in range(8):
                    row = equation * points + i * ny + j
                    local = {}
                    for field in range(8):
                        if not self.coupled and not _same_block(equation, field):
                            continue
                        c = wall[side, i, equation, field]
                        _add(local, field * points + i * ny + j, constant * c[0] + linear * c[2])
                        for k, d in zip(ri, dr):
                            _add(local, field * points + k * ny + j, constant * c[1] * d)
                        for k, d in zip(yj, dy):
                            _add(local, field * points + i * ny + k, constant * c[3] * d)
                    _set_row(matrix, row, local)
        for field in range(8):
            factor = constant * (1 / self.problem.reference.zh if field in (4, 5) else 1)
            for j in range(ny):
                row = field * points + (nr - 1) * ny + j
                _set_row(matrix, row, {row: factor})
        for left, right in zip(self.transverse_patches[:-1], self.transverse_patches[1:]):
            j, k = left.stop - 1, right.start
            for field in range(8):
                factor = constant * (1 / self.problem.reference.zh if field in (4, 5) else 1)
                for i in range(nr - 1):
                    row = field * points + i * ny + j
                    _set_row(
                        matrix,
                        row,
                        {field * points + i * ny + j: factor, field * points + i * ny + k: -factor},
                    )
                    local = {}
                    for position, sign in ((j, 1), (k, -1)):
                        yj, dy, _ = transverse[position]
                        for ell, d in zip(yj, dy):
                            _add(local, field * points + i * ny + ell, factor * sign * d)
                    _set_row(matrix, field * points + i * ny + k, local)
        for left, right in zip(self.radial_patches[:-1], self.radial_patches[1:]):
            i, k = left.stop - 1, right.start
            for field in range(8):
                factor = constant * (1 / self.problem.reference.zh if field in (4, 5) else 1)
                for j in range(ny):
                    row = field * points + i * ny + j
                    _set_row(
                        matrix,
                        row,
                        {field * points + i * ny + j: factor, field * points + k * ny + j: -factor},
                    )
                    local = {}
                    for position, sign in ((i, 1), (k, -1)):
                        ri, dr, _ = radial[position]
                        for ell, d in zip(ri, dr):
                            _add(local, field * points + ell * ny + j, factor * sign * d)
                    _set_row(matrix, field * points + k * ny + j, local)
        if p.mu == 0:
            for point in range(points):
                _set_row(matrix, 7 * points + point, {7 * points + point: constant})
        return matrix.tocsc()


def _homogeneous_factors(factors):
    first = factors[0]
    return all(all(a.dtype == b.dtype for a, b in zip(factor, first)) for factor in factors[1:])


@njit(cache=True, parallel=True)
def _solve_modes_into(factors, scales, modes, corrections, rhs, solution):
    # Give each factor its own scratch arrays so threads can solve at once
    for index in prange(len(factors)):
        mode = np.int64(index)
        _mode_rhs(modes, mode, scales[mode], rhs[mode])
        _sparse_solve(factors[mode], rhs[mode], solution[mode], factors[mode].complex_scratch)
        _store_mode(solution[mode], mode, corrections)


def _same_block(equation, field):
    if equation in (4, 6) or field in (4, 6):
        return equation == field
    return True


def _patches(grid, direction):
    channel = getattr(grid, "channel", None)
    if channel is None:
        return (slice(0, len(grid.r) if direction == "radial" else len(grid.y)),)
    patches = getattr(channel, direction + "_patches")
    if not patches:
        return (slice(0, len(grid.r) if direction == "radial" else len(grid.y)),)
    if direction == "radial":
        return tuple(slice(p.start - 1, p.stop - 1) for p in patches)
    return patches


def _derivatives(nodes, patches, count, *, even=False):
    rows = [None] * len(nodes)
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
            rows[patch.start + local] = (patch.start + indices, first, second)
    return rows


def _add(row, index, value):
    if value != 0:
        row[index] = row.get(index, 0) + value


def _set_row(matrix, index, entries):
    keep = {column: value for column, value in entries.items() if value != 0}
    matrix.rows[index] = list(keep)
    matrix.data[index] = list(keep.values())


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

    def evaluate():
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
        )

    evaluate()
    reference_connection[:] = tensors.connection
    _connection_first(jets.first, jets.second, tensors.inverse, reference_first)
    bulk = np.empty((nr, 8, 8, 10))
    wall = np.empty((2, nr, 8, 8, 10))
    epsilon = 1e-30
    for field in range(8):
        for derivative in range(10):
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
    # The diagonal RN metric makes the mixed principal derivatives vanish
    bulk[..., 7:] = 0
    # Use matching derivative inputs so small near-boundary terms survive
    for coefficients in (bulk, wall):
        scale = np.max(abs(coefficients), axis=-2, keepdims=True)
        coefficients[abs(coefficients) < 2e-13 * scale] = 0
    return bulk, wall


@njit(cache=True)
def _connection_first(first, second, inverse, out):
    dH = np.empty((4, 4, 4), np.complex128)
    for point in range(len(first)):
        H, dg, ddg = inverse[point], first[point], second[point]
        dH.fill(0)
        for k in range(4):
            for a in range(4):
                for b in range(4):
                    for c in range(4):
                        for d in range(4):
                            dH[k, a, b] -= H[a, c] * dg[k, c, d] * H[d, b]
        for k in range(4):
            for a in range(4):
                for b in range(4):
                    for c in range(4):
                        value = 0j
                        for d in range(4):
                            value += (
                                dH[k, a, d] * (dg[b, d, c] + dg[c, d, b] - dg[d, b, c])
                                + H[a, d] * (ddg[k, b, d, c] + ddg[k, c, d, b] - ddg[k, d, b, c])
                            ) / 2
                        out[point, k, a, b, c] = value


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


@njit(cache=True)
def _to_fourier_layout(source, target):
    for a in range(source.shape[0]):
        for i in range(source.shape[1]):
            for x in range(source.shape[2]):
                for j in range(source.shape[3]):
                    target[x, a, i, j] = source[a, i, x, j]


@njit(cache=True)
def _from_fourier_layout(source, target):
    for a in range(target.shape[0]):
        for i in range(target.shape[1]):
            for x in range(target.shape[2]):
                for j in range(target.shape[3]):
                    target[a, i, x, j] = source[x, a, i, j]


@njit(cache=True)
def _mode_rhs(modes, mode, scale, out):
    nr, ny = modes.shape[2], modes.shape[3]
    for a in range(8):
        for i in range(nr):
            for j in range(ny):
                index = (a * nr + i) * ny + j
                if mode == 0:
                    value = complex(modes[0, a, i, j], 0)
                else:
                    value = complex(modes[2 * mode - 1, a, i, j], -modes[2 * mode, a, i, j])
                out[index] = value * scale[index]


@njit(cache=True)
def _store_mode(source, mode, out):
    nr, ny = out.shape[2], out.shape[3]
    for a in range(8):
        for i in range(nr):
            for j in range(ny):
                value = source[(a * nr + i) * ny + j]
                if mode == 0:
                    out[0, a, i, j] = value.real
                else:
                    out[2 * mode - 1, a, i, j] = value.real
                    out[2 * mode, a, i, j] = -value.imag


def _spectral_rows(nodes, first, second, patches):
    """Use full patch derivatives without making dense modal blocks."""
    rows = [None] * len(nodes)
    for patch in patches:
        indices = np.arange(len(nodes))[patch]
        for i in indices:
            rows[i] = (indices, first[i, indices], second[i, indices])
    return rows
