"""Krylov solves, fixed inverses and real Fourier maps with reusable buffers.

Because the Krylov operators write their results into the supplied arrays, each solve needs
its own workspace. Fourier transforms take contiguous arrays with the periodic axis first,
and their input and output buffers must be separate.
"""

from math import isfinite
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.linalg import lu_factor
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spilu, splu


class LinearResult(NamedTuple):
    converged: bool
    iterations: int
    residual_norm: float
    tolerance: float
    reason: str


class GMRESWorkspace(NamedTuple):
    basis: np.ndarray
    preconditioned: np.ndarray
    hessenberg: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray
    projected: np.ndarray
    coefficients: np.ndarray
    residual: np.ndarray
    product: np.ndarray

    @classmethod
    def allocate(cls, size, restart=40, *, basis_dtype=float):
        """Allocate an Arnoldi basis for restart directions."""
        return cls(
            np.empty((restart + 1, size), dtype=basis_dtype),
            np.empty(size),
            np.empty((restart + 1, restart)),
            np.empty(restart),
            np.empty(restart),
            np.empty(restart + 1),
            np.empty(restart),
            np.empty(size),
            np.empty(size),
        )


class CGWorkspace(NamedTuple):
    residual: np.ndarray
    preconditioned: np.ndarray
    direction: np.ndarray
    product: np.ndarray

    @classmethod
    def allocate(cls, size):
        """Allocate vectors for conjugate gradients."""
        return cls(*(np.empty(size) for _ in range(4)))


class SparseLU(NamedTuple):
    lower_data: np.ndarray
    lower_indices: np.ndarray
    lower_indptr: np.ndarray
    upper_data: np.ndarray
    upper_indices: np.ndarray
    upper_indptr: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    real_scratch: np.ndarray
    complex_scratch: np.ndarray

    @classmethod
    def from_matrix(cls, matrix, *, initial_fill=None, **options):
        """Factor a sparse matrix with SuperLU and retain the permutations for later solves.

        The initial_fill argument bounds the initial storage estimate as a multiple of the
        number of nonzeros, and other options pass through to SuperLU.
        """
        matrix = csc_matrix(matrix)
        if initial_fill is None:
            if 30 * matrix.nnz > np.iinfo(np.int32).max:
                raise MemoryError(
                    f"SuperLU estimates {30 * matrix.nnz:,} workspace entries for "
                    f"{matrix.nnz:,} nonzeros. The 32-bit limit is {np.iinfo(np.int32).max:,}."
                )
            return cls.from_factor(splu(matrix, **options))
        # SuperLU's 30*nnz reserve can overflow, so start NODROP from a smaller reserve
        if not 1 <= initial_fill or initial_fill * matrix.nnz > np.iinfo(np.int32).max:
            raise ValueError("The initial LU workspace must fit signed 32-bit indexing")
        settings = dict(options.pop("options", {}))
        settings.update(ILU_DropRule=0, ILU_DropTol=0, ILU_FillTol=0)
        pivot = options.pop("diag_pivot_thresh", 1)
        factor = spilu(
            matrix,
            drop_tol=0,
            fill_factor=initial_fill,
            drop_rule=0,
            diag_pivot_thresh=pivot,
            options=settings,
            **options,
        )
        return cls.from_factor(factor)

    @classmethod
    def from_factor(cls, factor):
        """Store a SuperLU factorization for repeated solves."""
        lower, upper = factor.L.tocsr(), factor.U.tocsr()
        lower.sort_indices()
        upper.sort_indices()
        size = len(factor.perm_r)
        return cls(
            lower.data,
            lower.indices,
            lower.indptr,
            upper.data,
            upper.indices,
            upper.indptr,
            np.argsort(factor.perm_r),
            np.argsort(factor.perm_c),
            np.empty(size),
            np.empty(size, complex),
        )

    def solve_into(self, rhs, out):
        """Apply the saved row and column permutations around the solve."""
        scratch = (
            self.complex_scratch
            if np.iscomplexobj(rhs) or np.iscomplexobj(self.lower_data)
            else self.real_scratch
        )
        _sparse_solve(self, rhs, out, scratch)
        return out


class DenseLU(NamedTuple):
    factors: np.ndarray
    pivots: np.ndarray
    real_scratch: np.ndarray
    complex_scratch: np.ndarray

    @classmethod
    def from_matrix(cls, matrix):
        """Factor a dense matrix for repeated solves."""
        factors, pivots = lu_factor(matrix)
        return cls(factors, pivots, np.empty(len(matrix)), np.empty(len(matrix), complex))

    def solve_into(self, rhs, out):
        """Solve with the saved dense factors."""
        scratch = (
            self.complex_scratch
            if np.iscomplexobj(rhs) or np.iscomplexobj(self.factors)
            else self.real_scratch
        )
        _dense_solve(self.factors, self.pivots, rhs, out, scratch)
        return out


class RealFourier(NamedTuple):
    forward: np.ndarray
    inverse: np.ndarray
    fft: object = None

    @classmethod
    def allocate(cls, points):
        """Pack an odd grid as mean, cosine one, sine one and so on."""
        if points < 3 or points % 2 != 1:
            raise ValueError("The periodic Fourier grid needs an odd number of points")
        phase = 2 * np.pi * np.arange(points) / points
        inverse = np.empty((points, points))
        inverse[:, 0] = 1
        for mode in range(1, (points + 1) // 2):
            inverse[:, 2 * mode - 1] = np.cos(mode * phase)
            inverse[:, 2 * mode] = np.sin(mode * phase)
        forward = np.ascontiguousarray(inverse.T * (2 / points))
        forward[0] *= 0.5
        fft = None
        if points >= 65:
            from .fourier import FourierDerivatives

            candidate = FourierDerivatives(points, 1)
            if candidate.enabled:
                fft = candidate
        return cls(forward, inverse, fft)

    def forward_into(self, values, out):
        """Transform samples along the leading axis to packed real Fourier modes."""
        if self.fft is not None and not np.iscomplexobj(values):
            if self.fft.native_enabled:
                from .native_fft import NativeRealFFT

                if not hasattr(self.fft, "packed") or self.fft.packed.shape != values.shape:
                    self.fft.packed = NativeRealFFT(values.shape, 0, derivative_work=False)
                native = self.fft.packed
                native.forward_into(values, native.coefficients)
                _pack_native_fourier(
                    native.coefficients.reshape(len(native.coefficients), -1),
                    out.reshape(len(out), -1),
                    len(values),
                )
                return out
            from .fourier import forward_real

            f = self.fft
            forward_real(
                values.reshape(len(self.forward), -1),
                out.reshape(len(self.forward), -1),
                f.factors,
                f.permutation,
                f.roots,
                f.scratch,
            )
            return out
        np.matmul(
            self.forward,
            values.reshape(len(self.forward), -1),
            out=out.reshape(len(self.forward), -1),
        )
        return out

    def inverse_into(self, coefficients, out):
        """Recover real samples from Fourier modes packed along the leading axis."""
        if self.fft is not None and not np.iscomplexobj(coefficients):
            if self.fft.native_enabled:
                from .native_fft import NativeRealFFT

                if not hasattr(self.fft, "packed") or self.fft.packed.shape != out.shape:
                    self.fft.packed = NativeRealFFT(out.shape, 0, derivative_work=False)
                native = self.fft.packed
                _unpack_native_fourier(
                    coefficients.reshape(len(coefficients), -1),
                    native.coefficients.reshape(len(native.coefficients), -1),
                )
                native.inverse_into(native.coefficients, out)
                return out
            from .fourier import inverse_real

            f = self.fft
            inverse_real(
                coefficients.reshape(len(self.inverse), -1),
                out.reshape(len(self.inverse), -1),
                f.factors,
                f.permutation,
                f.roots,
                f.scratch,
            )
            return out
        np.matmul(
            self.inverse,
            coefficients.reshape(len(self.inverse), -1),
            out=out.reshape(len(self.inverse), -1),
        )
        return out


@njit(cache=True)
def _pack_native_fourier(coefficients, out, points):
    for mode in range(len(coefficients)):
        for j in range(coefficients.shape[1]):
            if mode == 0:
                out[0, j] = coefficients[0, j].real / points
            else:
                out[2 * mode - 1, j] = 2 * coefficients[mode, j].real / points
                out[2 * mode, j] = -2 * coefficients[mode, j].imag / points


@njit(cache=True)
def _unpack_native_fourier(values, out):
    points = len(values)
    for mode in range(len(out)):
        for j in range(out.shape[1]):
            if mode == 0:
                out[0, j] = points * values[0, j]
            else:
                out[mode, j] = points / 2 * (values[2 * mode - 1, j] - 1j * values[2 * mode, j])


def gmres_into(
    apply_into,
    rhs,
    out,
    workspace,
    *,
    precondition_into=None,
    rtol=1e-6,
    atol=0.0,
    maxiter=200,
):
    """Update the initial guess in out with restarted, right-preconditioned GMRES.

    Here maxiter counts Arnoldi products. We use two passes of modified Gram–Schmidt and,
    before accepting a solution, check the residual of the original equation.
    """
    w = workspace
    tolerance = max(atol, rtol * _norm(rhs))
    if _all_zero(out):
        w.product.fill(0)
        np.copyto(w.residual, rhs)
        residual = _norm(w.residual)
    else:
        apply_into(out, w.product)
        residual = _difference_norm(rhs, w.product, w.residual)
    iterations = 0
    if residual <= tolerance:
        return LinearResult(True, 0, residual, tolerance, "residual tolerance")
    restart = len(w.cosine)
    while iterations < maxiter:
        _normalize(w.residual, residual, w.basis[0])
        w.hessenberg.fill(0)
        w.projected.fill(0)
        w.projected[0] = residual
        count = 0
        breakdown = False
        for column in range(min(restart, maxiter - iterations)):
            if precondition_into is None:
                np.copyto(w.preconditioned, w.basis[column])
            else:
                precondition_into(w.basis[column], w.preconditioned)
            apply_into(w.preconditioned, w.product)
            original = _norm(w.product)
            next_norm = _orthogonalize(w.product, w.basis, w.hessenberg, column)
            w.hessenberg[column + 1, column] = next_norm
            breakdown = next_norm <= 16 * np.finfo(float).eps * original
            if not breakdown:
                _normalize(w.product, next_norm, w.basis[column + 1])
            estimate = _rotate(w.hessenberg, w.cosine, w.sine, w.projected, column)
            iterations += 1
            count = column + 1
            if estimate <= tolerance or breakdown:
                break
        w.product.fill(0)
        updated = _gmres_update(
            w.hessenberg, w.projected, w.coefficients, w.basis, count, w.product
        )
        if updated:
            if precondition_into is None:
                np.add(out, w.product, out=out)
            else:
                precondition_into(w.product, w.preconditioned)
                np.add(out, w.preconditioned, out=out)
        if not updated:
            return LinearResult(False, iterations, residual, tolerance, "singular Krylov system")
        apply_into(out, w.product)
        residual = _difference_norm(rhs, w.product, w.residual)
        if residual <= tolerance:
            return LinearResult(True, iterations, residual, tolerance, "residual tolerance")
        if not isfinite(residual):
            return LinearResult(False, iterations, residual, tolerance, "nonfinite residual")
        if breakdown:
            return LinearResult(False, iterations, residual, tolerance, "Krylov breakdown")
    return LinearResult(False, iterations, residual, tolerance, "iteration limit")


def cg_into(
    apply_into,
    rhs,
    out,
    workspace,
    *,
    precondition_into=None,
    rtol=1e-6,
    atol=0.0,
    maxiter=200,
):
    """Update the initial guess in out for a real symmetric positive definite system.

    apply_into and precondition_into write the matrix product and approximate
    inverse action into their supplied buffers.
    """
    w = workspace
    tolerance = max(atol, rtol * _norm(rhs))
    apply_into(out, w.product)
    residual = _difference_norm(rhs, w.product, w.residual)
    if residual <= tolerance:
        return LinearResult(True, 0, residual, tolerance, "residual tolerance")
    if precondition_into is None:
        np.copyto(w.preconditioned, w.residual)
    else:
        precondition_into(w.residual, w.preconditioned)
    np.copyto(w.direction, w.preconditioned)
    paired = _dot(w.residual, w.preconditioned)
    for iteration in range(1, maxiter + 1):
        apply_into(w.direction, w.product)
        curvature = _dot(w.direction, w.product)
        if curvature <= 0 or paired <= 0 or not isfinite(curvature):
            apply_into(out, w.product)
            residual = _difference_norm(rhs, w.product, w.residual)
            return LinearResult(
                False, iteration - 1, residual, tolerance, "positive definite breakdown"
            )
        _cg_step(out, w.residual, w.direction, w.product, paired / curvature)
        residual = _norm(w.residual)
        replace = residual <= tolerance
        if replace:
            apply_into(out, w.product)
            residual = _difference_norm(rhs, w.product, w.residual)
            if residual <= tolerance:
                return LinearResult(True, iteration, residual, tolerance, "residual tolerance")
        if precondition_into is None:
            np.copyto(w.preconditioned, w.residual)
        else:
            precondition_into(w.residual, w.preconditioned)
        next_paired = _dot(w.residual, w.preconditioned)
        _cg_direction(w.preconditioned, w.direction, 0.0 if replace else next_paired / paired)
        paired = next_paired
    apply_into(out, w.product)
    residual = _difference_norm(rhs, w.product, w.residual)
    return LinearResult(False, maxiter, residual, tolerance, "iteration limit")


@njit(cache=True)
def _norm(values):
    total = 0.0
    for value in values:
        total += value * value
    return np.sqrt(total)


@njit(cache=True)
def _dot(left, right):
    total = 0.0
    for i in range(len(left)):
        total += left[i] * right[i]
    return total


@njit(cache=True)
def _difference_norm(left, right, out):
    total = 0.0
    for i in range(len(out)):
        out[i] = left[i] - right[i]
        total += out[i] * out[i]
    return np.sqrt(total)


@njit(cache=True)
def _normalize(values, norm, out):
    for i in range(len(out)):
        out[i] = values[i] / norm


@njit(cache=True)
def _orthogonalize(values, basis, hessenberg, column):
    # Orthogonalize again when preconditioning leaves nearly dependent directions
    for _ in range(2):
        for row in range(column + 1):
            projection = _dot(basis[row], values)
            hessenberg[row, column] += projection
            for i in range(len(values)):
                values[i] -= projection * basis[row, i]
    return _norm(values)


@njit(cache=True)
def _rotate(hessenberg, cosine, sine, projected, column):
    for row in range(column):
        a, b = hessenberg[row, column], hessenberg[row + 1, column]
        hessenberg[row, column] = cosine[row] * a + sine[row] * b
        hessenberg[row + 1, column] = -sine[row] * a + cosine[row] * b
    a, b = hessenberg[column, column], hessenberg[column + 1, column]
    norm = np.hypot(a, b)
    cosine[column] = a / norm if norm else 1.0
    sine[column] = b / norm if norm else 0.0
    hessenberg[column, column] = norm
    hessenberg[column + 1, column] = 0
    projected[column + 1] = -sine[column] * projected[column]
    projected[column] *= cosine[column]
    return abs(projected[column + 1])


@njit(cache=True)
def _gmres_update(hessenberg, projected, coefficients, basis, count, out):
    for row in range(count - 1, -1, -1):
        value = projected[row]
        for column in range(row + 1, count):
            value -= hessenberg[row, column] * coefficients[column]
        if hessenberg[row, row] == 0:
            return False
        coefficients[row] = value / hessenberg[row, row]
    for row in range(count):
        for i in range(len(out)):
            out[i] += coefficients[row] * basis[row, i]
    return True


@njit(cache=True)
def _cg_step(out, residual, direction, product, alpha):
    for i in range(len(out)):
        out[i] += alpha * direction[i]
        residual[i] -= alpha * product[i]


@njit(cache=True)
def _cg_direction(preconditioned, direction, beta):
    for i in range(len(direction)):
        direction[i] = preconditioned[i] + beta * direction[i]


@njit(cache=True)
def _sparse_solve(factor, rhs, out, scratch):
    for i in range(len(rhs)):
        scratch[i] = rhs[factor.rows[i]]
    for row in range(len(rhs)):
        value = scratch[row]
        for k in range(factor.lower_indptr[row], factor.lower_indptr[row + 1]):
            column = factor.lower_indices[k]
            if column < row:
                value -= factor.lower_data[k] * scratch[column]
        scratch[row] = value
    for row in range(len(rhs) - 1, -1, -1):
        value = scratch[row]
        diagonal = factor.upper_data[factor.upper_indptr[row]]
        for k in range(factor.upper_indptr[row], factor.upper_indptr[row + 1]):
            column = factor.upper_indices[k]
            if column == row:
                diagonal = factor.upper_data[k]
            elif column > row:
                value -= factor.upper_data[k] * scratch[column]
        scratch[row] = value / diagonal
    for i in range(len(rhs)):
        out[factor.columns[i]] = scratch[i]


@njit(cache=True)
def _dense_solve(factors, pivots, rhs, out, scratch):
    for i in range(len(rhs)):
        scratch[i] = rhs[i]
    for row in range(len(rhs)):
        pivot = pivots[row]
        scratch[row], scratch[pivot] = scratch[pivot], scratch[row]
    for row in range(len(rhs)):
        value = scratch[row]
        for column in range(row):
            value -= factors[row, column] * scratch[column]
        scratch[row] = value
    for row in range(len(rhs) - 1, -1, -1):
        value = scratch[row]
        for column in range(row + 1, len(rhs)):
            value -= factors[row, column] * scratch[column]
        scratch[row] = value / factors[row, row]
    for i in range(len(rhs)):
        out[i] = scratch[i]


@njit(cache=True)
def _all_zero(values):
    for i in range(len(values)):
        if values[i] != 0:
            return False
    return True
