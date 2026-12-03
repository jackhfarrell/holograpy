"""Periodic derivatives with reusable mixed-radix FFT buffers.

We transform the real and imaginary parts separately, because background roundoff could
otherwise swamp the tiny imaginary direction in a complex-step product.
"""

import os

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange


class FourierDerivatives:
    def __init__(self, points, length):
        self.length = length
        self.native = {}
        self.native_enabled = os.environ.get("CHANNEL_FOURIER_BACKEND", "native") == "native"
        remaining, factors = points, []
        divisor = 2
        while remaining > 1:
            while remaining % divisor == 0:
                factors.append(divisor)
                remaining //= divisor
            divisor += 1
        self.enabled = max(factors, default=1) <= 17
        if self.native_enabled:
            from .native_fft import _fft

            self.native_enabled = _fft is not None
            self.enabled |= self.native_enabled
        self.factors = np.asarray(factors, dtype=np.int64)
        self.permutation = np.empty(points, dtype=np.int64)
        for position in range(points):
            q, size, frequency, stride = position, points, 0, 1
            for radix in factors:
                size //= radix
                digit, q = divmod(q, size)
                frequency += stride * digit
                stride *= radix
            self.permutation[position] = frequency
        self.roots = np.exp(-2j * np.pi * np.arange(points) / points)
        modes = np.arange(points)
        modes = np.where(modes <= points // 2, modes, modes - points)
        self.wave = 2 * np.pi / length * modes
        self.scratch = np.empty((get_num_threads(), 3, points), complex)

    def differentiate_into(self, values, first, second=None):
        """Take the first derivative along the periodic axis and the second if requested."""
        if self.native_enabled:
            from .native_fft import NativeRealFFT

            if values.shape not in self.native:
                self.native[values.shape] = NativeRealFFT(values.shape, 1, self.length)
            native = self.native[values.shape]
            if np.iscomplexobj(values):
                native.differentiate_into(
                    values.real, first.real, None if second is None else second.real
                )
                native.differentiate_into(
                    values.imag, first.imag, None if second is None else second.imag
                )
            else:
                native.differentiate_into(values, first, second)
            return
        arguments = (self.factors, self.permutation, self.roots, self.wave, self.scratch)
        if np.iscomplexobj(values):
            _differentiate(
                values.real,
                first.real,
                first.real if second is None else second.real,
                second is not None,
                *arguments,
            )
            _differentiate(
                values.imag,
                first.imag,
                first.imag if second is None else second.imag,
                second is not None,
                *arguments,
            )
        else:
            _differentiate(
                values, first, first if second is None else second, second is not None, *arguments
            )


@njit(cache=True)
def _transform(a, b, factors, roots, inverse):
    n, size = len(a), len(a)
    source_a = True
    for radix in factors:
        m = size // radix
        for base in range(0, n, size):
            for k in range(m):
                for ell in range(radix):
                    value = 0j
                    for j in range(radix):
                        index = (j * ell * (n // radix) + k * ell * (n // size)) % n
                        root = roots[index].conjugate() if inverse else roots[index]
                        if source_a:
                            value += a[base + k + j * m] * root
                        else:
                            value += b[base + k + j * m] * root
                    if source_a:
                        b[base + k + ell * m] = value
                    else:
                        a[base + k + ell * m] = value
        source_a = not source_a
        size = m
    return source_a


@njit(cache=True, parallel=True)
def _differentiate(values, first, second, both, factors, permutation, roots, wave, scratch):
    nr, n, ny = values.shape
    for column in prange(nr * ny):
        ir, iy = column // ny, column % ny
        a, b, coefficients = scratch[get_thread_id()]
        for x in range(n):
            a[x] = values[ir, x, iy]
        in_a = _transform(a, b, factors, roots, False)
        for k in range(n):
            coefficients[k] = a[k] if in_a else b[k]
        for derivative in range(2 if both else 1):
            for position in range(n):
                k = permutation[position]
                factor = 1j * wave[k] if derivative == 0 else complex(-(wave[k] ** 2))
                a[k] = coefficients[position] * factor
            in_a = _transform(a, b, factors, roots, True)
            for position in range(n):
                x = permutation[position]
                value = (a[position].real if in_a else b[position].real) / n
                if derivative == 0:
                    first[ir, x, iy] = value
                else:
                    second[ir, x, iy] = value


@njit(cache=True, parallel=True)
def forward_real(values, out, factors, permutation, roots, scratch):
    """Pack the mean and successive cosine/sine pairs along the leading axis."""
    n, columns = values.shape
    for column in prange(columns):
        a, b, _ = scratch[get_thread_id()]
        for k in range(n):
            a[k] = values[k, column]
        in_a = _transform(a, b, factors, roots, False)
        for position in range(n):
            k = permutation[position]
            value = a[position] if in_a else b[position]
            if k == 0:
                out[0, column] = value.real / n
            elif k <= n // 2:
                out[2 * k - 1, column] = 2 * value.real / n
                out[2 * k, column] = -2 * value.imag / n


@njit(cache=True, parallel=True)
def inverse_real(coefficients, out, factors, permutation, roots, scratch):
    """Recover real samples from the mean and cosine/sine pairs along the leading axis."""
    n, columns = coefficients.shape
    for column in prange(columns):
        a, b, _ = scratch[get_thread_id()]
        a[0] = n * coefficients[0, column]
        for k in range(1, n // 2 + 1):
            a[k] = n / 2 * (coefficients[2 * k - 1, column] - 1j * coefficients[2 * k, column])
            a[n - k] = a[k].conjugate()
        in_a = _transform(a, b, factors, roots, True)
        for position in range(n):
            value = a[position] if in_a else b[position]
            out[permutation[position], column] = value.real / n
