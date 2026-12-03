"""Use SciPy's compiled FFT for batched transforms."""

import numpy as np
from numba import get_num_threads, njit, prange

try:
    from scipy.fft._duccfft import pyduccfft as _fft
except ImportError:
    try:
        from scipy.fft._pocketfft import pypocketfft as _fft
    except ImportError:
        _fft = None


class NativeRealFFT:
    """Reuse one Fourier workspace per operator for batched real transforms."""

    def __init__(self, shape, axis, length=1, *, derivative_work=True):
        if _fft is None:
            raise RuntimeError("This SciPy build has no supported native FFT output interface")
        self.shape, self.axis = tuple(shape), axis
        self.points = shape[axis]
        packed = list(shape)
        packed[axis] = self.points // 2 + 1
        self.coefficients = np.empty(packed, complex)
        self.work = np.empty(packed, complex) if derivative_work else None
        self.wave = 2 * np.pi / length * np.arange(packed[axis])
        self.threads = get_num_threads()

    def forward_into(self, values, out):
        """Transform real samples along the configured axis to a complex half-spectrum."""
        _fft.r2c(values, (self.axis,), True, 0, out, self.threads)

    def inverse_into(self, values, out):
        """Recover real samples along the configured axis from a complex half-spectrum."""
        _fft.c2r(values, (self.axis,), self.points, False, 2, out, self.threads)

    def differentiate_into(self, values, first, second=None):
        """Take the first periodic derivative and fill the second if requested."""
        self.forward_into(values, self.coefficients)
        _spectral_derivative(self.coefficients, self.wave, 1, self.work)
        self.inverse_into(self.work, first)
        if second is not None:
            _spectral_derivative(self.coefficients, self.wave, 2, self.work)
            self.inverse_into(self.work, second)


@njit(cache=True, parallel=True)
def _spectral_derivative(values, wave, order, out):
    nr, nk, ny = values.shape
    for ir in prange(nr):
        for k in range(nk):
            multiplier = 1j * wave[k] if order == 1 else complex(-(wave[k] ** 2))
            for iy in range(ny):
                out[ir, k, iy] = multiplier * values[ir, k, iy]
