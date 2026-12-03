"""Interpolate the Fourier modes the periodic grid resolves."""

import numpy as np


def _periodic_projection(target, source, length, maximum_mode):
    modes = np.arange(1, maximum_mode + 1)
    phases = 2 * np.pi / length * (target[:, None, None] - source[None, :, None]) * modes
    return (1 + 2 * np.cos(phases).sum(axis=2)) / len(source)
