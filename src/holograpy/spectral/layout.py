"""Ordering of the modal fields and their collocation derivatives.

The first axis of ``modal_fields_v1`` is shared by coefficients and equation
rows. Under transverse reflection only F and B change sign. Both radial
shifts U and F have units of length, so their matching rows divide by zh.

The derivative panel starts with the value, followed by the gradient, pure
second derivatives and mixed derivatives. The planar RN symbol needs only
the entries preceding the first mixed derivative.
"""

from typing import NamedTuple

import numpy as np

FIELD_NAMES = ("theta", "log_Z", "log_X", "log_Y", "U", "F", "B", "log_V")
FIELD_COUNT = len(FIELD_NAMES)
THETA, LOG_Z, LOG_X, LOG_Y, U, F, B, LOG_V = range(FIELD_COUNT)
METRIC_COUNT = LOG_V
REFLECTION_ODD_FIELDS = (F, B)
RADIAL_SHIFTS = (U, F)
JUNCTION_ROWS = (THETA, LOG_Z, LOG_X, U)

COMPLEX_STEP = 1e-30
INVERSE_STEP = 1e30


class ScalarDerivatives3D(NamedTuple):
    """First and second derivatives of a scalar on (r,x,y)."""

    dr: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    drr: np.ndarray
    dxx: np.ndarray
    dyy: np.ndarray
    drx: np.ndarray
    dry: np.ndarray
    dxy: np.ndarray

    @classmethod
    def workspace(cls, shape, dtype=float):
        """Allocate nine independent derivative arrays of the specified shape and type."""
        return cls(*(np.empty(shape, dtype=dtype) for _ in cls._fields))


PANEL_COMPONENTS = ("value", *ScalarDerivatives3D._fields)
COMPONENT_COUNT = len(PANEL_COMPONENTS)
VALUE, DR, DX, DY, DRR, DXX, DYY, DRX, DRY, DXY = range(COMPONENT_COUNT)
RN_PROBES_PER_FIELD = DRX
