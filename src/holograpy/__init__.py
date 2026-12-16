"""Equilibrium backgrounds and horizon transport in periodic Einstein–Maxwell channels."""

from ._cache import KERNEL_SOURCE_DIGEST
from .background import Background, load_background, solve_background
from .geometry import Channel, Mesh, Wall
from .planar import neutral_profile, planar_response
from .spectral.parameters import Parameters
from .spectral.reference import RNReference
from .transport import (
    ChargedBoundaryResult,
    HorizonResponse,
    charged_current,
    driven_current,
    fixed_current,
    horizon_transport,
    neutral_current,
)

__version__ = "0.2.0"
__all__ = [
    "Background",
    "Channel",
    "ChargedBoundaryResult",
    "HorizonResponse",
    "Mesh",
    "Parameters",
    "RNReference",
    "Wall",
    "charged_current",
    "driven_current",
    "fixed_current",
    "horizon_transport",
    "load_background",
    "neutral_current",
    "neutral_profile",
    "planar_response",
    "solve_background",
    # The Numba cache and benchmark results share this SHA-256 hash of the package source.
    "KERNEL_SOURCE_DIGEST",
]
