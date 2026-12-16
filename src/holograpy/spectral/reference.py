"""Charged reference with f=r²*fhat, regular at the horizon.

Use z=zh*(1-r²) and f=1-(1+Q2)*(z/zh)**3+Q2*(z/zh)**4.
"""

from dataclasses import dataclass
from math import pi, sqrt
from typing import NamedTuple

from .grid import DomainGrid
from .parameters import Parameters


@dataclass
class RNReference:
    """Reference brane at fixed T and mu, with horizon depth zh and squared charge Q2."""

    zh: float
    Q2: float
    mu: float

    @classmethod
    def from_parameters(cls, parameters: Parameters):
        """Fix zh using T=(3-Q2)/(4*pi*zh) at the supplied T and mu."""
        p = parameters
        charge_scale = p.mu**2 * p.kappa2 / (2 * p.gF2 * p.L**2)
        # This root stays well conditioned at mu=0
        zh = 6 / (4 * pi * p.T + sqrt((4 * pi * p.T) ** 2 + 12 * charge_scale))
        return cls(zh=zh, Q2=charge_scale * zh**2, mu=p.mu)

    def z(self, r):
        """Map r to z, with r=0 at the horizon and r=1 at the boundary."""
        return self.zh * (1 - r**2)

    def fhat(self, r):
        """Return f/r**2 in a form that is finite at the horizon."""
        s = 1 - r**2
        return 1 + s * (1 + s * (1 - self.Q2 * s))

    def blackening(self, r):
        """Return the blackening factor f."""
        return r**2 * self.fhat(r)

    def potential(self, r):
        """Return A_t=mu*r**2, zero at the horizon and mu at the boundary."""
        return self.mu * r**2


class BackgroundData(NamedTuple):
    """Geometry and physical scales shared by transport, checkpoints and audits."""

    grid: DomainGrid
    parameters: Parameters
    reference: RNReference
