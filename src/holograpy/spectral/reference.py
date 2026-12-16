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
        """Solve T = (3 - Q²)/(4π z_h) for the horizon depth at fixed chemical potential.

        :param parameters: Physical sources and couplings.
        :returns: Reference solution with its depth and squared charge.
        """
        p = parameters
        charge_scale = p.mu**2 * p.kappa2 / (2 * p.gF2 * p.L**2)
        # This root stays well conditioned at mu=0
        zh = 6 / (4 * pi * p.T + sqrt((4 * pi * p.T) ** 2 + 12 * charge_scale))
        return cls(zh=zh, Q2=charge_scale * zh**2, mu=p.mu)

    def z(self, r):
        """Map the physical radius to the AdS depth.

        :param r: Physical radial coordinate, from zero at the horizon to one at the boundary.
        :returns: Depth measured from the AdS boundary.
        """
        return self.zh * (1 - r**2)

    def fhat(self, r):
        """Evaluate the regular part of the blackening factor at any radius.

        :param r: Physical radial coordinate, from zero at the horizon to one at the boundary.
        :returns: Regular factor multiplying the squared radius.
        """
        s = 1 - r**2
        return 1 + s * (1 + s * (1 - self.Q2 * s))

    def blackening(self, r):
        """Evaluate the blackening factor including its horizon zero.

        :param r: Physical radial coordinate, from zero at the horizon to one at the boundary.
        :returns: Dimensionless f, which approaches one at the AdS boundary.
        """
        return r**2 * self.fhat(r)

    def potential(self, r):
        """Evaluate the potential in the gauge where it vanishes at the horizon.

        :param r: Physical radial coordinate, from zero at the horizon to one at the boundary.
        :returns: Potential A_t = mu r², equal to the chemical potential at the boundary.
        """
        return self.mu * r**2


class BackgroundData(NamedTuple):
    """Geometry and physical scales shared by transport, checkpoints and audits."""

    grid: DomainGrid
    parameters: Parameters
    reference: RNReference
