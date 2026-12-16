"""Periodic walls in physical transverse coordinates."""

from dataclasses import dataclass
from itertools import zip_longest
from math import isfinite

from .spectral.grid import make_grid


@dataclass(frozen=True)
class Wall:
    """Mean position and Fourier displacements in units of length, starting at mode one."""

    mean: float
    cosines: tuple[float, ...] = ()
    sines: tuple[float, ...] = ()

    def __post_init__(self):
        """Freeze the Fourier coefficients and check that the wall is finite.

        :raises ValueError: If any position or amplitude is nonfinite.
        """
        for name in ("cosines", "sines"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not all(map(isfinite, (self.mean, *self.cosines, *self.sines))):
            raise ValueError("Wall positions and Fourier coefficients must be finite")


@dataclass(frozen=True)
class Channel:
    """Periodic strip, with transverse positions measured from the mean centerline."""

    length: float
    lower: Wall
    upper: Wall

    def __post_init__(self):
        """Check the period, mean width and choice of transverse origin.

        :raises ValueError: If the period or mean width is invalid, or the walls are off center.
        """
        if not isfinite(self.length) or self.length <= 0 or self.width <= 0:
            raise ValueError("The channel needs a positive period and mean width")
        if self.lower.mean != -self.upper.mean:
            raise ValueError("Measure both wall positions from the mean centerline")

    @property
    def width(self):
        """Measure the mean wall separation.

        :returns: Difference between the two mean wall positions.
        """
        return self.upper.mean - self.lower.mean

    @classmethod
    def mirrored(cls, length, upper):
        """Reflect the upper wall across the transverse origin.

        :param length: Longitudinal period.
        :param upper: Upper wall in physical coordinates.
        :returns: Channel symmetric about the centerline.
        """
        lower = Wall(-upper.mean, tuple(-a for a in upper.cosines), tuple(-a for a in upper.sines))
        return cls(length, lower, upper)


@dataclass(frozen=True)
class Mesh:
    """Polynomial orders and patch boundaries on the full strip, plus Fourier point count."""

    radial_orders: tuple = (8, 6, 6)
    radial_breaks: tuple = (0, 0.9, 0.99, 1)
    transverse_orders: tuple = (6, 7, 7, 6)
    transverse_breaks: tuple = (-1, -0.93, 0, 0.93, 1)
    nx: int = 13
    half: bool | None = None

    @classmethod
    def near_wall(cls, channel: Channel, *, order: int, nx: int, T: float | None = None):
        """Resolve both walls and the radial boundary at the given polynomial order.

        Wall distances are physical lengths on the mean strip. Given the temperature, the mesh
        also adds patches on the thermal length scale in wide channels.

        :param channel: Geometry setting the mean wall separation.
        :param order: Base polynomial order, increased by eight on the first radial patch.
        :param nx: Odd number of longitudinal points.
        :param T: Optional positive temperature for thermal refinement.
        :returns: Mesh refined near the branes and the AdS boundary.
        :raises ValueError: If a supplied temperature is nonpositive or nonfinite.
        """
        width = channel.width
        distances = [d for d in (0, 0.000075, 0.00075, 0.0075, 0.075, 0.65, 2) if d < width / 2]
        if T is not None:
            if not isfinite(T) or T <= 0:
                raise ValueError("Thermal refinement requires a finite positive temperature")
            distances.extend(d for d in (0.7 / T, 1.6 / T) if 2.6 < d < 0.4 * width)
        upper = tuple(1 - 2 * d / width for d in reversed(distances))
        breaks = tuple(-y for y in reversed(upper)) + (0.0,) + upper
        return cls(
            radial_orders=(order + 8,) + (order,) * 4,
            radial_breaks=(0, 0.9, 0.99, 0.999, 0.9999, 1),
            transverse_orders=(order,) * (len(breaks) - 1),
            transverse_breaks=breaks,
            nx=nx,
        )

    def grid(self, channel):
        """Convert the two wall profiles into width and centerline modes.

        :param channel: Periodic channel whose walls define the map.
        :returns: Modal equilibrium grid, using reflection when the mesh and geometry permit it.
        :raises ValueError: If the requested grid is incompatible with the channel.
        """
        # The wall difference sets the width and their average sets the centerline
        modes = {}
        for name in ("cosines", "sines"):
            pairs = tuple(
                zip_longest(
                    getattr(channel.upper, name), getattr(channel.lower, name), fillvalue=0.0
                )
            )
            modes["width_" + name] = tuple((hi - lo) / channel.width for hi, lo in pairs)
            center = tuple((hi + lo) / 2 for hi, lo in pairs)
            modes["center_" + name] = center if any(center) else ()
        mirrored = not (modes["center_cosines"] or modes["center_sines"])
        return make_grid(
            self.radial_orders,
            self.radial_breaks,
            self.transverse_orders,
            self.transverse_breaks,
            self.nx,
            width=channel.width,
            length=channel.length,
            half=bool(mirrored) if self.half is None else self.half,
            warp_roughness=True,
            **modes,
        )
