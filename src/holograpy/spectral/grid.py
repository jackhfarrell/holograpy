"""Periodic channel grid in (r,x,y).

The horizon is r=0 and the AdS boundary is r=1. The wall map gives the physical
position Y=center(x)+h(x)*y for -width/2 <= y <= width/2.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from ._grid2d import ChannelGrid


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
        """Allocate buffers for all nine derivatives."""
        return cls(*(np.empty(shape, dtype=dtype) for _ in range(9)))


@dataclass
class PeriodicGrid:
    """Channel coordinates, physical derivatives and transverse weights."""

    r: np.ndarray
    x: np.ndarray
    y: np.ndarray
    Dr: np.ndarray
    Drr: np.ndarray
    Dx: np.ndarray
    Dy: np.ndarray
    Dyy: np.ndarray
    h: np.ndarray
    dh: np.ndarray
    length: float
    width: float
    integration_weights: np.ndarray
    radial_sampling: str
    interior: slice
    horizon_weights: np.ndarray
    logical_y: np.ndarray
    wall_grading: float = 0.0

    @classmethod
    def periodic(cls, radial_intervals, longitudinal_points, transverse_intervals, length, width):
        """Build the Lobatto grid for transport, including the horizon and both walls."""
        x, Dx = _fourier_axis(longitudinal_points, length, width)
        base = ChannelGrid.chebyshev(radial_intervals, transverse_intervals, width)
        horizon = np.zeros(len(base.r))
        horizon[0] = 1
        eta = 2 * base.y / width
        return cls(
            r=base.r,
            x=x,
            y=width / 2 * eta,
            Dr=base.Dr,
            Drr=base.Dr @ base.Dr,
            Dx=Dx,
            Dy=base.Dy,
            Dyy=base.Dy @ base.Dy,
            h=np.ones_like(x),
            dh=np.zeros_like(x),
            length=length,
            width=width,
            integration_weights=_transverse_weights(base.y),
            radial_sampling="lobatto",
            interior=slice(1, -1),
            horizon_weights=horizon,
            logical_y=eta,
        )


def _fourier_axis(n, length, width):
    if n % 2 != 1 or n < 3:
        raise ValueError("longitudinal_points must be odd and at least 3")
    if length <= 0 or width <= 0:
        raise ValueError("length and width must be positive")
    x = length * (np.arange(n) - n // 2) / n
    offset = np.arange(n)[:, None] - np.arange(n)[None, :]
    phase = np.pi * offset / n
    np.fill_diagonal(phase, 1)
    sign = np.where(offset % 2 == 0, 1.0, -1.0)
    Dx = (np.pi / length) * sign / np.sin(phase)
    np.fill_diagonal(Dx, 0)
    return x, Dx


def _transverse_weights(nodes):
    """Integrate the Chebyshev interpolant across one transverse patch."""
    count = len(nodes)
    width = nodes[-1] - nodes[0]
    scaled = 2 * (nodes - nodes[0]) / width - 1
    angles = np.arccos(np.clip(scaled, -1, 1))
    orders = np.arange(count)
    basis = np.cos(orders[:, None] * angles[None, :])
    moments = np.zeros(count)
    moments[0::2] = width / (1 - orders[0::2] ** 2)
    return np.linalg.solve(basis, moments)


class DomainGrid(PeriodicGrid):
    """Keep small corner modes in the patch coefficients so nodal roundoff cannot swamp them."""

    def prepare(self):
        """Set up the modal contractions and interface indices."""
        m = self.channel.modal_matrices
        if m is None:
            raise ValueError("The maintained equilibrium grid uses modal domains")
        matrices = (m.Vr[1:, 1:], m.Vy, m.Dr[1:, 1:], m.Drr[1:, 1:], m.Dy, m.Dyy, self.Dx)
        self.real_matrices = tuple(np.ascontiguousarray(a) for a in matrices)
        self.radial_interfaces = np.array(
            [
                (a.stop - 2, b.start - 1)
                for a, b in zip(self.channel.radial_patches[:-1], self.channel.radial_patches[1:])
            ],
            dtype=np.int64,
        ).reshape(-1, 2)
        self.transverse_interfaces = np.array(
            [
                (a.stop - 1, b.start)
                for a, b in zip(
                    self.channel.transverse_patches[:-1], self.channel.transverse_patches[1:]
                )
            ],
            dtype=np.int64,
        ).reshape(-1, 2)
        return self

    def evaluate(self, values):
        """Evaluate modal coefficients at the nodes."""
        m = self.real_matrices
        temporary = m[0] @ values.reshape(len(self.r), -1)
        return temporary.reshape(values.shape) @ m[1].T

    def differentiate(self, values):
        """Differentiate one scalar field in the modal basis."""
        return self.differentiate_into(
            values, ScalarDerivatives3D.workspace(values.shape, np.result_type(values, float))
        )

    def differentiate_into(self, values, out, *, scratch=None, nodal=None):
        """Evaluate a patch field and its derivatives, using scratch for the modal contractions."""
        if scratch is None:
            scratch = np.empty_like(values)
        if nodal is None:
            nodal = np.empty_like(values)
        V, W, R, RR, Y, YY, X = self.real_matrices
        if self.block_contractions:
            from .modal_contract import radial_jets, transverse_jets

            radial_jets(values, V, R, RR, self.radial_bounds, scratch, out.dx, out.dxx)
            transverse_jets(
                scratch,
                out.dx,
                out.dxx,
                W,
                Y,
                YY,
                self.transverse_bounds,
                nodal,
                out.dy,
                out.dyy,
                out.dr,
                out.dry,
                out.drr,
            )
        else:
            columns = values.reshape(len(self.r), -1)
            work = scratch.reshape(len(self.r), -1)
            np.matmul(V, columns, out=work)
            np.matmul(scratch, W.T, out=nodal)
            np.matmul(scratch, Y.T, out=out.dy)
            np.matmul(scratch, YY.T, out=out.dyy)
            np.matmul(R, columns, out=work)
            np.matmul(scratch, W.T, out=out.dr)
            np.matmul(scratch, Y.T, out=out.dry)
            np.matmul(RR, columns, out=work)
            np.matmul(scratch, W.T, out=out.drr)
        fourier = self.fourier_derivatives
        if fourier is not None and fourier.enabled:
            fourier.differentiate_into(nodal, out.dx, out.dxx)
            fourier.differentiate_into(out.dr, out.drx)
            fourier.differentiate_into(out.dy, out.dxy)
        else:
            np.matmul(X, nodal, out=out.dx)
            np.matmul(X, out.dx, out=out.dxx)
            np.matmul(X, out.dr, out=out.drx)
            np.matmul(X, out.dy, out=out.dxy)
        return out

    def horizon_values(self, values, axis=0):
        """Extrapolate patch coefficients along the radial axis to get the field at the
        horizon.
        """
        weights = np.zeros(len(self.r))
        count = self.channel.radial_patches[0].stop - 1
        weights[:count] = (-1.0) ** np.arange(count)
        trace = np.tensordot(weights, values, axes=(0, axis))
        return trace @ self.channel.modal_matrices.Vy.T


def make_grid(
    radial_orders=(12, 8, 8),
    radial_breaks=(0.0, 0.9, 0.99, 1.0),
    transverse_orders=(8, 12, 12, 8),
    transverse_breaks=(-1.0, -0.9, 0.0, 0.9, 1.0),
    nx=17,
    *,
    length=8.0,
    width=3.0,
    half=False,
    width_cosines=(),
    width_sines=(),
    warp_roughness=False,
    center_cosines=(),
    center_sines=(),
):
    """Match radial patches in rho=r² and transverse patches on [-1, 1].

    The width harmonics are fractions of the full mean width, while the center harmonics are
    displacements in units of length. A half strip requires mirror symmetry. With
    warp_roughness, the short wall modes decay into the reference geometry.
    """
    if (center_cosines or center_sines) and half:
        raise ValueError("A moving centerline requires the full transverse strip")
    if (center_cosines or center_sines) and not warp_roughness:
        raise ValueError("Centerline modes require the affine warped reference")
    channel = ChannelGrid.radial_domains(radial_orders, radial_breaks, 8, width)
    channel = channel.with_wall_domains(transverse_orders, transverse_breaks).as_modal()
    full_channel = channel
    if half:
        from ._grid2d import ModalMatrices

        middle = len(channel.transverse_patches) // 2
        if abs(channel.transverse_breaks[middle]) > 1e-14:
            raise ValueError("Reflection needs a patch boundary at the center")
        positive = channel.transverse_patches[middle:]
        start = positive[0].start
        selected = slice(start, len(channel.y))
        m = channel.modal_matrices
        channel = replace(
            channel,
            y=channel.y[selected],
            Dy=channel.Dy[selected, selected],
            Dyy=channel.Dyy[selected, selected],
            modal_matrices=ModalMatrices(
                m.Vr,
                m.Vy[selected, selected],
                m.Dr,
                m.Drr,
                m.Dy[selected, selected],
                m.Dyy[selected, selected],
                m.Ir,
                m.Iy[selected, selected],
            ),
            transverse_patches=tuple(slice(p.start - start, p.stop - start) for p in positive),
            transverse_breaks=channel.transverse_breaks[middle:],
            transverse_intervals=channel.transverse_intervals[middle:],
        )
    x, Dx = _fourier_axis(nx, length, width)
    h = channel_height_profile(x, length, width_cosines, width_sines)
    if np.any(h <= 0):
        raise ValueError("h(x) must return positive values on the periodic grid")
    weights = np.empty(len(channel.y))
    for patch in channel.transverse_patches:
        weights[patch] = _transverse_weights(channel.y[patch])
    grid = DomainGrid(
        r=channel.r[1:],
        x=x,
        y=channel.y,
        Dr=channel.Dr[1:, 1:],
        Drr=channel.Drr[1:, 1:],
        Dx=Dx,
        Dy=channel.Dy,
        Dyy=channel.Dyy,
        h=h,
        dh=Dx @ h,
        length=length,
        width=width,
        integration_weights=weights,
        radial_sampling="even-radau",
        interior=slice(None, -1),
        horizon_weights=channel.horizon_weights,
        logical_y=2 * channel.y / width,
    )
    grid.channel, grid.full_channel = channel, full_channel
    grid.half = half
    grid.prepare()
    from .modal_contract import bounds

    grid.radial_bounds = bounds(grid.channel.radial_patches, len(grid.r), offset=1)
    grid.transverse_bounds = bounds(grid.channel.transverse_patches, len(grid.y))
    grid.block_contractions = nx >= 65
    grid.fourier_derivatives = None
    if grid.block_contractions:
        from .fourier import FourierDerivatives

        grid.fourier_derivatives = FourierDerivatives(nx, length)
    grid.width_cosines = tuple(float(c) for c in width_cosines)
    grid.width_sines = tuple(float(c) for c in width_sines)
    grid.center_cosines = tuple(float(c) for c in center_cosines)
    grid.center_sines = tuple(float(c) for c in center_sines)
    grid.center = channel_height_profile(grid.x, length, center_cosines, center_sines) - 1
    grid.dcenter = grid.Dx @ grid.center
    grid.warp_roughness = bool(warp_roughness)
    return grid


def channel_height_profile(x, length, cosines=(), sines=()):
    """Return the width factor h(x) for walls at Y=±W*h(x)/2.

    The first Fourier coefficient multiplies harmonic one, and the amplitudes are fractions
    of the full reference width W.
    """
    phase = 2 * np.pi * np.asarray(x) / length
    profile = np.ones_like(phase)
    for mode, coefficient in enumerate(cosines, 1):
        profile = profile + coefficient * np.cos(mode * phase)
    for mode, coefficient in enumerate(sines, 1):
        profile = profile + coefficient * np.sin(mode * phase)
    return profile


def transfer_fields(source, values, target):
    """Restrict the polynomials before splitting patches or changing the Fourier grid."""
    from ._periodic import _periodic_projection
    from .restriction import restrict

    transferred = restrict(source.channel, target.channel, values)
    if transferred is None:
        raise ValueError("Refinement must keep each new patch inside one old patch")
    projector = _periodic_projection(
        target.x, source.x, source.length, min(len(source.x), len(target.x)) // 2
    )
    return np.ascontiguousarray(np.einsum("jx,arxy->arjy", projector, transferred))
