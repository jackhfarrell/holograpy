"""Periodic channel grid in (r,x,y).

The horizon is r=0 and the AdS boundary is r=1. Logical y ranges from -width/2 to width/2 in
the ungraded strip, and the wall map gives the physical position Y=center(x)+h(x)*y, while
cubic grading puts more points near the walls.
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
    wall_grading: float

    @classmethod
    def periodic(
        cls,
        radial_intervals,
        longitudinal_points,
        transverse_intervals,
        length,
        width,
        h=None,
        wall_grading=0.0,
        radial_sampling="lobatto",
    ):
        """Build a periodic Fourier grid in x with mapped Chebyshev points across the strip.

        The width is the full reference width, and the optional h(x) is a positive width
        factor for curved walls. Setting wall_grading clusters points near the walls.
        The Lobatto grid includes the horizon. The even-radau grid extrapolates to it from
        nodes in r².
        """
        if longitudinal_points % 2 != 1 or longitudinal_points < 3:
            raise ValueError("longitudinal_points must be odd and at least 3")
        if length <= 0 or width <= 0:
            raise ValueError("length and width must be positive")
        if not 0 <= wall_grading < 0.5:
            raise ValueError("wall_grading must lie in [0, 0.5)")
        base = ChannelGrid.chebyshev(radial_intervals, transverse_intervals, width)
        if radial_sampling == "lobatto":
            r, Dr = base.r, base.Dr
            Drr = Dr @ Dr
            interior = slice(1, -1)
            horizon_weights = np.zeros(len(r))
            horizon_weights[0] = 1
        elif radial_sampling == "even-radau":
            count = radial_intervals + 1
            angles = 2 * np.pi * np.arange(count - 1, -1, -1) / (2 * count - 1)
            rho = (1 + np.cos(angles)) / 2
            rho[-1] = 1
            Drho, barycentric = _radau_derivative(rho)
            r = np.sqrt(rho)
            Dr = 2 * r[:, None] * Drho
            Drr = 2 * Drho + 4 * rho[:, None] * (Drho @ Drho)
            interior = slice(None, -1)
            horizon_weights = barycentric / -rho
            horizon_weights /= np.sum(horizon_weights)
        else:
            raise ValueError("radial_sampling must be 'lobatto' or 'even-radau'")
        eta = 2 * base.y / width
        grading = float(wall_grading)
        y = width / 2 * ((1 + grading) * eta - grading * eta**3)
        jacobian = 1 + grading - 3 * grading * eta**2
        jacobian_first = -12 * grading * eta / width
        Dy = base.Dy / jacobian[:, None]
        Dyy = (base.Dy @ base.Dy) / jacobian[:, None] ** 2
        Dyy -= (jacobian_first / jacobian**3)[:, None] * base.Dy
        integration_weights = _transverse_weights(base.y, grading)
        n = longitudinal_points
        x = length * (np.arange(n) - n // 2) / n
        offset = np.arange(n)[:, None] - np.arange(n)[None, :]
        phase = np.pi * offset / n
        np.fill_diagonal(phase, 1)
        sign = np.where(offset % 2 == 0, 1.0, -1.0)
        Dx = (np.pi / length) * sign / np.sin(phase)
        np.fill_diagonal(Dx, 0)
        if h is None:
            profile = np.ones_like(x)
        else:
            profile = np.asarray(h(x), dtype=float)
        if profile.shape != x.shape or np.any(profile <= 0):
            raise ValueError("h(x) must return positive values on the periodic grid")
        return cls(
            r,
            x,
            y,
            Dr,
            Drr,
            Dx,
            Dy,
            Dyy,
            profile,
            Dx @ profile,
            length,
            width,
            integration_weights,
            radial_sampling,
            interior,
            horizon_weights,
            eta,
            grading,
        )

    def differentiate(self, values):
        """Differentiate one scalar sampled as (len(r),len(x),len(y))."""
        return self.differentiate_into(
            values, ScalarDerivatives3D.workspace(values.shape, np.result_type(values, float))
        )

    def differentiate_into(self, values, out, *, scratch=None, nodal=None):
        """Differentiate nodal values in (r, x, y) order and copy them to nodal if supplied."""
        Dr, Dx, Dy = self.Dr, self.Dx, self.Dy
        # Group the other axes into columns so BLAS can do the derivatives together
        columns = values.reshape(len(self.r), -1)
        np.matmul(Dr, columns, out=out.dr.reshape(len(self.r), -1))
        np.matmul(Dx, values, out=out.dx)
        np.matmul(values, Dy.T, out=out.dy)
        np.matmul(self.Drr, columns, out=out.drr.reshape(len(self.r), -1))
        np.matmul(Dx, out.dx, out=out.dxx)
        np.matmul(values, self.Dyy.T, out=out.dyy)
        np.matmul(Dx, out.dr, out=out.drx)
        np.matmul(out.dr, Dy.T, out=out.dry)
        np.matmul(out.dx, Dy.T, out=out.dxy)
        if nodal is not None:
            np.copyto(nodal, values)
        return out

    def horizon_values(self, values, axis=0):
        """Evaluate the even radial interpolant at r=0 along the given axis."""
        return np.tensordot(self.horizon_weights, values, axes=(0, axis))


def _transverse_weights(nodes, wall_grading):
    """Integrate the interpolant with the transverse Jacobian."""
    count = len(nodes)
    width = nodes[-1] - nodes[0]
    scaled = 2 * (nodes - nodes[0]) / width - 1
    angles = np.arccos(np.clip(scaled, -1, 1))
    orders = np.arange(count)
    basis = np.cos(orders[:, None] * angles[None, :])
    moments = np.zeros(count)
    moments[0::2] = width / (1 - orders[0::2] ** 2)
    if wall_grading:
        # The Jacobian is 1+a-3a*eta², so use eta²=(T2+1)/2 for its exact moments
        shifted = np.zeros(count)
        shifted[0] = width / 3
        for k in range(1, count):
            km = k - 2
            kp = k + 2
            shifted[k] = (
                moments[k] / 2
                + (width / (1 - km**2) if km % 2 == 0 else 0) / 4
                + (width / (1 - kp**2) if kp % 2 == 0 else 0) / 4
            )
        moments = (1 + wall_grading) * moments - 3 * wall_grading * shifted
    return np.linalg.solve(basis, moments)


def _radau_derivative(nodes):
    """Differentiate polynomials on ascending rho nodes that exclude zero."""
    differences = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(differences, 1)
    log_weights = -np.log(np.abs(differences)).sum(axis=1)
    signs = np.sign(differences).prod(axis=1)
    weights = signs * np.exp(log_weights - np.max(log_weights))
    derivative = weights[None, :] / weights[:, None] / differences
    np.fill_diagonal(derivative, 0)
    np.fill_diagonal(derivative, -derivative.sum(axis=1))
    return derivative, weights


class DomainGrid(PeriodicGrid):
    """Keep small corner modes in the patch coefficients so nodal roundoff cannot swamp them."""

    def prepare(self):
        """Set up the real and complex contractions and interface indices."""
        m = self.channel.modal_matrices
        if m is None:
            raise ValueError("The maintained equilibrium grid uses modal domains")
        matrices = (m.Vr[1:, 1:], m.Vy, m.Dr[1:, 1:], m.Drr[1:, 1:], m.Dy, m.Dyy, self.Dx)
        self.real_matrices = tuple(np.ascontiguousarray(a) for a in matrices)
        self.complex_matrices = tuple(np.ascontiguousarray(a, dtype=complex) for a in matrices)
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
        m = self.complex_matrices if np.iscomplexobj(values) else self.real_matrices
        temporary = m[0] @ values.reshape(len(self.r), -1)
        return temporary.reshape(values.shape) @ m[1].T

    def differentiate_into(self, values, out, *, scratch=None, nodal=None):
        """Evaluate a patch field and its derivatives, using scratch for the modal contractions."""
        if scratch is None:
            scratch = np.empty_like(values)
        if nodal is None:
            nodal = np.empty_like(values)
        V, W, R, RR, Y, YY, X = (
            self.complex_matrices if np.iscomplexobj(values) else self.real_matrices
        )
        if getattr(self, "block_contractions", False):
            from .modal_contract import radial_jets, transverse_jets

            V, W, R, RR, Y, YY, X = self.real_matrices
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
        fourier = getattr(self, "fourier_derivatives", None)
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
    grid = DomainGrid.periodic(
        8,
        nx,
        8,
        length,
        width,
        radial_sampling="even-radau",
        h=lambda x: channel_height_profile(x, length, width_cosines, width_sines),
    )
    grid.r, grid.Dr, grid.Drr = channel.r[1:], channel.Dr[1:, 1:], channel.Drr[1:, 1:]
    grid.y, grid.Dy, grid.Dyy = channel.y, channel.Dy, channel.Dyy
    grid.logical_y = 2 * channel.y / width
    grid.horizon_weights = channel.horizon_weights
    grid.integration_weights = np.zeros(len(grid.y))
    for patch in channel.transverse_patches:
        grid.integration_weights[patch] = _transverse_weights(grid.y[patch], 0)
    grid.channel, grid.full_channel = channel, full_channel
    grid.half = half
    grid.prepare()
    from .modal_contract import bounds

    grid.radial_bounds = bounds(grid.channel.radial_patches, len(grid.r), offset=1)
    grid.transverse_bounds = bounds(grid.channel.transverse_patches, len(grid.y))
    grid.block_contractions = nx >= 65
    if nx >= 65:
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
