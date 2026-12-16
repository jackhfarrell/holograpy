"""Equilibrium in (r, x, y) and transport in (rho, x, y), with rho = r².

The horizon is r=0 and the AdS boundary is r=1. The wall map gives the physical
position Y=center(x)+h(x)*y for -width/2 <= y <= width/2.
"""

from dataclasses import dataclass

import numpy as np

from .chebyshev import ChebyshevAxis, lobatto, modal_axis
from .fourier import differentiate
from .layout import ScalarDerivatives3D


@dataclass
class PeriodicGrid:
    """Nodal transport grid, including the horizon and AdS boundary.

    :ivar rho: Squared radius, increasing from zero to one.
    :ivar D_rho: Derivative with respect to rho acting on nodal values.
    :ivar integration_weights: Quadrature weights for the computational width.
    """

    rho: np.ndarray
    x: np.ndarray
    y: np.ndarray
    D_rho: np.ndarray
    Dx: np.ndarray
    Dy: np.ndarray
    length: float
    width: float
    integration_weights: np.ndarray
    logical_y: np.ndarray
    h: np.ndarray
    dh: np.ndarray
    center: np.ndarray
    dcenter: np.ndarray

    @classmethod
    def periodic(cls, radial_intervals, longitudinal_points, transverse_intervals, length, width):
        """Build the Lobatto grid for transport, including the horizon and both walls.

        :param radial_intervals: Number of Lobatto intervals in squared radius.
        :param longitudinal_points: Odd number of longitudinal grid points.
        :param transverse_intervals: Number of intervals across the full channel.
        :param length: Longitudinal period.
        :param width: Mean channel width.
        :returns: Nodal grid with the undeformed channel map.
        :raises ValueError: If the periodic resolution or strip dimensions are invalid.
        """
        x, Dx = _fourier_axis(longitudinal_points, length, width)
        rho, D_rho = lobatto(radial_intervals, 0.0, 1.0)
        y, Dy = lobatto(transverse_intervals, -width / 2, width / 2)
        return cls(
            rho,
            x,
            y,
            D_rho,
            Dx,
            Dy,
            length,
            width,
            _transverse_weights(y),
            2 * y / width,
            np.ones_like(x),
            np.zeros_like(x),
            np.zeros_like(x),
            np.zeros_like(x),
        )


def _fourier_axis(point_count, length, width):
    """Return centered periodic nodes and their dense Fourier derivative matrix."""
    if point_count % 2 != 1 or point_count < 3:
        raise ValueError("longitudinal_points must be odd and at least 3")
    if length <= 0 or width <= 0:
        raise ValueError("length and width must be positive")
    x = length * (np.arange(point_count) - point_count // 2) / point_count
    offset = np.arange(point_count)[:, None] - np.arange(point_count)[None, :]
    phase = np.pi * offset / point_count
    np.fill_diagonal(phase, 1)
    sign = np.where(offset % 2 == 0, 1.0, -1.0)
    Dx = (np.pi / length) * sign / np.sin(phase)
    np.fill_diagonal(Dx, 0)
    return x, Dx


def _transverse_weights(nodes):
    """Return weights integrating the Chebyshev interpolant over the transverse patch."""
    count = len(nodes)
    width = nodes[-1] - nodes[0]
    scaled = 2 * (nodes - nodes[0]) / width - 1
    angles = np.arccos(np.clip(scaled, -1, 1))
    orders = np.arange(count)
    basis = np.cos(orders[:, None] * angles[None, :])
    moments = np.zeros(count)
    moments[0::2] = width / (1 - orders[0::2] ** 2)
    return np.linalg.solve(basis, moments)


@dataclass
class DomainGrid:
    """Modal equilibrium on the solved strip, retaining the full mesh for checkpoints."""

    radial: ChebyshevAxis
    transverse: ChebyshevAxis
    transverse_orders: tuple
    transverse_breaks: tuple
    x: np.ndarray
    Dx: np.ndarray
    length: float
    width: float
    half: bool
    h: np.ndarray
    dh: np.ndarray
    center: np.ndarray
    dcenter: np.ndarray
    width_cosines: tuple
    width_sines: tuple
    center_cosines: tuple
    center_sines: tuple
    warp_roughness: bool
    wave: np.ndarray | None

    @property
    def r(self):
        """Physical radius at the collocation points, excluding the horizon."""
        return self.radial.nodes

    @property
    def D_r(self):
        """Map radial coefficients to first derivatives with respect to r."""
        return self.radial.D

    @property
    def D_rr(self):
        """Map radial coefficients to second derivatives with respect to r."""
        return self.radial.DD

    @property
    def y(self):
        """Return the transverse nodes on the solved part of the strip."""
        return self.transverse.nodes

    def evaluate(self, values):
        """Evaluate modal coefficients at the nodes.

        :param values: Modal coefficients of one scalar field.
        :returns: Field values in (r, x, y) order.
        """
        temporary = self.radial.V @ values.reshape(len(self.r), -1)
        return temporary.reshape(values.shape) @ self.transverse.V.T

    def differentiate(self, values):
        """Differentiate one scalar field in the modal basis.

        :param values: Modal coefficients of one scalar field.
        :returns: First and second derivatives in the physical coordinates.
        """
        return self.differentiate_into(
            values, ScalarDerivatives3D.workspace(values.shape, np.result_type(values, float))
        )

    def differentiate_into(self, values, out, *, scratch=None, nodal=None, patch=None):
        """Evaluate a patch field and its derivatives, using scratch for the modal contractions.

        :param values: Modal coefficients for the requested radial extent.
        :param out: Buffers for the nine derivatives.
        :param scratch: Optional work array with the same shape as the field.
        :param nodal: Optional destination for the undifferentiated field.
        :param patch: Radial slice corresponding to the supplied coefficients, or the full grid if
            omitted.
        :returns: The supplied derivative buffers filled at the collocation nodes.
        """
        if scratch is None:
            scratch = np.empty_like(values)
        if nodal is None:
            nodal = np.empty_like(values)
        radial_values, radial_first, radial_second = self.radial.V, self.D_r, self.D_rr
        transverse_values, transverse_first, transverse_second = (
            self.transverse.V,
            self.transverse.D,
            self.transverse.DD,
        )
        longitudinal_first = self.Dx
        if patch is not None:
            radial_values, radial_first, radial_second = (
                radial_values[patch, patch],
                radial_first[patch, patch],
                radial_second[patch, patch],
            )
        columns = values.reshape(len(values), -1)
        work = scratch.reshape(len(values), -1)
        np.matmul(radial_values, columns, out=work)
        np.matmul(scratch, transverse_values.T, out=nodal)
        np.matmul(scratch, transverse_first.T, out=out.dy)
        np.matmul(scratch, transverse_second.T, out=out.dyy)
        np.matmul(radial_first, columns, out=work)
        np.matmul(scratch, transverse_values.T, out=out.dr)
        np.matmul(scratch, transverse_first.T, out=out.dry)
        np.matmul(radial_second, columns, out=work)
        np.matmul(scratch, transverse_values.T, out=out.drr)
        if self.wave is not None:
            differentiate(nodal, self.wave, out.dx, out.dxx)
            differentiate(out.dr, self.wave, out.drx)
            differentiate(out.dy, self.wave, out.dxy)
        else:
            np.matmul(longitudinal_first, nodal, out=out.dx)
            np.matmul(longitudinal_first, out.dx, out=out.dxx)
            np.matmul(longitudinal_first, out.dr, out=out.drx)
            np.matmul(longitudinal_first, out.dy, out=out.dxy)
        return out

    def horizon_values(self, values, axis=0):
        """Evaluate the radial trace at the horizon and the transverse modes at their nodes.

        :param values: Modal coefficients with transverse modes on the final axis.
        :param axis: Axis carrying the radial modes.
        :returns: Horizon trace evaluated at the transverse nodes.
        """
        weights = np.zeros(len(self.r))
        count = self.radial.patches[0].stop
        weights[:count] = (-1.0) ** np.arange(count)
        trace = np.tensordot(weights, values, axes=(0, axis))
        return trace @ self.transverse.V.T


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
    """Build a piecewise Chebyshev grid in squared radius and normalized transverse position.

    :param radial_orders: Polynomial orders of the radial patches.
    :param radial_breaks: Patch boundaries in squared radius.
    :param transverse_orders: Polynomial orders across the full strip.
    :param transverse_breaks: Patch boundaries in the normalized transverse coordinate.
    :param nx: Odd number of longitudinal grid points.
    :param length: Longitudinal period.
    :param width: Mean channel width.
    :param half: Solve only the reflection-symmetric upper half.
    :param width_cosines: Cosine amplitudes of the fractional width variation.
    :param width_sines: Sine amplitudes of the fractional width variation.
    :param warp_roughness: Extend the wall deformation into the bulk with radial decay.
    :param center_cosines: Cosine displacements of the centerline.
    :param center_sines: Sine displacements of the centerline.
    :returns: Equilibrium grid with patch operators and the projected wall map.
    :raises ValueError: If the geometry, sampling or reflection constraints are inconsistent.
    """
    if (center_cosines or center_sines) and half:
        raise ValueError("A moving centerline requires the full transverse strip")
    if (center_cosines or center_sines) and not warp_roughness:
        raise ValueError("Centerline modes require the affine warped reference")
    orders, breaks = tuple(transverse_orders), tuple(transverse_breaks)
    if half:
        middle = len(orders) // 2
        if abs(breaks[middle]) > 1e-14:
            raise ValueError("Reflection needs a patch boundary at the center")
        orders, breaks = orders[middle:], breaks[middle:]
    radial = modal_axis(radial_orders, radial_breaks)
    transverse = modal_axis(orders, breaks, width=width)
    x, Dx = _fourier_axis(nx, length, width)
    width_cosines, width_sines, center_cosines, center_sines = (
        tuple(map(float, modes))
        for modes in (width_cosines, width_sines, center_cosines, center_sines)
    )
    deformation = _wall_displacement(x, length, width_cosines, width_sines)
    center = _wall_displacement(x, length, center_cosines, center_sines)
    if np.any(1 + deformation <= 0):
        raise ValueError("h(x) must return positive values on the periodic grid")
    # On short strips four dense products cost less than seven FFTs
    wave = 2 * np.pi / length * np.arange(nx // 2 + 1)[None, :, None] if nx > 257 else None
    return DomainGrid(
        radial,
        transverse,
        tuple(transverse_orders),
        tuple(transverse_breaks),
        x,
        Dx,
        length,
        width,
        half,
        1 + deformation,
        Dx @ deformation,
        center,
        Dx @ center,
        width_cosines,
        width_sines,
        center_cosines,
        center_sines,
        bool(warp_roughness),
        wave,
    )


def _wall_displacement(x, length, cosines, sines):
    """Keep the displacement separate from the unit background, even for tiny ripples."""
    phase = 2 * np.pi * np.asarray(x) / length
    profile = np.zeros_like(phase)
    for mode, coefficient in enumerate(cosines, 1):
        profile = profile + coefficient * np.cos(mode * phase)
    for mode, coefficient in enumerate(sines, 1):
        profile = profile + coefficient * np.sin(mode * phase)
    return profile


def transfer_fields(source, values, target):
    """Restrict the polynomials before splitting patches or changing the Fourier grid.

    :param source: Original equilibrium grid.
    :param values: Modal fields in checkpoint order.
    :param target: New grid with compatible patch boundaries.
    :returns: Contiguous modal fields on the target grid.
    """
    from .fourier import projection
    from .restriction import restrict

    transferred = restrict(source, target, values)
    projector = projection(
        target.x, source.x, source.length, min(len(source.x), len(target.x)) // 2
    )
    return np.ascontiguousarray(projector @ transferred)
