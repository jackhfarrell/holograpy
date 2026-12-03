"""Chebyshev fields on (r,y) with y between -W/2 and W/2.

The radial coordinate runs from the horizon at 0 to the boundary at 1, and even radial grids
use polynomials in rho=r², from which they read the horizon value.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np


class ModalMatrices(NamedTuple):
    """Evaluation, derivatives and projection for Chebyshev coefficients."""

    Vr: np.ndarray
    Vy: np.ndarray
    Dr: np.ndarray
    Drr: np.ndarray
    Dy: np.ndarray
    Dyy: np.ndarray
    Ir: np.ndarray
    Iy: np.ndarray


@dataclass
class ChannelGrid:
    """Grid coordinates and derivative matrices for nodal or modal fields.

    Dr and Dy are matrices, while lowercase dr and dy denote their results. Matched domains
    keep a value on each side of an interface.
    """

    r: np.ndarray
    y: np.ndarray
    Dr: np.ndarray
    Dy: np.ndarray
    Dyy: np.ndarray | None = None
    wall_grading: float = 0.0
    Drr: np.ndarray | None = None
    horizon_weights: np.ndarray | None = None
    radial_patches: tuple[slice, ...] = ()
    radial_breaks: tuple[float, ...] = ()
    radial_intervals: tuple[int, ...] = ()
    transverse_patches: tuple[slice, ...] = ()
    transverse_breaks: tuple[float, ...] = ()
    transverse_intervals: tuple[int, ...] = ()
    modal_matrices: ModalMatrices | None = None

    @classmethod
    def chebyshev(cls, radial_intervals, channel_intervals, width, *, wall_grading=0.0):
        """Use Chebyshev points including both ends, with one more point than intervals.

        The map y=(W/2)*[(1+b)*eta-b*eta³] clusters points at the walls for 0<=b<1/2.
        """
        width = float(width)
        axes = []
        for intervals, lower, upper in (
            (radial_intervals, 0.0, 1.0),
            (channel_intervals, -width / 2.0, width / 2.0),
        ):
            indices = np.arange(intervals + 1)
            nodes = lower + (upper - lower) * (1 - np.cos(np.pi * indices / intervals)) / 2
            nodes[0], nodes[-1] = lower, upper
            weights = np.where(indices % 2 == 0, 1.0, -1.0)
            weights[[0, -1]] *= 0.5

            differences = nodes[:, None] - nodes[None, :]
            np.fill_diagonal(differences, 1.0)
            derivative = weights[None, :] / weights[:, None] / differences
            # Choose the diagonal so the derivative of a constant is zero to roundoff
            np.fill_diagonal(derivative, 0.0)
            np.fill_diagonal(derivative, -derivative.sum(axis=1))
            axes.append((nodes, derivative))

        (r, Dr), (y, Dy) = axes
        if wall_grading == 0:
            return cls(r, y, Dr, Dy)
        eta = 2 * y / width
        jacobian = 1 + wall_grading - 3 * wall_grading * eta**2
        jacobian_first = -12 * wall_grading * eta / width
        # Differentiating the map analytically avoids interpolating 1/J between derivatives
        Dyy = (Dy @ Dy) / jacobian[:, None] ** 2
        Dyy -= (jacobian_first / jacobian**3)[:, None] * Dy
        y = width / 2 * ((1 + wall_grading) * eta - wall_grading * eta**3)
        return cls(r, y, Dr, Dy / jacobian[:, None], Dyy, float(wall_grading))

    @classmethod
    def even_radau(cls, radial_intervals, channel_intervals, width, *, wall_grading=0.0):
        """Use polynomials in rho=r² with the horizon value stored separately.

        The bulk grid includes the boundary and omits r=0, so we extrapolate the horizon
        value from the polynomial, which already has zero radial derivative there.
        """
        grid = cls.chebyshev(radial_intervals, channel_intervals, width, wall_grading=wall_grading)
        count = radial_intervals
        angles = 2 * np.pi * np.arange(count - 1, -1, -1) / (2 * count - 1)
        rho = (1 + np.cos(angles)) / 2
        rho[-1] = 1
        differences = rho[:, None] - rho[None, :]
        np.fill_diagonal(differences, 1)
        log_weights = -np.log(abs(differences)).sum(axis=1)
        weights = np.sign(differences).prod(axis=1) * np.exp(log_weights - max(log_weights))
        Drho = weights[None, :] / weights[:, None] / differences
        np.fill_diagonal(Drho, 0)
        np.fill_diagonal(Drho, -Drho.sum(axis=1))
        horizon = weights / -rho
        horizon /= horizon.sum()
        grid.r = np.r_[0, np.sqrt(rho)]
        grid.Dr = np.zeros((count + 1, count + 1))
        grid.Dr[1:, 1:] = 2 * grid.r[1:, None] * Drho
        grid.Drr = np.zeros_like(grid.Dr)
        # The first radial derivative is odd, so form the second derivative in rho
        grid.Drr[1:, 1:] = 2 * Drho + 4 * rho[:, None] * (Drho @ Drho)
        grid.Drr[0, 1:] = 2 * horizon @ Drho
        grid.horizon_weights = horizon
        return grid

    @classmethod
    def radial_domains(cls, intervals, breaks, channel_intervals, width, *, wall_grading=0.0):
        """Match polynomials in rho=r² across patches.

        The breaks run from 0 to 1 with one order per patch, and the first patch omits the
        horizon. At each join, two matching conditions, one for the field and one for its
        radial derivative, replace the bulk rows.
        """
        first = cls.even_radau(intervals[0], channel_intervals, width, wall_grading=wall_grading)
        end = breaks[1]
        first.r *= np.sqrt(end)
        first.Dr /= np.sqrt(end)
        first.Drr /= end
        nodes = [first.r]
        derivatives = [(first.Dr, first.Drr)]
        patches = [slice(1, len(first.r))]
        offset = len(first.r)
        for count, lower, upper in zip(intervals[1:], breaks[1:-1], breaks[2:]):
            base = cls.chebyshev(count, channel_intervals, width)
            rho = lower + (upper - lower) * base.r
            Drho = base.Dr / (upper - lower)
            r = np.sqrt(rho)
            nodes.append(r)
            derivatives.append((2 * r[:, None] * Drho, 2 * Drho + 4 * rho[:, None] * (Drho @ Drho)))
            patches.append(slice(offset, offset + len(r)))
            offset += len(r)
        Dr, Drr = np.zeros((offset, offset)), np.zeros((offset, offset))
        offset = 0
        for r, (local_Dr, local_Drr) in zip(nodes, derivatives):
            region = slice(offset, offset + len(r))
            Dr[region, region], Drr[region, region] = local_Dr, local_Drr
            offset += len(r)
        horizon = np.zeros(offset - 1)
        horizon[: len(first.horizon_weights)] = first.horizon_weights
        first.r, first.Dr, first.Drr = np.concatenate(nodes), Dr, Drr
        first.horizon_weights = horizon
        first.radial_patches = tuple(patches)
        first.radial_breaks = tuple(breaks)
        first.radial_intervals = tuple(intervals)
        return first

    def with_wall_domains(self, intervals, breaks):
        """Match transverse patches with breaks from -1 to 1 and one order per patch."""
        width = self.y[-1] - self.y[0]
        size = sum(count + 1 for count in intervals)
        nodes = []
        Dy, Dyy = np.zeros((size, size)), np.zeros((size, size))
        patches = []
        offset = 0
        for count, lo, hi in zip(intervals, breaks[:-1], breaks[1:]):
            local = ChannelGrid.chebyshev(4, count, (hi - lo) * width / 2)
            y = local.y + (lo + hi) * width / 4
            patch = slice(offset, offset + count + 1)
            nodes.append(y)
            Dy[patch, patch] = local.Dy
            Dyy[patch, patch] = local.Dy @ local.Dy
            patches.append(patch)
            offset += count + 1
        return replace(
            self,
            y=np.concatenate(nodes),
            Dy=Dy,
            Dyy=Dyy,
            wall_grading=0.0,
            transverse_patches=tuple(patches),
            transverse_breaks=tuple(breaks),
            transverse_intervals=tuple(intervals),
        )

    def as_modal(self):
        """Store Chebyshev coefficients so derivatives on thin patches keep small modes.

        The residuals still live at the nodes, and the horizon value is stored separately.
        This requires an ungraded even radial grid.
        """
        nr, ny = len(self.r), len(self.y)
        Vr, Dr, Drr = (np.zeros((nr, nr)) for _ in range(3))
        Vr[0, 0] = 1
        patches = self.radial_patches or (slice(1, nr),)
        breaks = self.radial_breaks or (0.0, 1.0)
        for patch, lo, hi in zip(patches, breaks[:-1], breaks[1:]):
            rho = self.r[patch] ** 2
            x = 2 * (rho - lo) / (hi - lo) - 1
            v, d, dd = _chebyshev_basis(x)
            Vr[patch, patch] = v
            Dr[patch, patch] = 4 * self.r[patch, None] / (hi - lo) * d
            Drr[patch, patch] = 4 / (hi - lo) * d + 16 * rho[:, None] / (hi - lo) ** 2 * dd
        first = patches[0]
        _, d, _ = _chebyshev_basis(np.r_[-1.0, np.zeros(first.stop - first.start - 1)])
        Drr[0, first] = 4 / (breaks[1] - breaks[0]) * d[0]
        Vy, Dy, Dyy = (np.zeros((ny, ny)) for _ in range(3))
        patches = self.transverse_patches or (slice(0, ny),)
        for patch in patches:
            y = self.y[patch]
            width = y[-1] - y[0]
            v, d, dd = _chebyshev_basis(2 * (y - y[0]) / width - 1)
            Vy[patch, patch], Dy[patch, patch], Dyy[patch, patch] = (
                v,
                2 / width * d,
                4 / width**2 * dd,
            )
        return replace(
            self,
            modal_matrices=ModalMatrices(
                Vr, Vy, Dr, Drr, Dy, Dyy, np.linalg.inv(Vr), np.linalg.inv(Vy)
            ),
        )

    def evaluate(self, values, out, scratch=None):
        """Return nodal values, copying the input if it is already nodal."""
        if not self.modal_matrices:
            np.copyto(out, values)
            return out
        if scratch is None:
            scratch = np.empty_like(values)
        Vr, Vy = self.modal_matrices[:2]
        np.matmul(Vr, values, out=scratch)
        np.matmul(scratch, Vy.T, out=out)
        return out

    def project(self, values, out, scratch=None):
        """Convert nodal values to domain coefficients when the grid uses modal fields."""
        if not self.modal_matrices:
            np.copyto(out, values)
            return out
        if scratch is None:
            scratch = np.empty_like(values)
        Ir, Iy = self.modal_matrices[-2:]
        np.matmul(Ir, values, out=scratch)
        np.matmul(scratch, Iy.T, out=out)
        return out

    def differentiate(self, values, out, *, scratch=None, nodal=None):
        """Write derivatives of a real or complex (r,y) field.

        Modal grids need a scratch array to avoid allocation. Any nodal output must stay
        separate from the input, scratch and derivative arrays.
        """
        if self.modal_matrices:
            if scratch is None:
                scratch = np.empty_like(values)
            Vr, Vy, Dr, Drr, Dy, Dyy = self.modal_matrices[:6]
            np.matmul(Vr, values, out=scratch)
            if nodal is not None:
                np.matmul(scratch, Vy.T, out=nodal)
            np.matmul(scratch, Dy.T, out=out.dy)
            np.matmul(scratch, Dyy.T, out=out.dyy)
            np.matmul(Dr, values, out=scratch)
            np.matmul(scratch, Vy.T, out=out.dr)
            np.matmul(scratch, Dy.T, out=out.dry)
            np.matmul(Drr, values, out=scratch)
            np.matmul(scratch, Vy.T, out=out.drr)
            return out
        # Add connection terms later, when the metric is available
        np.matmul(self.Dr, values, out=out.dr)
        np.matmul(values, self.Dy.T, out=out.dy)
        if self.Drr is None:
            np.matmul(self.Dr, out.dr, out=out.drr)
        else:
            np.matmul(self.Drr, values, out=out.drr)
        if self.Dyy is None:
            np.matmul(out.dy, self.Dy.T, out=out.dyy)
        else:
            np.matmul(values, self.Dyy.T, out=out.dyy)
        np.matmul(out.dr, self.Dy.T, out=out.dry)
        if nodal is not None:
            np.copyto(nodal, values)
        return out


def _chebyshev_basis(nodes):
    size = len(nodes)
    coefficients = np.eye(size)
    first = np.polynomial.chebyshev.chebder(coefficients, axis=0)
    second = np.polynomial.chebyshev.chebder(coefficients, m=2, axis=0)
    return (
        np.polynomial.chebyshev.chebvander(nodes, size - 1),
        np.polynomial.chebyshev.chebval(nodes, first).T,
        np.polynomial.chebyshev.chebval(nodes, second).T,
    )
