"""Let short wall wavelengths decay into the reference.

The boundary width and its first normal derivative stay fixed, and only the bulk coordinate
map changes.
"""

from typing import NamedTuple

import numpy as np
from numba import njit


class ReferencePolynomials(NamedTuple):
    values: np.ndarray
    dx: np.ndarray
    dr: np.ndarray
    powers: np.ndarray
    indices: np.ndarray


class FirstJet:
    def __init__(self, value, dx=0, dr=0):
        self.v, self.x, self.r = value, dx, dr

    def __add__(self, other):
        other = other if isinstance(other, FirstJet) else FirstJet(other)
        return FirstJet(self.v + other.v, self.x + other.x, self.r + other.r)

    __radd__ = __add__

    def __neg__(self):
        return FirstJet(-self.v, -self.x, -self.r)

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return other + -self

    def __mul__(self, other):
        other = other if isinstance(other, FirstJet) else FirstJet(other)
        return FirstJet(
            self.v * other.v,
            self.x * other.v + self.v * other.x,
            self.r * other.v + self.v * other.r,
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        if not isinstance(other, FirstJet):
            return self * (1 / other)
        return self * FirstJet(1 / other.v, -other.x / other.v**2, -other.r / other.v**2)

    def __rtruediv__(self, other):
        return FirstJet(other) / self

    def __pow__(self, n):
        return FirstJet(self.v**n, n * self.v ** (n - 1) * self.x, n * self.v ** (n - 1) * self.r)


def height_jets(grid, zh, radius=None, x=None):
    """Return the width derivatives and, for a moving centerline, the translation terms.

    For Y=H*y+C, keeping C_x, C_r/r and C separate avoids dividing by y at the centerline.
    """
    jets = _height_jets(grid, zh, radius, x)
    if not (getattr(grid, "center_cosines", ()) or getattr(grid, "center_sines", ())):
        return jets
    from types import SimpleNamespace

    center = SimpleNamespace(
        r=grid.r,
        x=grid.x,
        length=grid.length,
        width_cosines=grid.center_cosines,
        width_sines=grid.center_sines,
    )
    translation = _height_jets(center, zh, radius, x)
    translation[0, :, :, 0] -= 1
    return np.concatenate((jets, translation[[1, 2, 0]]), axis=0)


def _height_jets(grid, zh, radius=None, x=None):
    radius = grid.r if radius is None else np.asarray(radius)
    x = grid.x if x is None else np.asarray(x)
    r, xx = radius[:, None], x[None, :]
    rho, z = r * r, zh * (1 - r * r)
    shape = (len(radius), len(x))
    arrays = [np.zeros(shape) for _ in range(10)]
    H, Hx, Hxx, Hxxx, Hrho, Hrhox, Hrhoxx, Hrho2, Hrho2x, Hrho3 = arrays
    k0 = 2 * np.pi / grid.length
    H[:] = 1
    cosines = getattr(grid, "width_cosines", ())
    sines = getattr(grid, "width_sines", ())
    for n in range(1, max(len(cosines), len(sines)) + 1):
        c = cosines[n - 1] if n <= len(cosines) else 0
        s = sines[n - 1] if n <= len(sines) else 0
        if c == 0 and s == 0:
            continue
        k, q = n * k0, n * k0 / np.sqrt(2)
        f, fx = (
            c * np.cos(k * xx) + s * np.sin(k * xx),
            k * (-c * np.sin(k * xx) + s * np.cos(k * xx)),
        )
        decay = np.exp(-q * z)
        chi = (1 + q * z) * decay
        ch1 = zh * q * q * z * decay
        ch2 = zh * zh * q * q * (q * z - 1) * decay
        ch3 = zh**3 * q**3 * (q * z - 2) * decay
        H += chi * f
        Hx += chi * fx
        Hxx -= chi * k * k * f
        Hxxx -= chi * k * k * fx
        Hrho += ch1 * f
        Hrhox += ch1 * fx
        Hrhoxx -= ch1 * k * k * f
        Hrho2 += ch2 * f
        Hrho2x += ch2 * fx
        Hrho3 += ch3 * f
    jets = np.zeros((3, *shape, 21))
    Hr, Hrx, Hrxx = 2 * r * Hrho, 2 * r * Hrhox, 2 * r * Hrhoxx
    Hrr = 2 * Hrho + 4 * rho * Hrho2
    Hrrx = 2 * Hrhox + 4 * rho * Hrho2x
    for slot, value, dx, dr, dxx, drr, dxr in (
        (0, H, Hx, Hr, Hxx, Hrr, Hrx),
        (1, Hx, Hxx, Hrx, Hxxx, Hrrx, Hrxx),
        (
            2,
            2 * Hrho,
            2 * Hrhox,
            4 * r * Hrho2,
            2 * Hrhoxx,
            4 * Hrho2 + 8 * rho * Hrho3,
            4 * r * Hrho2x,
        ),
    ):
        jets[slot, :, :, 0], jets[slot, :, :, 2], jets[slot, :, :, 3] = value, dx, dr
        jets[slot, :, :, 10], jets[slot, :, :, 15] = dxx, drr
        jets[slot, :, :, 11] = jets[slot, :, :, 14] = dxr
    return jets


def reference_polynomials(radial, radial_first, jets, radius):
    """Express the mapped connection and its derivatives as polynomials in y using the radial
    RN connection and the derivatives of the wall map.
    """
    nr, nx = len(radial), jets.shape[2]
    H = FirstJet(jets[0, :nr, :, 0], jets[0, :nr, :, 2], jets[0, :nr, :, 3])
    Hx = FirstJet(jets[1, :nr, :, 0], jets[1, :nr, :, 2], jets[1, :nr, :, 3])
    Hr = FirstJet(jets[0, :nr, :, 3], jets[0, :nr, :, 11], jets[0, :nr, :, 15])
    Hxx = FirstJet(jets[0, :nr, :, 10], jets[1, :nr, :, 10], jets[1, :nr, :, 11])
    Hrx = FirstJet(jets[0, :nr, :, 11], jets[1, :nr, :, 11], jets[1, :nr, :, 15])
    radius = np.asarray(radius)[:nr, None]
    Hrr = FirstJet(
        jets[0, :nr, :, 15],
        jets[1, :nr, :, 15],
        2 * jets[2, :nr, :, 3] + radius * jets[2, :nr, :, 15],
    )
    if len(jets) > 3:
        return _affine_reference_polynomials(radial, radial_first, jets, radius)
    coeffs = []
    for a, b, c in [(0, 0, 2), (1, 1, 2), (2, 1, 1), (2, 0, 0), (2, 2, 2)]:
        coeffs.append(FirstJet(radial[:, a, b, c, None], 0, radial_first[:, 2, a, b, c, None]))
    a, b, c, d, e = coeffs
    records = []

    def add(upper, lo, hi, power, jet):
        jet = jet if isinstance(jet, FirstJet) else FirstJet(jet)
        records.append((upper, lo, hi, power, jet))
        if lo != hi:
            records.append((upper, hi, lo, power, jet))

    add(0, 0, 2, 0, a)
    add(1, 1, 2, 0, b)
    add(2, 0, 0, 0, d)
    add(2, 2, 2, 0, e)
    add(2, 2, 2, 2, c * Hr**2)
    add(2, 1, 1, 0, c)
    add(2, 1, 1, 2, c * Hx**2)
    add(2, 1, 2, 2, c * Hx * Hr)
    add(2, 1, 3, 1, c * H * Hx)
    add(2, 2, 3, 1, c * H * Hr)
    add(2, 3, 3, 0, c * H**2)
    add(3, 0, 0, 1, -d * Hr / H)
    add(3, 1, 1, 1, (Hxx - c * Hr) / H)
    add(3, 1, 1, 3, -c * Hr * Hx**2 / H)
    add(3, 1, 2, 1, Hrx / H)
    add(3, 1, 2, 3, -c * Hx * Hr**2 / H)
    add(3, 1, 3, 0, Hx / H)
    add(3, 1, 3, 2, -c * Hr * Hx)
    add(3, 2, 2, 1, (Hrr + (2 * b - e) * Hr) / H)
    add(3, 2, 2, 3, -c * Hr**3 / H)
    add(3, 2, 3, 0, b + Hr / H)
    add(3, 2, 3, 2, -c * Hr**2)
    add(3, 3, 3, 1, -c * H * Hr)
    values = np.stack([np.broadcast_to(t[4].v, (nr, nx)) for t in records])
    dx = np.stack([np.broadcast_to(t[4].x, (nr, nx)) for t in records])
    dr = np.stack([np.broadcast_to(t[4].r, (nr, nx)) for t in records])
    return ReferencePolynomials(
        values, dx, dr, np.array([t[3] for t in records]), np.array([t[:3] for t in records])
    )


def _affine_reference_polynomials(radial, radial_first, jets, radius):
    """Transform the RN connection under Y=H(r,x)y+C(r,x).

    Keep first derivatives of the coefficients so the derivative of the connection
    includes the terms from the map.
    """
    nr, nx = len(radial), jets.shape[2]

    def jet(slot, value=0, dx=2, dr=3):
        return FirstJet(jets[slot, :nr, :, value], jets[slot, :nr, :, dx], jets[slot, :nr, :, dr])

    H, Hx, Cx = jet(0), jet(1), jet(3)
    rr = np.asarray(radius).reshape(-1)[:nr, None]
    Hr, Cr = jet(2) * rr, jet(4) * rr
    # The factor of r also contributes to the radial derivative
    Hr.r += jets[2, :nr, :, 0]
    Cr.r += jets[4, :nr, :, 0]
    Hxx, Cxx = jet(1, 2, 10, 11), jet(3, 2, 10, 11)
    Hrx = FirstJet(jets[0, :nr, :, 11], jets[1, :nr, :, 11], jets[1, :nr, :, 15])
    Crx = FirstJet(jets[5, :nr, :, 11], jets[3, :nr, :, 11], jets[3, :nr, :, 15])
    Hrr = FirstJet(
        jets[0, :nr, :, 15], jets[1, :nr, :, 15], 2 * jets[2, :nr, :, 3] + rr * jets[2, :nr, :, 15]
    )
    Crr = FirstJet(
        jets[5, :nr, :, 15], jets[3, :nr, :, 15], 2 * jets[4, :nr, :, 3] + rr * jets[4, :nr, :, 15]
    )
    a, b, c, d, e = [
        FirstJet(radial[:, i, j, k, None], 0, radial_first[:, 2, i, j, k, None])
        for i, j, k in ((0, 0, 2), (1, 1, 2), (2, 1, 1), (2, 0, 0), (2, 2, 2))
    ]

    def add(p, q):
        return [
            p[i] if i >= len(q) else q[i] if i >= len(p) else p[i] + q[i]
            for i in range(max(len(p), len(q)))
        ]

    def mul(p, q):
        out = [FirstJet(0) for _ in range(len(p) + len(q) - 1)]
        for i, u in enumerate(p):
            for j, v in enumerate(q):
                out[i + j] = out[i + j] + u * v
        return out

    def scale(p, v):
        return [u * v for u in p]

    P, W = [Cr, Hr], [Cx, Hx]
    PP, WW, PW = mul(P, P), mul(W, W), mul(P, W)
    records = []

    def put(upper, lo, hi, polynomial):
        for power, value in enumerate(polynomial):
            records.append((upper, lo, hi, power, value))
            if lo != hi:
                records.append((upper, hi, lo, power, value))

    put(0, 0, 2, [a])
    put(1, 1, 2, [b])
    put(2, 0, 0, [d])
    put(2, 2, 2, add([e], scale(PP, c)))
    put(2, 1, 1, scale(add([FirstJet(1)], WW), c))
    put(2, 1, 2, scale(PW, c))
    put(2, 1, 3, scale(W, c * H))
    put(2, 2, 3, scale(P, c * H))
    put(2, 3, 3, [c * H * H])
    put(3, 0, 0, scale(P, -d / H))
    put(3, 1, 1, scale(add([Cxx, Hxx], scale(mul(P, add([FirstJet(1)], WW)), -c)), 1 / H))
    put(3, 1, 2, scale(add([Crx, Hrx], scale(mul(W, PP), -c)), 1 / H))
    put(3, 1, 3, add([Hx / H], scale(PW, -c)))
    put(3, 2, 2, scale(add(add([Crr, Hrr], scale(P, 2 * b - e)), scale(mul(P, PP), -c)), 1 / H))
    put(3, 2, 3, add([b + Hr / H], scale(PP, -c)))
    put(3, 3, 3, scale(P, -c * H))
    return ReferencePolynomials(
        np.stack([np.broadcast_to(t[4].v, (nr, nx)) for t in records]),
        np.stack([np.broadcast_to(t[4].x, (nr, nx)) for t in records]),
        np.stack([np.broadcast_to(t[4].r, (nr, nx)) for t in records]),
        np.array([t[3] for t in records]),
        np.array([t[:3] for t in records]),
    )


@njit(cache=True)
def fill_reference(polynomial, ir, ix, y, gamma, first):
    """Evaluate the connection polynomials at one transverse coordinate and write the
    connection and its derivatives into gamma and first.
    """
    gamma.fill(0)
    first.fill(0)
    for term in range(len(polynomial.powers)):
        a, b, c = polynomial.indices[term]
        power = polynomial.powers[term]
        value = polynomial.values[term, ir, ix]
        gamma[a, b, c] += value * y**power
        first[1, a, b, c] += polynomial.dx[term, ir, ix] * y**power
        first[2, a, b, c] += polynomial.dr[term, ir, ix] * y**power
        if power:
            first[3, a, b, c] += power * value * y ** (power - 1)
