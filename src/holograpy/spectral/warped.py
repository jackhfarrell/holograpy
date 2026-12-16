"""Pull back the planar brane by Y=C(r,x)+H(r,x)y, leaving (t,x,r) fixed."""

import numpy as np
from numba import njit

from .static_metric import HESSIAN, SpatialJet, radial_jet


def planar_rn_geometry(radius, reference, L):
    """Diagonal RN factors through second order and the five independent Christoffels.

    :param radius: Interior radii, excluding the horizon and the AdS boundary.
    :param reference: Planar charged brane.
    :param L: AdS radius.
    :returns: Metric factors and independent connection components with their radial derivatives.
    """
    r = np.asarray(radius)
    s = 1 - r * r
    zh, Q2 = reference.zh, reference.Q2
    fhat = reference.fhat(r)
    fhat_r = -2 * r * (1 + 2 * s - 3 * Q2 * s * s)
    fhat_rr = -2 * (1 + 2 * s - 3 * Q2 * s * s) + 4 * r * r * (2 - 6 * Q2 * s)
    conformal = (L / zh / s) ** 2
    metric_tt = -conformal * r * r * fhat
    metric_rr = conformal * 4 * zh**2 / fhat

    # Gamma^i_ir is the radial derivative of log sqrt(|g_ii|)
    gamma_xxr = 2 * r / s
    dgamma_xxr = 2 / s + 4 * r * r / s**2
    gamma_ttr, gamma_rrr = gamma_xxr + 1 / r + fhat_r / (2 * fhat), gamma_xxr - fhat_r / (2 * fhat)
    half_log_fhat_rr = (fhat_rr / fhat - (fhat_r / fhat) ** 2) / 2
    dgamma_ttr, dgamma_rrr = (
        dgamma_xxr - 1 / r**2 + half_log_fhat_rr,
        dgamma_xxr - half_log_fhat_rr,
    )
    gamma_rxx, gamma_rtt = (
        -gamma_xxr * fhat / (4 * zh**2),
        gamma_ttr * (r * fhat) ** 2 / (4 * zh**2),
    )
    dgamma_rxx = -(dgamma_xxr * fhat + gamma_xxr * fhat_r) / (4 * zh**2)
    dgamma_rtt = (dgamma_ttr * (r * fhat) ** 2 + 2 * gamma_ttr * r * fhat * (fhat + r * fhat_r)) / (
        4 * zh**2
    )
    factors = np.array(
        [
            (
                component,
                2 * log_slope * component,
                (2 * slope_derivative + 4 * log_slope * log_slope) * component,
            )
            for component, log_slope, slope_derivative in (
                (metric_tt, gamma_ttr, dgamma_ttr),
                (conformal, gamma_xxr, dgamma_xxr),
                (metric_rr, gamma_rrr, dgamma_rrr),
            )
        ]
    )
    connection = np.array(
        (
            (gamma_ttr, gamma_xxr, gamma_rxx, gamma_rtt, gamma_rrr),
            (dgamma_ttr, dgamma_xxr, dgamma_rxx, dgamma_rtt, dgamma_rrr),
        )
    )
    return np.ascontiguousarray(factors.transpose(2, 0, 1)), np.ascontiguousarray(
        connection.transpose(2, 0, 1)
    )


def wall_profile_jets(grid, zh, radius=None, x=None):
    """Evaluate the width, centerline and their regular derivatives through second order.

    :param grid: Modal equilibrium grid.
    :param zh: Reference horizon depth.
    :param radius: Optional physical radii overriding the equilibrium nodes.
    :param x: Optional longitudinal positions overriding the Fourier nodes.
    :returns: H, H_x, H_r/r and C, C_x, C_r/r, each in (value, x, r, xx, xr, rr) order.
    """
    radius = grid.r if radius is None else np.asarray(radius)
    x = grid.x if x is None else np.asarray(x)
    decay = zh if grid.warp_roughness else 0.0
    width = _decaying_wall_profile(
        radius, x, decay, grid.length, grid.width_cosines, grid.width_sines
    )
    width[0, ..., 0] += 1
    center = _decaying_wall_profile(
        radius, x, decay, grid.length, grid.center_cosines, grid.center_sines
    )
    return np.concatenate((width, center))


def _decaying_wall_profile(radius, x, zh, length, cosines, sines):
    """Extend each wall harmonic into the bulk with vanishing boundary slope.

    :param radius: Physical radii.
    :param x: Longitudinal coordinates.
    :param zh: Depth scale for decay, zero for a radially constant profile.
    :param length: Longitudinal period.
    :param cosines: Cosine displacements starting at harmonic one.
    :param sines: Sine displacements starting at harmonic one.
    :returns: Profile, longitudinal derivative and regular radial derivative, each through second
        order.
    """
    r, x_positions = radius[:, None], x[None, :]
    rho, z = r * r, zh * (1 - r * r)
    (
        profile,
        profile_x,
        profile_xx,
        profile_xxx,
        profile_rho,
        profile_rho_x,
        profile_rho_xx,
        profile_rho2,
        profile_rho2_x,
        profile_rho3,
    ) = np.zeros((10, len(r), len(x)))
    for n in range(1, max(len(cosines), len(sines)) + 1):
        cosine = cosines[n - 1] if n <= len(cosines) else 0
        sine = sines[n - 1] if n <= len(sines) else 0
        k = n * 2 * np.pi / length
        q = k / np.sqrt(2)
        harmonic = cosine * np.cos(k * x_positions) + sine * np.sin(k * x_positions)
        harmonic_x = k * (-cosine * np.sin(k * x_positions) + sine * np.cos(k * x_positions))
        decay = np.exp(-q * z)
        envelope = (1 + q * z) * decay
        envelope_rho = zh * q * q * z * decay
        envelope_rho2 = zh**2 * q * q * (q * z - 1) * decay
        envelope_rho3 = zh**3 * q**3 * (q * z - 2) * decay
        profile += envelope * harmonic
        profile_x += envelope * harmonic_x
        profile_xx -= envelope * k * k * harmonic
        profile_xxx -= envelope * k * k * harmonic_x
        profile_rho += envelope_rho * harmonic
        profile_rho_x += envelope_rho * harmonic_x
        profile_rho_xx -= envelope_rho * k * k * harmonic
        profile_rho2 += envelope_rho2 * harmonic
        profile_rho2_x += envelope_rho2 * harmonic_x
        profile_rho3 += envelope_rho3 * harmonic
    # The combination H_r/r = 2 H_rho stays regular at the horizon
    return np.stack(
        [
            np.stack(
                (
                    profile,
                    profile_x,
                    2 * r * profile_rho,
                    profile_xx,
                    2 * r * profile_rho_x,
                    2 * profile_rho + 4 * rho * profile_rho2,
                ),
                axis=-1,
            ),
            np.stack(
                (
                    profile_x,
                    profile_xx,
                    2 * r * profile_rho_x,
                    profile_xxx,
                    2 * r * profile_rho_xx,
                    2 * profile_rho_x + 4 * rho * profile_rho2_x,
                ),
                axis=-1,
            ),
            np.stack(
                (
                    2 * profile_rho,
                    2 * profile_rho_x,
                    4 * r * profile_rho2,
                    2 * profile_rho_xx,
                    4 * r * profile_rho2_x,
                    4 * profile_rho2 + 8 * rho * profile_rho3,
                ),
                axis=-1,
            ),
        ]
    )


@njit(cache=True)
def _affine_jet(center, width, y):
    """Form the jet of the center displacement plus the width factor times y."""
    return SpatialJet(
        center[0] + y * width[0],
        center[1] + y * width[1],
        center[2] + y * width[2],
        width[0],
        center[3] + y * width[3],
        center[4] + y * width[4],
        width[1],
        center[5] + y * width[5],
        width[2],
        0.0,
    )


@njit(cache=True)
def transverse_map_gradient(profiles, r, y):
    """The only nontrivial Jacobian row is dY, whose Hessian supplies third derivatives.

    :param profiles: Width and centerline jets at the current radial and longitudinal point.
    :param r: Physical radial coordinate, from zero at the horizon to one at the boundary.
    :param y: Transverse coordinate of the strip.
    :returns: Four spatial jets for the components of dY in (t, x, r, y) order.
    """
    width, width_x, width_r_over_r, center, center_x, center_r_over_r = profiles
    return (
        radial_jet(0.0, 0.0, 0.0),
        _affine_jet(center_x, width_x, y),
        radial_jet(r, 1.0, 0.0) * _affine_jet(center_r_over_r, width_r_over_r, y),
        SpatialJet(width[0], width[1], width[2], 0.0, width[3], width[4], 0.0, width[5], 0.0, 0.0),
    )


@njit(cache=True)
def pull_back_rn_connection(
    planar_connection, map_gradient, reference_connection, reference_gradient
):
    """Transform the RN connection and differentiate the same triangular transformation.

    :param planar_connection: Five independent planar Christoffel symbols and their radial
        derivatives.
    :param map_gradient: Spatial jets of the four components of dY.
    :param reference_connection: Destination for the transformed connection.
    :param reference_gradient: Destination for its derivatives in channel coordinates.
    """
    gamma_ttr, gamma_xxr, gamma_rxx, gamma_rtt, gamma_rrr = planar_connection[0]
    dgamma_ttr, dgamma_xxr, dgamma_rxx, dgamma_rtt, dgamma_rrr = planar_connection[1]
    reference_connection.fill(0)
    reference_gradient.fill(0)
    reference_connection[0, 0, 2] = reference_connection[0, 2, 0] = gamma_ttr
    reference_connection[1, 1, 2] = reference_connection[1, 2, 1] = gamma_xxr
    reference_gradient[2, 0, 0, 2] = reference_gradient[2, 0, 2, 0] = dgamma_ttr
    reference_gradient[2, 1, 1, 2] = reference_gradient[2, 1, 2, 1] = dgamma_xxr
    diagonal, derivative = (
        (gamma_rtt, gamma_rxx, gamma_rrr, 0.0),
        (dgamma_rtt, dgamma_rxx, dgamma_rrr, 0.0),
    )
    map_r, width = map_gradient[2], map_gradient[3]
    for i, j in ((0, 0), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)):
        # The inverse map subtracts Y_x Gamma^x and Y_r Gamma^r before dividing by H
        map_i, map_j = map_gradient[i], map_gradient[j]
        radial_part = (diagonal[i] if i == j else 0.0) + gamma_rxx * map_i.value * map_j.value
        multiplicity = (2 if j == 2 else 1) if i == 2 else 0
        transverse = (
            map_i[j] + multiplicity * gamma_xxr * map_j.value - map_r.value * radial_part
        ) / width.value
        reference_connection[2, i, j] = reference_connection[2, j, i] = radial_part
        reference_connection[3, i, j] = reference_connection[3, j, i] = transverse
        for k in range(1, 4):
            radial_part_gradient = gamma_rxx * (map_i[k] * map_j.value + map_i.value * map_j[k])
            if k == 2:
                radial_part_gradient += dgamma_rxx * map_i.value * map_j.value + (
                    derivative[i] if i == j else 0.0
                )
            transverse_part_gradient = map_i[HESSIAN[j][k]] + multiplicity * (
                gamma_xxr * map_j[k] + (dgamma_xxr * map_j.value if k == 2 else 0.0)
            )
            transverse_part_gradient = (
                transverse_part_gradient
                - map_r[k] * radial_part
                - map_r.value * radial_part_gradient
                - width[k] * transverse
            ) / width.value
            reference_gradient[k, 2, i, j] = reference_gradient[k, 2, j, i] = radial_part_gradient
            reference_gradient[k, 3, i, j] = reference_gradient[k, 3, j, i] = (
                transverse_part_gradient
            )
