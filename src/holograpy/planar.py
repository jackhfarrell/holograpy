"""Static transverse response of a clean Einstein–Maxwell brane."""

from math import pi

import numpy as np
from scipy.integrate import solve_ivp

from holograpy.spectral.equilibrium import ChannelProblem, Fields
from holograpy.spectral.grid import make_grid
from holograpy.spectral.parameters import Parameters

FIELDS = (0, 1, 2, 3, 4, 7)


def planar_response(
    wave, orders=(20, 16, 12), chemical_potential=0.5, *, audit=False, radial=False
):
    """Response to one sinusoidal boundary perturbation, uniform across the channel.

    Here wave is q/T and chemical_potential is mu/T, and the horizon metric and charge
    responses give the viscous and electrical contributions to S/eta. Setting radial=True
    keeps the radial coefficients, while audit=True checks the equations between collocation
    points.
    """
    grid = make_grid(
        orders,
        (0.0, 0.9, 0.99, 1.0),
        (2,),
        (-1.0, 1.0),
        nx=5,
        length=2 * pi / wave,
        width=1,
    )
    p = Parameters(T=1, mu=chemical_potential, W=1)
    problem = ChannelProblem(grid, p, split_jvp=True)
    problem.set_linearization(Fields.zeros(grid))
    fields = FIELDS if chemical_potential else FIELDS[:-1]
    phase = wave * grid.x
    basis = np.array([np.sin(phase) if index == 4 else np.cos(phase) for index in fields])
    projection = basis / (len(phase) / 2)
    n = len(grid.r)
    linear = np.empty((len(fields) * n, len(fields) * n))
    direction = np.zeros(problem.bulk_shape)
    residual = np.empty(problem.bulk_shape)
    # The response is uniform in y, so one transverse mode and the midplane rows suffice
    for j, field in enumerate(fields):
        for r in range(n):
            direction[field, r, :, 0] = basis[j]
            problem.jvp_into(direction.ravel(), residual.ravel())
            midplane = residual[list(fields), :, :, 1]
            linear[:, j * n + r] = np.einsum("frx,fx->fr", midplane, projection).ravel()
            direction[field, r, :, 0] = 0

    source = np.zeros((len(fields), n))
    # Put the boundary metric in the reference so we can use the clean Jacobian
    # The reference leaves a term proportional to q² cos(qx) in the xx and yy rows
    bulk_rows = np.ones(n, dtype=bool)
    bulk_rows[-1] = False
    bulk_rows[np.ravel(grid.radial_interfaces)] = False
    for field in (2, 3):
        source[fields.index(field), bulk_rows] = (
            -(wave**2) * (problem.reference.zh * (1 - grid.r[bulk_rows] ** 2)) ** 2
        )
    response = np.linalg.solve(linear, source.ravel()).reshape(source.shape)
    for j, field in enumerate(fields):
        direction[field, :, :, 0] = response[j, :, None] * basis[j]
    # The horizon metric and charge modulations set the viscous and electrical parts of the stress
    trace = grid.horizon_values(direction, axis=1)
    h = 2 + float(projection[fields.index(3)] @ trace[3, :, 1])
    b = (
        float(projection[fields.index(7)] @ (trace[7, :, 1] - trace[1, :, 1]))
        if chemical_potential
        else 0.0
    )
    zh = problem.reference.zh
    eta = (p.L / zh) ** 2 / (2 * p.kappa2)
    rho = p.mu / (p.gF2 * zh)
    viscous = eta * h**2
    electric = p.gF2 * rho**2 * (b / wave) ** 2
    problem.jvp_into(direction.ravel(), residual.ravel())
    mismatch = residual[list(fields), :, :, 1] - source[:, :, None] * basis[:, None, :]
    result = dict(
        q_over_T=wave,
        horizon_metric=h,
        horizon_proper_charge=b,
        S_over_eta=(viscous + electric) / eta,
        S_viscous_over_eta=viscous / eta,
        S_electric_over_eta=electric / eta,
        residual_max=float(np.abs(mismatch).max()),
    )
    if audit:
        result["enriched_audit"] = audit_response(problem, direction)
    if radial:
        if not chemical_potential:
            response = np.vstack((response, np.zeros(n)))
        result["radial_response"] = tuple(
            (1 - hi, 1 - lo, response[:, patch.start - 1 : patch.stop - 1].T.copy())
            for patch, lo, hi in zip(
                grid.channel.radial_patches,
                grid.channel.radial_breaks[:-1],
                grid.channel.radial_breaks[1:],
            )
        )
    return result


def audit_response(problem, direction):
    """Check the first-order solution on a finer grid at two perturbation amplitudes."""
    from types import SimpleNamespace

    from holograpy.spectral.chunked_validation import physical_diagnostics_chunked
    from holograpy.spectral.grid import transfer_fields
    from holograpy.spectral.validation import refined_grid

    grid = refined_grid(problem.grid)
    enriched = SimpleNamespace(
        grid=grid, parameters=problem.parameters, reference=problem.reference
    )
    remainder = transfer_fields(problem.grid, direction, grid)
    full = remainder.copy()
    phase = 2 * pi * grid.x / grid.length
    for patch in grid.channel.radial_patches:
        full[3, max(0, patch.start - 1), :, 0] += 2 * np.cos(phase)

    audits = []
    for amplitude in (1e-4, 1e-6):
        actual = physical_diagnostics_chunked(enriched, Fields(amplitude * full))
        flat_gauge = physical_diagnostics_chunked(enriched, Fields(amplitude * remainder))
        audits.append(
            dict(
                amplitude=amplitude,
                einstein_max=actual["einstein_max"],
                maxwell_max=actual["maxwell_max"],
                matched_deturck_max=flat_gauge["deturck_max"],
            )
        )
    return audits


def neutral_profile(q, depth=None):
    """Transverse metric response at fixed redshift for a neutral brane.

    The wave number q is in thermal units and u = z/z_h. Dividing the Kovtun–Starinets field
    by (2+u**3)/2 gives unit response at the boundary and tau(q) at the horizon, so omitting
    depth returns tau(q) alone.
    """
    wave = (np.atleast_1d(q) * (3 / (4 * pi))) ** 2

    def master(u, state):
        z, dz = state.reshape(2, -1)
        f = 1 - u**3
        a = (1 - 3 * ((2 * f - 1) * f + 3) / ((f + 3) * f)) / u
        b = (9 * u**4 / (f + 3) - wave) / f
        return np.r_[dz, -a * dz - b * z]

    # Regularity fixes the horizon slope, leaving only the amplitude to match at the boundary
    eps = 1e-7
    slope = 1 - wave / 3
    sol = solve_ivp(
        master,
        (1 - eps, eps),
        np.r_[1 - eps * slope, slope],
        rtol=3e-11,
        atol=1e-11,
        method="DOP853",
        dense_output=depth is not None,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    n = len(wave)
    source = sol.y[:n, -1]
    if depth is None:
        return 2 / (3 * source)
    u = np.clip(depth, eps, 1 - eps)
    profile = 2 / (2 + u**3) * sol.sol(u)[:n] / source[:, None]
    # The solver stops just inside both endpoints, so we use the known limits there
    profile = np.where(np.asarray(depth) == 0, 1.0, profile)
    return np.where(np.asarray(depth) == 1, 2 / (3 * source[:, None]), profile)
