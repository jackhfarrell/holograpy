"""Static transverse response of a clean Einstein–Maxwell brane."""

from math import pi

import numpy as np
from scipy.integrate import solve_ivp

from holograpy.spectral import layout
from holograpy.spectral.equilibrium import ChannelProblem, Fields
from holograpy.spectral.grid import make_grid
from holograpy.spectral.parameters import Parameters
from holograpy.spectral.reference import BackgroundData

PLANAR_FIELDS = (layout.THETA, layout.LOG_Z, layout.LOG_X, layout.LOG_Y, layout.U, layout.LOG_V)


def planar_response(
    wave, orders=(20, 16, 12), chemical_potential=0.5, *, audit=False, radial=False
):
    """Compute the response to one sinusoidal perturbation, uniform across the strip.

    The horizon metric and proper charge modulations determine the viscous and
    electrical contributions to S/eta, respectively.

    :param wave: Wave number divided by temperature.
    :param orders: Polynomial orders on the three radial patches.
    :param chemical_potential: Chemical potential divided by temperature.
    :param audit: Check the linearized solution on an enriched grid.
    :param radial: Include the response coefficients on each radial patch.
    :returns: Horizon response, stress contributions and residual, with any requested radial data
        and audit.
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
    parameters = Parameters(T=1, mu=chemical_potential, W=1)
    problem = ChannelProblem(grid, parameters)
    problem.set_linearization(Fields.zeros(grid).bulk)
    fields = PLANAR_FIELDS if chemical_potential else PLANAR_FIELDS[:-1]
    phase = wave * grid.x
    basis = np.array([np.sin(phase) if index == layout.U else np.cos(phase) for index in fields])
    projection = basis / (len(phase) / 2)
    radial_count = len(grid.r)
    jacobian = np.empty((len(fields) * radial_count, len(fields) * radial_count))
    direction = np.zeros(problem.bulk_shape)
    residual = np.empty(problem.bulk_shape)
    # The response is uniform in y, so one transverse mode and the midplane rows suffice
    for j, field in enumerate(fields):
        for r in range(radial_count):
            direction[field, r, :, 0] = basis[j]
            problem.jvp_into(direction.ravel(), residual.ravel())
            midplane = residual[list(fields), :, :, 1]
            jacobian[:, j * radial_count + r] = np.einsum(
                "frx,fx->fr", midplane, projection
            ).ravel()
            direction[field, r, :, 0] = 0

    source = np.zeros((len(fields), radial_count))
    # Put the boundary metric in the reference so we can use the clean Jacobian
    # The reference leaves a term proportional to q² cos(qx) in the xx and yy rows
    bulk_rows = np.ones(radial_count, dtype=bool)
    bulk_rows[-1] = False
    bulk_rows[np.ravel(grid.radial.interfaces)] = False
    for field in (layout.LOG_X, layout.LOG_Y):
        source[fields.index(field), bulk_rows] = (
            -(wave**2) * (problem.reference.zh * (1 - grid.r[bulk_rows] ** 2)) ** 2
        )
    response = np.linalg.solve(jacobian, source.ravel()).reshape(source.shape)
    for j, field in enumerate(fields):
        direction[field, :, :, 0] = response[j, :, None] * basis[j]
    # The horizon metric and charge modulations set the viscous and electrical parts of the stress
    trace = grid.horizon_values(direction, axis=1)
    horizon_metric = 2 + float(projection[fields.index(layout.LOG_Y)] @ trace[layout.LOG_Y, :, 1])
    proper_charge = (
        float(
            projection[fields.index(layout.LOG_V)]
            @ (trace[layout.LOG_V, :, 1] - trace[layout.LOG_Z, :, 1])
        )
        if chemical_potential
        else 0.0
    )
    zh = problem.reference.zh
    viscosity = (parameters.L / zh) ** 2 / (2 * parameters.kappa2)
    charge_density = parameters.mu / (parameters.gF2 * zh)
    viscous = viscosity * horizon_metric**2
    electric = parameters.gF2 * charge_density**2 * (proper_charge / wave) ** 2
    problem.jvp_into(direction.ravel(), residual.ravel())
    mismatch = residual[list(fields), :, :, 1] - source[:, :, None] * basis[:, None, :]
    result = dict(
        q_over_T=wave,
        horizon_metric=horizon_metric,
        horizon_proper_charge=proper_charge,
        S_over_eta=(viscous + electric) / viscosity,
        S_viscous_over_eta=viscous / viscosity,
        S_electric_over_eta=electric / viscosity,
        residual_max=float(np.abs(mismatch).max()),
    )
    if audit:
        result["enriched_audit"] = audit_response(problem, direction)
    if radial:
        if not chemical_potential:
            response = np.vstack((response, np.zeros(radial_count)))
        result["radial_response"] = tuple(
            (1 - hi, 1 - lo, response[:, patch].T.copy())
            for patch, lo, hi in zip(
                grid.radial.patches,
                grid.radial.breaks[:-1],
                grid.radial.breaks[1:],
            )
        )
    return result


def audit_response(problem, direction):
    """Check the first-order solution on a finer grid at two perturbation amplitudes.

    :param problem: Planar equilibrium defining the linearization.
    :param direction: Modal response excluding the imposed boundary deformation.
    :returns: Einstein, Maxwell and matched gauge defects at each amplitude.
    """
    from holograpy.spectral.grid import transfer_fields
    from holograpy.spectral.validation import physical_diagnostics, refined_grid

    grid = refined_grid(problem.grid)
    enriched = BackgroundData(grid, problem.parameters, problem.reference)
    remainder = transfer_fields(problem.grid, direction, grid)
    full = remainder.copy()
    phase = 2 * pi * grid.x / grid.length
    for patch in grid.radial.patches:
        full[layout.LOG_Y, patch.start, :, 0] += 2 * np.cos(phase)

    audits = []
    for amplitude in (1e-4, 1e-6):
        actual = physical_diagnostics(enriched, Fields(amplitude * full))
        flat_gauge = physical_diagnostics(enriched, Fields(amplitude * remainder))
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
    """Compute the neutral metric response at fixed redshift.

    With u = z/z_h, dividing the Kovtun–Starinets field by (2 + u³)/2 gives the
    response normalized to unity at the boundary and to tau(q) at the horizon.

    :param q: One or more wave numbers in units of temperature.
    :param depth: Optional samples of z divided by the horizon depth, from zero to one.
    :returns: Horizon amplitudes, or normalized profiles indexed by wave number and depth.
    :raises RuntimeError: If integration of the master equation fails.
    """
    wave_number_squared = (np.atleast_1d(q) * (3 / (4 * pi))) ** 2

    def master_equation(u, state):
        """Write the master equation as a first-order system."""
        amplitude, derivative = state.reshape(2, -1)
        blackening = 1 - u**3
        derivative_weight = (
            1 - 3 * ((2 * blackening - 1) * blackening + 3) / ((blackening + 3) * blackening)
        ) / u
        amplitude_weight = (9 * u**4 / (blackening + 3) - wave_number_squared) / blackening
        return np.r_[derivative, -derivative_weight * derivative - amplitude_weight * amplitude]

    # Regularity fixes the horizon slope, leaving only the amplitude to match at the boundary
    endpoint_offset = 1e-7
    slope = 1 - wave_number_squared / 3
    solution = solve_ivp(
        master_equation,
        (1 - endpoint_offset, endpoint_offset),
        np.r_[1 - endpoint_offset * slope, slope],
        rtol=3e-11,
        atol=1e-11,
        method="DOP853",
        dense_output=depth is not None,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    wave_count = len(wave_number_squared)
    source = solution.y[:wave_count, -1]
    if depth is None:
        return 2 / (3 * source)
    u = np.clip(depth, endpoint_offset, 1 - endpoint_offset)
    profile = 2 / (2 + u**3) * solution.sol(u)[:wave_count] / source[:, None]
    # The solver stops just inside both endpoints, so we use the known limits there
    profile = np.where(np.asarray(depth) == 0, 1.0, profile)
    return np.where(np.asarray(depth) == 1, 2 / (3 * source[:, None]), profile)
