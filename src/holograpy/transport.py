"""Electric-field response and fixed-flux transport in a periodic channel."""

from typing import NamedTuple

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .spectral._charged import ChargedBoundaryResult, solve_charged_boundary_current
from .spectral._maxwell import BoundaryCurrentResult, solve_neutral_boundary_current
from .spectral._stokes import (
    ChargedHorizonResult,
    HorizonStokes,
    _StokesPreconditioner,
    solve_charged_horizon,
)
from .spectral.linalg import conjugate_gradient


class FluxProfiles(NamedTuple):
    """Each pair contains the longitudinal velocity and relative electric current."""

    unit_velocity_flux: tuple[np.ndarray, np.ndarray]
    unit_electric_flux: tuple[np.ndarray, np.ndarray]


class HorizonResponse(NamedTuple):
    """Horizon geometry and profiles at prescribed velocity and electric flux."""

    problem: object
    horizon: HorizonStokes
    profiles: FluxProfiles


def driven_current(
    background,
    *,
    drive=1.0,
    longitudinal_points=17,
    transverse_intervals=12,
    rtol=1e-9,
    atol=1e-12,
    maxiter=2000,
    inverse_slip=0,
) -> ChargedHorizonResult:
    """Apply a longitudinal electric field at zero thermal drive.

    :param background: Accepted charged equilibrium.
    :param drive: Mean applied longitudinal electric field.
    :param longitudinal_points: Odd number of longitudinal grid points.
    :param transverse_intervals: Number of intervals across the full channel.
    :param rtol: Relative residual tolerance.
    :param atol: Absolute residual tolerance.
    :param maxiter: Maximum conjugate-gradient iterations.
    :param inverse_slip: Nonnegative inverse slip length, zero for a free wall without a scalar.
    :returns: Driven horizon currents, velocity, potential, streams and convergence diagnostics.
    :raises ValueError: If the background is unverified or the drive has no finite response.
    """
    background.require_accepted()
    return solve_charged_horizon(
        background.problem,
        background.fields,
        drive=drive,
        longitudinal_points=longitudinal_points,
        transverse_intervals=transverse_intervals,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        inverse_slip=inverse_slip,
    )


fixed_current = driven_current


def charged_current(
    background,
    *,
    drive=1.0,
    longitudinal_points=None,
    transverse_intervals=None,
    radial_intervals=None,
    rtol=1e-9,
    atol=1e-11,
    restart=80,
    maxiter=12,
) -> ChargedBoundaryResult:
    """Recover electric and heat currents at finite density and zero thermal drive.

    The two streams inherit their wall jumps from the horizon solution, while their
    local profiles change between the horizon and the boundary. Check the profiles
    under grid refinement, since the convergence flag tests only the discrete equations.

    :param background: Accepted equilibrium on the channel.
    :param drive: Mean longitudinal electric field over one period.
    :param longitudinal_points: Odd number of periodic grid points.
    :param transverse_intervals: Number of Lobatto intervals across the full channel.
    :param radial_intervals: Number of Lobatto intervals in the squared radius.
    :param rtol: Relative tolerance for the linear solves.
    :param atol: Absolute tolerance for the linear solves.
    :param restart: Maximum number of directions per bulk GMRES cycle.
    :param maxiter: Maximum number of bulk GMRES cycles per solve.
    :returns: Electric and heat profiles in mapped and Cartesian coordinates,
        section fluxes at each (rho, x) and the coupled residual checks.
    :raises ValueError: If the background is unverified or neutral.
    """
    background.require_accepted()
    if background.parameters.mu == 0:
        raise ValueError("Use neutral_current for an electrically driven channel at mu=0")
    return solve_charged_boundary_current(
        background.problem,
        background.fields,
        drive=drive,
        radial_intervals=radial_intervals,
        transverse_intervals=transverse_intervals,
        longitudinal_points=longitudinal_points,
        rtol=rtol,
        atol=atol,
        restart=restart,
        maxiter=maxiter,
    )


def neutral_current(
    background,
    *,
    drive=1.0,
    longitudinal_points=None,
    transverse_intervals=None,
    radial_intervals=None,
    rtol=1e-9,
    atol=1e-11,
    restart=160,
    maxiter=12,
) -> BoundaryCurrentResult:
    """Apply a longitudinal electric field at neutrality.

    The horizon solution fixes the stream jump, while the boundary profile follows
    from the spatial derivatives of the bulk stream. The convergence flag includes
    checks of the electric field, wall leakage and current conservation.

    :param background: Accepted equilibrium on the channel.
    :param drive: Mean longitudinal electric field over one period.
    :param longitudinal_points: Odd number of periodic grid points.
    :param transverse_intervals: Number of Lobatto intervals across the full channel.
    :param radial_intervals: Number of Lobatto intervals in the squared radius.
    :param rtol: Relative tolerance for the linear solves.
    :param atol: Absolute tolerance for the linear solves.
    :param restart: Maximum number of directions per GMRES cycle.
    :param maxiter: Maximum number of GMRES cycles per solve.
    :returns: Mapped and Cartesian boundary currents, the section current at
        each (rho, x) and the horizon, bulk and conservation checks.
    :raises ValueError: If the background is unverified or charged.
    """
    background.require_accepted()
    return solve_neutral_boundary_current(
        background.problem,
        background.fields,
        drive=drive,
        longitudinal_points=longitudinal_points,
        transverse_intervals=transverse_intervals,
        radial_intervals=radial_intervals,
        rtol=rtol,
        atol=atol,
        restart=restart,
        maxiter=maxiter,
    )


def horizon_transport(background, *, nx=33, ny=90, rtol=1e-12):
    """Solve separately for unit velocity flux and unit electric flux.

    A unit velocity flux carries heat flux 2πT/kappa2.

    :param background: Accepted equilibrium.
    :param nx: Odd number of longitudinal basis points.
    :param ny: Number of transverse basis intervals.
    :param rtol: Relative tolerance for the two conjugate-gradient solves.
    :returns: Horizon problem and longitudinal profiles for both prescribed fluxes.
    :raises ValueError: If the background is unverified.
    :raises RuntimeError: If either conjugate-gradient solve fails to converge.
    """
    background.require_accepted()
    stokes = HorizonStokes(
        background.problem,
        background.fields,
        longitudinal_points=nx,
        transverse_intervals=ny,
        fixed_heat_flux=True,
    )
    interior_size, system_size = stokes.interior_size, 2 * stokes.interior_size
    preconditioner = _StokesPreconditioner(stokes)

    # The stream jumps fix both fluxes, so only the interior coefficients vary
    def insert_jump(values, jump):
        """Insert the velocity jump between the two sets of interior coefficients."""
        return np.r_[values[:interior_size], jump, values[interior_size:]]

    def remove_jump(values):
        """Restrict a full variation to the interior equations at fixed jump."""
        return np.r_[values[:interior_size], values[interior_size + 1 :]]

    def precondition(values):
        """Apply the Stokes inverse with zero variation of the prescribed jump."""
        preconditioned = np.empty(stokes.size)
        preconditioner.apply_into(insert_jump(values, 0.0), preconditioned)
        return remove_jump(preconditioned)

    stokes_operator = LinearOperator(
        (system_size, system_size),
        matvec=lambda values: remove_jump(stokes.apply(insert_jump(values, 0.0))),
        dtype=float,
    )
    inverse = LinearOperator((system_size, system_size), matvec=precondition, dtype=float)
    profiles = []
    for velocity_flux, electric_flux in ((1.0, 0.0), (0.0, 1.0)):
        lift = np.broadcast_to(stokes.linear, stokes.shape)
        forcing = -remove_jump(stokes.power_variations(velocity_flux * lift, electric_flux * lift))
        solved = conjugate_gradient(
            stokes_operator, forcing, inverse, rtol=rtol, atol=0, maxiter=4000
        )
        if not solved.converged:
            raise RuntimeError("CG did not converge")
        solution = insert_jump(solved.solution, velocity_flux)
        velocity = stokes.velocity(stokes.reconstruct_stream(solution[: stokes.stream_size]))
        # Subtract the charge carried by the flow to isolate the relative electric current
        charge_stream = (
            stokes.reconstruct_stream(solution[stokes.stream_size :])
            + electric_flux * stokes.linear
        )
        charge_current_x = stokes.current(charge_stream)[0]
        profiles.append(
            (velocity[0].copy(), (charge_current_x - stokes.density * velocity[0]) / stokes.root)
        )
    return HorizonResponse(background.problem, stokes, FluxProfiles(*profiles))
