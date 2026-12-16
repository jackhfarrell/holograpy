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
    """Apply a longitudinal electric field to a charged channel at zero thermal drive.

    The current and heat_current arrays give the two components of each flux
    density in mapped coordinates. A zero value of info indicates convergence.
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
    """Recover local DC currents at finite density and zero thermal drive.

    The bulk solve propagates the coupled electric and heat streams from the regular horizon
    to the AdS boundary, where both Cartesian arrays contain the two physical components.
    The section currents integrate across the channel at each radius and longitudinal
    position.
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
    """Apply a longitudinal electric field at neutrality and recover the boundary current.

    The cartesian_current array gives both boundary components in physical coordinates,
    while section_current integrates the longitudinal current across the width at each
    radial and longitudinal point. The converged flag includes the horizon and bulk checks.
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
    """Fix the velocity and electric stream jumps to (1, 0) and (0, 1), respectively.

    A velocity stream jump of one carries heat flux 2πT/kappa2.
    """
    background.require_accepted()
    s = HorizonStokes(
        background.problem,
        background.fields,
        longitudinal_points=nx,
        transverse_intervals=ny,
        fixed_heat_flux=True,
    )
    ni, n = s.interior_size, 2 * s.interior_size
    pre = _StokesPreconditioner(s)

    # The stream jumps fix both fluxes, so only the interior coefficients vary
    def full(u, jump):
        return np.r_[u[:ni], jump, u[ni:]]

    def drop(v):
        return np.r_[v[:ni], v[ni + 1 :]]

    def precondition(u):
        out = np.empty(s.size)
        pre.apply_into(full(u, 0.0), out)
        return drop(out)

    A = LinearOperator((n, n), matvec=lambda u: drop(s.apply(full(u, 0.0))), dtype=float)
    M = LinearOperator((n, n), matvec=precondition, dtype=float)
    source = -s.variations(np.zeros(s.shape), np.broadcast_to(s.linear, s.shape)).copy()
    out = []
    for qv, qc in ((1.0, 0.0), (0.0, 1.0)):
        rhs = -drop(s.apply(full(np.zeros(n), qv)).copy()) + qc * drop(source)
        solved = conjugate_gradient(A, rhs, M, rtol=rtol, atol=0, maxiter=4000)
        if not solved.converged:
            raise RuntimeError("CG did not converge")
        x = full(solved.solution, qv)
        v = s.velocity(s.stream(x[: s.stream_size])).copy()
        # Subtract the charge carried by the flow to isolate the relative electric current
        psi = s.stream(x[s.stream_size :]) + qc * s.linear
        _, dy = s.gradients(psi)
        out.append((v[0].copy(), (dy - s.density * v[0]) / s.root))
    return HorizonResponse(background.problem, s, FluxProfiles(*out))
