"""Equilibrium backgrounds for periodic channels."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Channel, Mesh
from .spectral import background as archive
from .spectral._maxwell import _mean_charge_density
from .spectral.chunked_validation import diagnose_chunked
from .spectral.equilibrium import ChannelProblem, Fields, solve_equilibrium
from .spectral.grid import transfer_fields
from .spectral.inexact_newton import solve_recycled
from .spectral.parameters import Parameters
from .spectral.preconditioning import RecycledPreconditioner, RNPreconditioner
from .spectral.wall_axion import solve_wall


@dataclass
class Background:
    """Equilibrium fields, physical checks and Newton history on the solved grid."""

    problem: object
    fields: Fields
    diagnostics: dict
    history: np.ndarray

    @property
    def grid(self):
        return self.problem.grid

    @property
    def parameters(self):
        return self.problem.parameters

    @property
    def converged(self):
        return self.diagnostics.get("root_converged")

    @property
    def accepted(self):
        return bool(self.diagnostics.get("accepted_background")) and self.converged is not False

    def require_accepted(self):
        if not self.accepted:
            raise ValueError("Background has not passed the equilibrium and physics checks")
        return self

    def wall_scalar(self, side):
        return solve_wall(self.problem, self.fields, side)

    def mean_charge_density(self) -> float:
        """Return the conserved charge per projected area of an accepted background."""
        self.require_accepted()
        return _mean_charge_density(self.problem, self.fields)

    def audit(self):
        return diagnose_chunked(self.problem, self.fields, radial_rows=2)

    def save(self, path):
        archive.save_background(path, self.problem, self.fields, self.diagnostics, self.history)


def load_background(path):
    """Read fields and any recorded diagnostics without allocating a Newton operator."""
    problem, fields, diagnostics, history = archive.load_background(
        path, operators=False, with_report=True
    )
    return Background(problem, fields, diagnostics, history)


def _seed_fields(seed, grid):
    if seed is None:
        return Fields.zeros(grid)
    if isinstance(seed, (str, Path)):
        seed = load_background(seed)
    source = seed.grid
    if source.width != grid.width or source.half != grid.half:
        raise ValueError("Seed transfer requires equal mean widths and reflection domains")
    if np.isclose(source.length, grid.length):
        return Fields(transfer_fields(source, seed.fields.bulk, grid))
    from .spectral._periodic import _periodic_projection
    from .spectral.restriction import restrict

    # Preserve physical wave number when a continuation step changes the period
    limit = min(len(source.x) // 2, int((len(grid.x) // 2) * source.length / grid.length))
    coefficients = restrict(source.channel, grid.channel, seed.fields.bulk)
    if coefficients is None:
        raise ValueError("Seed transfer must preserve or split the existing patches")
    projector = _periodic_projection(grid.x, source.x, source.length, limit)
    return Fields(np.ascontiguousarray(np.einsum("jx,arxy->arjy", projector, coefficients)))


def solve_background(
    channel: Channel,
    *,
    T,
    mu=0.0,
    kw=0.0,
    mesh=Mesh(),
    seed=None,
    L=1.0,
    kappa2=0.5,
    gF2=1.0,
    tolerance=1e-8,
    restart=25,
    cycles=3,
    max_steps=12,
    recycled=False,
    callback=None,
):
    """Solve the periodic channel at temperature T, chemical potential mu and wall gradient
    kw.

    All three sources have units of inverse length. The default mesh resolves the weak
    ripple in the README. Check a new geometry against the residual on a finer mesh. To
    continue from an earlier solve, pass its Background or checkpoint as seed.
    """
    if not all(np.isfinite((T, mu, kw, L, kappa2, gF2))) or min(T, L, kappa2, gF2) <= 0:
        raise ValueError("Use finite sources and positive temperature and couplings")
    grid = mesh.grid(channel)
    parameters = Parameters(T=T, mu=mu, W=channel.width, L=L, kappa2=kappa2, gF2=gF2, kw=kw)
    problem = ChannelProblem(grid, parameters, split_jvp=True, batched_jets=True)
    state = _seed_fields(seed, grid)
    if recycled:
        inverse = RecycledPreconditioner(RNPreconditioner(problem), rank=6)
        result = solve_recycled(
            problem,
            state,
            inverse,
            tolerance=tolerance,
            inner=restart,
            max_steps=max_steps,
            linear_rounds=cycles,
            linear_fraction=0.05,
            callback=callback,
        )
        del inverse
    else:
        result = solve_equilibrium(
            problem,
            state,
            tolerance=tolerance,
            restart=restart,
            cycles=cycles,
            max_steps=max_steps,
            callback=callback,
        )
    # A Newton root still has to satisfy the field equations between collocation points
    report = diagnose_chunked(problem, result.fields, radial_rows=2)
    report.update(
        physics_accepted=bool(report["accepted_background"]),
        root_converged=bool(result.converged),
        root_reason=result.reason,
        root_residual=result.residual_norm,
        root_tolerance=tolerance,
    )
    report["accepted_background"] = report["physics_accepted"] and report["root_converged"]
    return Background(problem, result.fields, report, np.asarray(result.history))
