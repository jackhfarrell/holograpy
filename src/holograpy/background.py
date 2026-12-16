"""Equilibrium backgrounds for periodic channels."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Channel, Mesh
from .spectral import background as archive
from .spectral._maxwell import _mean_charge_density
from .spectral.equilibrium import ChannelProblem, Fields, solve_equilibrium
from .spectral.grid import transfer_fields
from .spectral.parameters import Parameters
from .spectral.reference import BackgroundData
from .spectral.validation import diagnose
from .spectral.wall_axion import solve_wall


@dataclass(frozen=True)
class Background:
    """Equilibrium fields, physical checks and Newton history on the solved grid."""

    problem: BackgroundData
    fields: Fields
    diagnostics: dict
    history: np.ndarray

    def __post_init__(self):
        """Make the coefficients and Newton history read-only after the solve."""
        # The recorded checks apply only to these coefficients
        self.fields.bulk.setflags(write=False)
        self.history.setflags(write=False)

    def editable_copy(self):
        """Copy the modal coefficients for experimentation or continuation.

        :returns: A writable seed on the same geometry, with no recorded checks
            or Newton history. Pass it to :func:`solve_background` as ``seed``
            to obtain a new equilibrium.
        :rtype: Background
        """
        seed = Background(self.problem, Fields(self.fields.bulk.copy()), {}, np.empty((0, 5)))
        seed.fields.bulk.setflags(write=True)
        return seed

    @property
    def grid(self):
        """Read the equilibrium grid.

        :returns: Modal grid with the channel geometry.
        """
        return self.problem.grid

    @property
    def parameters(self):
        """Read the thermodynamic and gravitational parameters.

        :returns: Sources, mean width and bulk couplings.
        """
        return self.problem.parameters

    @property
    def converged(self):
        """Check the Newton solve independently of the physical audit.

        :returns: Whether the root solve converged, or ``None`` if unrecorded.
        """
        return self.diagnostics.get("root_converged")

    @property
    def accepted(self):
        """Check whether the recorded diagnostics still apply to the fields.

        :returns: True for protected fields with passing checks and no recorded solve failure.
        """
        return (
            not self.fields.bulk.flags.writeable
            and bool(self.diagnostics.get("accepted_background"))
            and self.converged is not False
        )

    def require_accepted(self):
        """Check the acceptance recorded for this equilibrium.

        :returns: The accepted background.
        :raises ValueError: If the fields are editable or lack a passing record.
        """
        if not self.accepted:
            raise ValueError("Background has not passed the equilibrium and physics checks")
        return self

    def wall_scalar(self, side):
        """Solve for the anchored scalar on one brane.

        :param side: Wall index, 0 for the lower wall or -1 for the upper wall.
        :returns: Horizon gradient, wall stress, junction rows and residual error.
        :raises ArithmeticError: If the wall scalar is nonfinite.
        """
        return solve_wall(self.problem, self.fields, side)

    def mean_charge_density(self) -> float:
        """Integrate the conserved charge over one period of the channel.

        :returns: Mean charge per unit area of the projected strip.
        :raises ValueError: If the background has no valid acceptance record.
        """
        self.require_accepted()
        return _mean_charge_density(self.problem, self.fields)

    def audit(self):
        """Evaluate the physical checks at the current field values.

        :returns: Fresh diagnostics, leaving the recorded Newton and acceptance
            status unchanged.
        """
        return diagnose(self.problem, self.fields)

    def save(self, path):
        """Save the equilibrium, diagnostics and Newton history together.

        :param path: Destination for the NumPy checkpoint.
        """
        archive.save_background(path, self.problem, self.fields, self.diagnostics, self.history)


def load_background(path):
    """Load a checkpoint without allocating a Newton operator.

    :param path: Path to a NumPy equilibrium archive.
    :returns: A background with read-only fields and any recorded diagnostics.
    :rtype: Background
    """
    problem, fields, diagnostics, history = archive.load_background(
        path, operators=False, with_report=True
    )
    return Background(problem, fields, diagnostics, history)


def _seed_fields(seed, grid):
    """Initialize the modal fields on a continuation grid.

    :param seed: Background or checkpoint path, or ``None`` for a planar start.
    :param grid: Target equilibrium grid.
    :returns: Transferred coefficients, or zero corrections for a planar start.
    :raises ValueError: If the widths, reflection domains or patch boundaries are incompatible.
    """
    if seed is None:
        return Fields.zeros(grid)
    if isinstance(seed, (str, Path)):
        seed = load_background(seed)
    source = seed.grid
    if source.width != grid.width or source.half != grid.half:
        raise ValueError("Seed transfer requires equal mean widths and reflection domains")
    if np.isclose(source.length, grid.length):
        return Fields(transfer_fields(source, seed.fields.bulk, grid))
    from .spectral.fourier import projection
    from .spectral.restriction import restrict

    # Preserve physical wave number when a continuation step changes the period
    limit = min(len(source.x) // 2, int((len(grid.x) // 2) * source.length / grid.length))
    coefficients = restrict(source, grid, seed.fields.bulk)
    projector = projection(grid.x, source.x, source.length, limit)
    return Fields(np.ascontiguousarray(projector @ coefficients))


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
    """Solve the equilibrium and audit the resulting fields on two grids.

    The default mesh resolves the weak ripple in the README. For a new geometry,
    check the residual on a finer mesh before relying on the transport profiles.

    :param channel: Periodic wall geometry.
    :param T: Positive temperature in inverse length units.
    :param mu: Chemical potential in inverse length units.
    :param kw: Longitudinal gradient of the wall scalar in inverse length units.
    :param mesh: Patch orders, breakpoints and Fourier resolution.
    :param seed: Earlier background or checkpoint path for continuation.
    :param L: AdS radius.
    :param kappa2: Gravitational coupling squared.
    :param gF2: Maxwell coupling squared.
    :param tolerance: Stopping threshold on the largest assembled residual.
    :param restart: Krylov directions per Newton restart.
    :param cycles: Maximum Krylov cycles per Newton correction.
    :param max_steps: Maximum number of Newton corrections.
    :param recycled: Reuse Krylov directions between Newton steps.
    :param callback: Optional function called after each accepted step with the iteration, new
        maximum residual, inner iterations, damping and live fields.
    :returns: Background with the last iterate, independent physical checks and Newton history.
    :raises ValueError: If the physical inputs, geometry or continuation grid are invalid.
    """
    if not all(np.isfinite((T, mu, kw, L, kappa2, gF2))) or min(T, L, kappa2, gF2) <= 0:
        raise ValueError("Use finite sources and positive temperature and couplings")
    grid = mesh.grid(channel)
    parameters = Parameters(T=T, mu=mu, W=channel.width, L=L, kappa2=kappa2, gF2=gF2, kw=kw)
    problem = ChannelProblem(grid, parameters)
    state = _seed_fields(seed, grid)
    result = solve_equilibrium(
        problem,
        state,
        tolerance=tolerance,
        restart=restart,
        cycles=cycles,
        max_steps=max_steps,
        recycled=recycled,
        callback=callback,
    )
    # Release the Newton work arrays before constructing the enriched check grid
    problem = BackgroundData(grid, problem.parameters, problem.reference)
    report = diagnose(problem, result.fields)
    report.update(
        physics_accepted=bool(report["accepted_background"]),
        root_converged=bool(result.converged),
        root_reason=result.reason,
        root_residual=result.residual_norm,
        root_tolerance=tolerance,
    )
    report["accepted_background"] = report["physics_accepted"] and report["root_converged"]
    return Background(problem, result.fields, report, np.asarray(result.history))
