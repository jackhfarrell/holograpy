"""Static Einstein–Maxwell solve with insulating branes and optional wall axions.

Fields are modal coefficients in (field,r,x,y) order, and the even radial basis sets the
horizon value. We fix the boundary source and the physical wall.
"""

from dataclasses import replace
from math import isfinite, sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

from ._bulk import DisplacementBulk
from .parameters import Parameters


class Fields(NamedTuple):
    """Eight contiguous arrays of metric and electric coefficients."""

    bulk: np.ndarray

    @classmethod
    def zeros(cls, grid):
        """Start with all eight corrections to the reference brane set to zero."""
        return cls(np.zeros((8, len(grid.r), len(grid.x), len(grid.y))))


class NewtonWorkspace(NamedTuple):
    residual: np.ndarray
    trial_residual: np.ndarray
    rhs: np.ndarray
    correction: np.ndarray
    trial: np.ndarray
    history: np.ndarray

    @classmethod
    def allocate(cls, size, steps=40):
        """Allocate the five Newton vectors and one history row per step, including step zero."""
        return cls(*(np.empty(size) for _ in range(5)), np.empty((steps + 1, 5)))


class EquilibriumResult(NamedTuple):
    fields: Fields
    converged: bool
    reason: str
    residual_norm: float
    history: np.ndarray


class ChannelProblem:
    """Keep real and complex work arrays for a fixed grid and thread count."""

    def __init__(
        self,
        grid,
        parameters=None,
        *,
        linearization=True,
        streaming=True,
        split_jvp=False,
        batched_jets=False,
    ):
        self.grid = grid
        self.parameters = replace(parameters or Parameters(mu=0))
        if self.parameters.kw and not hasattr(grid, "channel"):
            raise ValueError("Wall axions require the periodic modal strip")
        self.streaming = bool(streaming)
        self.split_jvp = bool(split_jvp)
        self._linearization_jets_valid = False
        self._diagnostic_operator = None
        self._last_real_fields = None
        bulk_type = DisplacementBulk
        if batched_jets:
            from .batched_bulk import BatchedDisplacementBulk

            bulk_type = BatchedDisplacementBulk
        self.bulk_operator = bulk_type(
            grid,
            self.parameters,
            linearization=linearization,
            harmonic_jvp=True,
            streaming=self.streaming,
            split_jvp=self.split_jvp,
        )
        self.reference = self.bulk_operator.reference
        self.bulk_shape = (8, len(grid.r), len(grid.x), len(grid.y))
        self.size = int(np.prod(self.bulk_shape))
        self.current = np.zeros(self.size)
        self.complex_fields = (
            np.empty(self.bulk_shape, complex) if linearization and not self.split_jvp else None
        )
        self.complex_rows = np.empty(self.bulk_shape, complex) if linearization else None
        self.real_interface = (
            np.empty((len(grid.r), len(grid.x))),
            np.empty((len(grid.x), len(grid.y))),
        )
        self.complex_interface = (
            tuple(np.empty(a.shape, complex) for a in self.real_interface)
            if linearization
            else None
        )
        self._state = None

    @property
    def state(self):
        """Physical tensors from the most recent residual.

        In streaming mode, we build them only when requested, and only after at least one
        real residual has been evaluated.
        """
        if self._state is None and self.streaming:
            if self._diagnostic_operator is None:
                self._diagnostic_operator = DisplacementBulk(
                    self.grid, self.parameters, linearization=False
                )
            if self._last_real_fields is None:
                raise ValueError("Evaluate a real residual before requesting a physical state")
            self._state = self._diagnostic_operator.evaluate(self._last_real_fields)
        return self._state

    @state.setter
    def state(self, value):
        self._state = value

    def physical_state(self, fields):
        """Evaluate the physical tensors for these fields, even in streaming mode."""
        if self.streaming:
            self._last_real_fields = (
                fields.bulk if isinstance(fields, Fields) else fields.reshape(self.bulk_shape)
            )
            self._state = None
            return self.state
        self.residual(fields)
        return self.state

    @property
    def diagnostic_volume(self):
        """Metric volume factor on the grid used for the physical checks."""
        if self.streaming:
            self.state
            return self._diagnostic_operator.real_metric.shaped.volume
        return self.bulk_operator.real_metric.shaped.volume

    def unpack(self, vector):
        """View a flat solver vector as fields without copying it."""
        return Fields(vector.reshape(self.bulk_shape))

    def residual_into(self, values, out):
        """Write the bulk, patch-matching and boundary equations into out."""
        coefficients = (
            values.bulk if isinstance(values, Fields) else values.reshape(self.bulk_shape)
        )
        if self.split_jvp and np.iscomplexobj(coefficients):
            raise ValueError("Use jvp_into with split real jets. Complex residuals need full jets")
        rows = out.reshape(self.bulk_shape)
        g, p, zh = self.grid, self.parameters, self.reference.zh
        self._state = None
        if not np.iscomplexobj(coefficients):
            self._last_real_fields = coefficients
            self._linearization_jets_valid = False
        if self.streaming:
            self.bulk_operator.residual_into(coefficients, rows)
        else:
            state = self.bulk_operator.evaluate(coefficients)
            self.state = state
            work = (
                self.bulk_operator.complex_metric
                if np.iscomplexobj(coefficients)
                else self.bulk_operator.real_metric
            )
            rows = out.reshape(self.bulk_shape)
            g, p, zh = self.grid, self.parameters, self.reference.zh
            _assemble_into(
                g.r,
                p.L,
                zh,
                p.mu,
                g.half,
                work.nodal,
                work.derivative_values,
                state,
                rows,
            )
        matrices = g.complex_matrices if np.iscomplexobj(coefficients) else g.real_matrices
        scratch = self.complex_interface if np.iscomplexobj(coefficients) else self.real_interface
        _match_into(
            coefficients,
            rows,
            matrices[0],
            matrices[1],
            matrices[2],
            matrices[4],
            g.radial_interfaces,
            g.transverse_interfaces,
            zh,
            scratch[0],
            scratch[1],
        )
        if p.kw:
            from .wall_axion import subtract_junction

            subtract_junction(self, Fields(coefficients), rows)
        if p.mu == 0:
            np.copyto(rows[7], coefficients[7])
        return out

    def residual(self, fields, out=None):
        """Evaluate the residual, reusing out if supplied."""
        if out is None:
            out = np.empty(self.size, dtype=fields.bulk.dtype)
        return self.residual_into(fields, out)

    def jvp_into(self, direction, out):
        """Write J times direction into out, using the state saved by set_linearization."""
        if self.split_jvp:
            if not self._linearization_jets_valid:
                self.bulk_operator.freeze_linearization(self.current.reshape(self.bulk_shape))
                self._linearization_jets_valid = True
            self.bulk_operator.linearized_residual_into(
                direction.reshape(self.bulk_shape), self.complex_rows
            )
            _imaginary_into(self.complex_rows.reshape(-1), out, 1e30)
            g = self.grid
            _match_into(
                direction.reshape(self.bulk_shape),
                out.reshape(self.bulk_shape),
                g.real_matrices[0],
                g.real_matrices[1],
                g.real_matrices[2],
                g.real_matrices[4],
                g.radial_interfaces,
                g.transverse_interfaces,
                self.reference.zh,
                *self.real_interface,
            )
            if self.parameters.kw:
                from .wall_axion import subtract_junction

                perturbed = (self.current + 1j * 1e-30 * direction.ravel()).reshape(self.bulk_shape)
                subtract_junction(
                    self, Fields(perturbed), out.reshape(self.bulk_shape), imaginary_scale=1e30
                )
            if self.parameters.mu == 0:
                np.copyto(out.reshape(self.bulk_shape)[7], direction.reshape(self.bulk_shape)[7])
            return out
        if self.complex_fields is None:
            raise ValueError("Construct with linearization=True before requesting a JVP")
        _complex_direction(self.current, direction, self.complex_fields.reshape(-1), 1e-30)
        self.residual_into(self.complex_fields, self.complex_rows)
        _imaginary_into(self.complex_rows.reshape(-1), out, 1e30)
        return out

    def set_linearization(self, values):
        """Save the background at which to take the next Jacobian products."""
        np.copyto(self.current, values.bulk.reshape(-1) if isinstance(values, Fields) else values)
        if self.split_jvp:
            self.bulk_operator.freeze_linearization(self.current.reshape(self.bulk_shape))
            self._linearization_jets_valid = True

    def diagnostics(self, fields, *, dense=True):
        """Check the field equations and horizon regularity, also on a finer grid if requested."""
        from .validation import diagnose

        return diagnose(self, fields, dense=dense)


def solve_equilibrium(
    problem,
    fields=None,
    *,
    preconditioner=None,
    tolerance=1e-5,
    linear_tolerance=1e-2,
    max_steps=30,
    restart=80,
    maximum_restart=None,
    cycles=12,
    callback=None,
    workspace=None,
    krylov_workspace=None,
    equilibrate_linear=False,
    linear_callback=None,
    linear_forcing_floor=1e-8,
    linear_absolute_fraction=0.01,
):
    """Choose the Newton step by backtracking on the L2 residual.

    Newton stops once the largest residual in the original equations falls below tolerance,
    even if the linear solve uses scaled rows.

    The restart parameter sets the initial GMRES basis size, and cycles sets the cycle limit
    at the final basis size; if GMRES stalls, maximum_restart lets it try a larger basis.
    The relative tolerance lies between linear_forcing_floor and linear_tolerance, while the
    absolute tolerance is linear_absolute_fraction times the Newton tolerance.

    We call linear_callback after each linear solve attempt and callback after each line
    search, and workspace and krylov_workspace let repeated solves reuse the Newton and
    GMRES arrays.
    """
    from .linalg import GMRESWorkspace, gmres_into

    if not (0 < linear_forcing_floor < 1 and 0 < linear_tolerance < 1):
        raise ValueError("Linear forcing floor and tolerance must lie between zero and one")
    if not 0 < linear_absolute_fraction <= 1:
        raise ValueError("The linear absolute fraction must lie in (0,1]")
    fields = fields or Fields.zeros(problem.grid)
    vector = fields.bulk.reshape(-1)
    w = workspace or NewtonWorkspace.allocate(problem.size, max_steps)
    k = krylov_workspace or GMRESWorkspace.allocate(problem.size, min(restart, problem.size))
    maximum_restart = min(
        problem.size, len(k.cosine) if maximum_restart is None else maximum_restart
    )
    if maximum_restart < len(k.cosine):
        raise ValueError("maximum_restart must be at least the initial restart")
    if preconditioner is None:
        from .preconditioning import RNPreconditioner

        preconditioner = RNPreconditioner(problem)
    inverse = preconditioner.precondition_into

    def equilibrated_apply(direction, out):
        problem.jvp_into(direction, out)
        if hasattr(preconditioner, "linear_transform_into"):
            preconditioner.linear_transform_into(out, out)
        else:
            np.multiply(out, preconditioner.scale, out=out)

    if equilibrate_linear and not (
        hasattr(preconditioner, "scaled_precondition_into")
        or hasattr(preconditioner, "transformed_precondition_into")
    ):
        raise ValueError("Equilibrated Newton requires a scaled inverse application")
    reason, count = "maximum Newton steps", 0
    problem.residual_into(vector, w.residual)
    for iteration in range(max_steps + 1):
        maximum = _max_abs(w.residual)
        if maximum <= tolerance:
            reason = "assembled tolerance"
            break
        if iteration == max_steps:
            break
        problem.set_linearization(vector)
        if hasattr(preconditioner, "prepare"):
            preconditioner.prepare(problem)
        np.negative(w.residual, out=w.rhs)
        apply = problem.jvp_into
        absolute_linear_tolerance = tolerance * linear_absolute_fraction
        if equilibrate_linear:
            if hasattr(preconditioner, "linear_transform_into"):
                preconditioner.linear_transform_into(w.rhs, w.rhs)
                inverse = preconditioner.transformed_precondition_into
                absolute_linear_tolerance *= preconditioner.linear_absolute_scale
            else:
                np.multiply(w.rhs, preconditioner.scale, out=w.rhs)
                inverse = preconditioner.scaled_precondition_into
                absolute_linear_tolerance *= float(np.min(preconditioner.scale))
            apply = equilibrated_apply
        _zero_into(w.correction)
        forcing = min(linear_tolerance, max(linear_forcing_floor, 0.1 * sqrt(maximum)))
        linear_iterations = 0
        original_tolerance = max(
            tolerance * linear_absolute_fraction, forcing * _l2_norm(w.residual)
        )
        refinements = 0
        linear_verified = not equilibrate_linear
        while True:
            result = gmres_into(
                apply,
                w.rhs,
                w.correction,
                k,
                precondition_into=inverse,
                rtol=forcing,
                atol=absolute_linear_tolerance,
                maxiter=(cycles if len(k.cosine) >= maximum_restart else 1) * len(k.cosine),
            )
            linear_iterations += result.iterations
            original_linear_residual = result.residual_norm
            # Row scaling can hide a poor Newton correction in the original equations
            if equilibrate_linear or linear_callback is not None:
                problem.jvp_into(w.correction, w.trial_residual)
                np.add(w.trial_residual, w.residual, out=w.trial_residual)
                original_linear_residual = _l2_norm(w.trial_residual)
                linear_verified = original_linear_residual <= original_tolerance
            if linear_callback is not None:
                linear_callback(
                    iteration,
                    linear_iterations,
                    result.residual_norm,
                    original_linear_residual,
                    forcing,
                )
            if equilibrate_linear and linear_verified:
                break
            if equilibrate_linear and result.converged and refinements < 6:
                forcing *= 0.01
                refinements += 1
                continue
            if (
                result.converged
                or result.reason != "iteration limit"
                or len(k.cosine) >= maximum_restart
            ):
                break
            # Keep the partial correction and give GMRES room to find the missing directions
            k = GMRESWorkspace.allocate(problem.size, min(2 * len(k.cosine), maximum_restart))
        if not (
            (equilibrate_linear and linear_verified)
            or (not equilibrate_linear and result.converged)
        ):
            reason = "Krylov stagnation"
            _record_into(
                w.history,
                count,
                iteration,
                maximum,
                linear_iterations,
                original_linear_residual,
                0.0,
            )
            count += 1
            break
        if hasattr(preconditioner, "remember"):
            preconditioner.remember(k, result.iterations)
        # Accept a Newton step only if it reduces the nonlinear residual in L2
        damping = 1.0
        merit = _l2_norm(w.residual)
        accepted = False
        for _ in range(14):
            _trial_into(vector, w.correction, damping, w.trial)
            problem.residual_into(w.trial, w.trial_residual)
            trial_norm = _max_abs(w.trial_residual)
            trial_merit = _l2_norm(w.trial_residual)
            if isfinite(trial_norm) and trial_merit <= (1 - 1e-4 * damping) * merit:
                np.copyto(vector, w.trial)
                np.copyto(w.residual, w.trial_residual)
                accepted = True
                break
            damping *= 0.5
        _record_into(
            w.history,
            count,
            iteration,
            maximum,
            linear_iterations,
            original_linear_residual,
            damping,
        )
        count += 1
        if callback:
            callback(iteration, maximum, linear_iterations, damping, fields)
        if not accepted:
            reason = "Newton line search stalled"
            break
    maximum = _max_abs(w.residual)
    problem.set_linearization(vector)
    return EquilibriumResult(
        fields, maximum <= tolerance, reason, maximum, w.history[:count].copy()
    )


@njit(cache=True)
def _zero_into(values):
    for i in range(len(values)):
        values[i] = 0.0


@njit(cache=True)
def _record_into(history, index, iteration, maximum, iterations, residual, damping):
    history[index, 0] = iteration
    history[index, 1] = maximum
    history[index, 2] = iterations
    history[index, 3] = residual
    history[index, 4] = damping


@njit(cache=True)
def _complex_direction(base, direction, out, epsilon):
    for i in range(len(base)):
        out[i] = base[i] + 1j * epsilon * direction[i]


@njit(cache=True)
def _imaginary_into(values, out, scale):
    for i in range(len(values)):
        out[i] = values[i].imag * scale


@njit(cache=True)
def _trial_into(base, correction, damping, out):
    for i in range(len(base)):
        out[i] = base[i] + damping * correction[i]


@njit(cache=True)
def _max_abs(values):
    largest = 0.0
    for v in values:
        if not np.isfinite(v):
            return np.inf
        largest = max(largest, abs(v))
    return largest


@njit(cache=True)
def _assemble_into(
    radius,
    L,
    zh,
    mu,
    half,
    nodal,
    derivatives,
    state,
    out,
):
    nr, nx, ny = nodal.shape[1:]
    for ir in range(nr - 1):
        r = radius[ir]
        s, z = 1 - r * r, zh * (1 - r * r)
        for ix in range(nx):
            for iy in range(ny):
                for field, (a, b) in enumerate(
                    ((0, 0), (2, 2), (1, 1), (3, 3), (2, 1), (2, 3), (1, 3))
                ):
                    weight = z * z
                    if field == 0:
                        weight /= r * r
                    elif field == 1:
                        weight = s * s
                    elif field == 4 or field == 5:
                        weight = zh * s * s / r
                    out[field, ir, ix, iy] = weight * (
                        state.einstein[ir, ix, iy, a, b] - state.deturck_term[ir, ix, iy, a, b]
                    )
                out[7, ir, ix, iy] = zh * zh / r * state.maxwell[ir, ix, iy]
            for side in range(2):
                iy = 0 if side == 0 else ny - 1
                if half and side == 0:
                    for field in range(8):
                        scale = 1 / zh if field == 4 or field == 5 else 1.0
                        if field == 5 or field == 6:
                            out[field, ir, ix, iy] = scale * nodal[field, ir, ix, iy]
                        else:
                            out[field, ir, ix, iy] = scale * derivatives[field, 2, ir, ix, iy]
                    continue
                normal = (-1 if side == 0 else 1) / np.sqrt(state.inverse[ir, ix, iy, 3, 3])
                gamma = state.connection[ir, ix, iy]
                out[0, ir, ix, iy] = -z / (r * r) * normal * gamma[3, 0, 0]
                out[1, ir, ix, iy] = -z / (zh * zh) * normal * gamma[3, 2, 2]
                out[2, ir, ix, iy] = -z * normal * gamma[3, 1, 1]
                out[3, ir, ix, iy] = L * L / (zh * s * s) * state.deturck[ir, ix, iy, 3]
                out[4, ir, ix, iy] = -z / (zh * r) * normal * gamma[3, 2, 1]
                out[5, ir, ix, iy] = nodal[5, ir, ix, iy] / zh
                out[6, ir, ix, iy] = nodal[6, ir, ix, iy]
                flux = 0 * normal
                for a in range(1, 4):
                    flux += (
                        state.inverse[ir, ix, iy, 3, a] * state.potential_first[ir, ix, iy, a, 0]
                    )
                flux *= normal * state.inverse[ir, ix, iy, 0, 0]
                out[7, ir, ix, iy] = L**3 * zh * zh / z**3 * flux
    for field in range(8):
        scale = 1 / zh if field == 4 or field == 5 else 1.0
        for ix in range(nx):
            for iy in range(ny):
                out[field, -1, ix, iy] = scale * nodal[field, -1, ix, iy]


@njit(cache=True)
def _match_into(
    fields,
    rows,
    V,
    W,
    R,
    Y,
    radial_interfaces,
    transverse_interfaces,
    zh,
    radial_face,
    transverse_face,
):
    nf, nr, nx, ny = fields.shape
    for face in range(len(transverse_interfaces)):
        j, k = transverse_interfaces[face]
        for field in range(nf):
            scale = 1 / zh if field == 4 or field == 5 else 1.0
            for derivative in range(2):
                matrix = W if derivative == 0 else Y
                for ir in range(nr):
                    for ix in range(nx):
                        value = 0 * fields[field, 0, 0, 0]
                        for iy in range(ny):
                            value += fields[field, ir, ix, iy] * (matrix[j, iy] - matrix[k, iy])
                        radial_face[ir, ix] = value
                target = j if derivative == 0 else k
                for ir in range(nr - 1):
                    for ix in range(nx):
                        value = 0 * fields[field, 0, 0, 0]
                        for q in range(nr):
                            value += V[ir, q] * radial_face[q, ix]
                        rows[field, ir, ix, target] = scale * value
    for face in range(len(radial_interfaces)):
        j, k = radial_interfaces[face]
        for field in range(nf):
            scale = 1 / zh if field == 4 or field == 5 else 1.0
            for derivative in range(2):
                matrix = V if derivative == 0 else R
                for ix in range(nx):
                    for iy in range(ny):
                        value = 0 * fields[field, 0, 0, 0]
                        for ir in range(nr):
                            value += (matrix[j, ir] - matrix[k, ir]) * fields[field, ir, ix, iy]
                        transverse_face[ix, iy] = value
                target = j if derivative == 0 else k
                for ix in range(nx):
                    for iy in range(ny):
                        value = 0 * fields[field, 0, 0, 0]
                        for q in range(ny):
                            value += transverse_face[ix, q] * W[iy, q]
                        rows[field, target, ix, iy] = scale * value


@njit(cache=True)
def _l2_norm(values):
    total = 0.0
    for value in values:
        total += value * value
    return np.sqrt(total)
