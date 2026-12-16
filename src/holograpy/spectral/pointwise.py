"""The static equations at one collocation point, in (t,x,r,y) order."""

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from . import layout
from .static_metric import SpatialJet, evaluate_static_metric
from .static_tensors import (
    add_einstein_maxwell_terms,
    compute_christoffel_symbols,
    compute_deturck_vector,
    compute_harmonic_ricci,
    compute_ricci_tensor,
    differentiate_christoffel_symbols,
    differentiate_inverse_metric,
    invert_static_metric,
)
from .warped import (
    planar_rn_geometry,
    pull_back_rn_connection,
    transverse_map_gradient,
    wall_profile_jets,
)


class EquilibriumGeometry(NamedTuple):
    r: np.ndarray
    y: np.ndarray
    wall_profiles: np.ndarray
    planar_factors: np.ndarray
    planar_connection: np.ndarray
    zh: float
    mu: float
    L: float
    coupling: float
    half: bool

    @classmethod
    def from_problem(cls, problem):
        """Precompute the reference geometry shared by all Newton panels."""
        grid, parameters, reference = problem.grid, problem.parameters, problem.reference
        return cls(
            grid.r,
            grid.y,
            wall_profile_jets(grid, reference.zh),
            *planar_rn_geometry(grid.r[:-1], reference, parameters.L),
            reference.zh,
            parameters.mu,
            parameters.L,
            parameters.kappa2 / parameters.gF2,
            grid.half,
        )


class PhysicalTensors(NamedTuple):
    metric: np.ndarray
    inverse: np.ndarray
    connection: np.ndarray
    deturck: np.ndarray
    einstein: np.ndarray
    maxwell: np.ndarray
    electric: np.ndarray
    volume: np.ndarray

    @classmethod
    def allocate(cls, n):
        """Allocate contiguous tensor storage for the independent physical audit."""
        return cls(*(np.empty((n,) + (4,) * rank) for rank in (2, 2, 3, 1, 2, 0, 1, 0)))


@njit(cache=True, inline="always")
def _field_component(derivatives, background, field, component, local_r, ix, iy):
    """Read a panel component with an optional complex-step perturbation.

    :param derivatives: Panel of modal field values and derivatives at the collocation nodes.
    :param background: Fixed Newton panel for a complex step, or ``None`` for a residual.
    :param field: Field index in checkpoint order.
    :param component: Value or derivative slot in the panel.
    :param local_r: Radial index within the patch.
    :param ix: Longitudinal index.
    :param iy: Transverse index.
    :returns: Real component or the perturbed complex value.
    """
    value = derivatives[field, component, local_r, ix, iy]
    if background is None:
        return value
    return background[field, component, local_r, ix, iy] + (1j * layout.COMPLEX_STEP) * value


@njit(cache=True)
def _spatial_jet(derivatives, background, field, local_r, ix, iy):
    """Permute the modal panel into the spatial order of the metric.

    :param derivatives: Values and derivatives in radial, longitudinal, transverse order.
    :param background: Fixed Newton panel for a complex step, or ``None`` for a residual.
    :param field: Field index in checkpoint order.
    :param local_r: Radial index within the patch.
    :param ix: Longitudinal index.
    :param iy: Transverse index.
    :returns: The scalar jet in (x, r, y) order.
    """
    return SpatialJet(
        _field_component(derivatives, background, field, layout.VALUE, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DX, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DR, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DY, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DXX, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DRX, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DXY, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DRR, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DRY, local_r, ix, iy),
        _field_component(derivatives, background, field, layout.DYY, local_r, ix, iy),
    )


@njit(cache=True)
def field_jets_at(derivatives, background, local_r, ix, iy):
    """Collect the eight field jets at one collocation point.

    :param derivatives: Panel of modal field values and derivatives at the collocation nodes.
    :param background: Fixed Newton panel for a complex step, or ``None`` for a residual.
    :param local_r: Radial index within the patch.
    :param ix: Longitudinal index.
    :param iy: Transverse index.
    :returns: Spatial jets in checkpoint order.
    """
    return (
        _spatial_jet(derivatives, background, layout.THETA, local_r, ix, iy),
        _spatial_jet(derivatives, background, layout.LOG_Z, local_r, ix, iy),
        _spatial_jet(derivatives, background, layout.LOG_X, local_r, ix, iy),
        _spatial_jet(derivatives, background, layout.LOG_Y, local_r, ix, iy),
        _spatial_jet(derivatives, background, layout.U, local_r, ix, iy),
        _spatial_jet(derivatives, background, layout.F, local_r, ix, iy),
        _spatial_jet(derivatives, background, layout.B, local_r, ix, iy),
        _spatial_jet(derivatives, background, layout.LOG_V, local_r, ix, iy),
    )


@njit(cache=True)
def assemble_wall_equations(
    rows, side, r, zh, L, fields, inverse, connection, deturck_vector, potential
):
    """Use K_ab = -n_y Gamma^y_ab and the outward electric flux on each brane.

    :param rows: Destination for the eight wall equations.
    :param side: Outward normal sign, negative below and positive above.
    :param r: Physical radial coordinate, from zero at the horizon to one at the boundary.
    :param zh: Reference horizon depth.
    :param L: AdS radius.
    :param fields: Spatial field jets in checkpoint order.
    :param inverse: Contravariant metric.
    :param connection: Christoffel symbols with the first index raised.
    :param deturck_vector: Contravariant DeTurck vector.
    :param potential: Electrostatic potential and its spatial derivatives.
    """
    s = 1 - r * r
    z = zh * s
    normal_y = side / np.sqrt(inverse[3, 3])
    rows[layout.THETA] = -z / (r * r) * normal_y * connection[3, 0, 0]
    rows[layout.LOG_Z] = -z / (zh * zh) * normal_y * connection[3, 2, 2]
    rows[layout.LOG_X] = -z * normal_y * connection[3, 1, 1]
    rows[layout.LOG_Y] = L * L / (zh * s * s) * deturck_vector[3]
    rows[layout.U] = -z / (zh * r) * normal_y * connection[3, 2, 1]
    rows[layout.F], rows[layout.B] = fields[layout.F].value / zh, fields[layout.B].value
    normal_flux = (
        inverse[3, 1] * potential.dx + inverse[3, 2] * potential.dr + inverse[3, 3] * potential.dy
    )
    rows[layout.LOG_V] = L**3 * zh * zh / z**3 * normal_y * inverse[0, 0] * normal_flux


@njit(cache=True)
def assemble_bulk_equations(rows, r, zh, einstein_tensor, maxwell_divergence):
    """Remove the known polar and conformal weights from the eight equations.

    :param rows: Destination for the eight scaled residuals.
    :param r: Physical radial coordinate, from zero at the horizon to one at the boundary.
    :param zh: Reference horizon depth.
    :param einstein_tensor: Covariant gauge-fixed Einstein residual.
    :param maxwell_divergence: Densitized Maxwell divergence.
    """
    s = 1 - r * r
    z = zh * s
    rows[layout.THETA] = z * z / (r * r) * einstein_tensor[0, 0]
    rows[layout.LOG_Z] = s * s * einstein_tensor[2, 2]
    rows[layout.LOG_X] = z * z * einstein_tensor[1, 1]
    rows[layout.LOG_Y] = z * z * einstein_tensor[3, 3]
    rows[layout.U] = zh * s * s / r * einstein_tensor[2, 1]
    rows[layout.F] = zh * s * s / r * einstein_tensor[2, 3]
    rows[layout.B] = z * z * einstein_tensor[1, 3]
    rows[layout.LOG_V] = zh * zh / r * maxwell_divergence


@njit(cache=True, parallel=True)
def evaluate_equilibrium_panel(
    geometry,
    derivatives,
    background,
    radial_offset,
    radial_indices,
    transverse_indices,
    rows,
    audit=None,
):
    """Evaluate the local tensors on one panel, including joins and walls during an audit.

    :param geometry: Fixed reference data and wall map for the channel.
    :param derivatives: Panel of modal field values and derivatives at the collocation nodes.
    :param background: Fixed Newton panel for a complex step, or ``None`` for a residual.
    :param radial_offset: Global index of the first radial row in this panel.
    :param radial_indices: Local radial indices selected for evaluation.
    :param transverse_indices: Transverse indices selected for evaluation.
    :param rows: Destination for the collocation equations.
    :param audit: Optional tensor buffers for the ungauged physical checks.
    """
    nx, ny = derivatives.shape[3], len(transverse_indices)
    if audit is not None:
        # Numba needs explicit output arrays to keep scalar writes inside prange
        maxwell, volumes, electric = audit.maxwell, audit.volume, audit.electric
    for point in prange(len(radial_indices) * nx * ny):
        local_r = radial_indices[point // (nx * ny)]
        ix, iy = (point // ny) % nx, transverse_indices[point % ny]
        ir = radial_offset + local_r
        r, zh = geometry.r[ir], geometry.zh
        fields = field_jets_at(derivatives, background, local_r, ix, iy)
        if audit is None and geometry.half and iy == 0:
            for field in range(layout.FIELD_COUNT):
                parity_row = (
                    fields[field].value
                    if field in layout.REFLECTION_ODD_FIELDS
                    else fields[field].dy
                )
                rows[field, local_r, ix, iy] = (
                    parity_row / zh if field in layout.RADIAL_SHIFTS else parity_row
                )
            continue

        # Fixed tensor shapes let Numba reuse storage across collocation points
        dtype = rows.dtype
        if audit is None:
            metric = np.empty((4, 4), dtype=dtype)
            inverse = np.empty((4, 4), dtype=dtype)
            connection = np.empty((4, 4, 4), dtype=dtype)
            deturck_vector = np.empty(4, dtype=dtype)
            einstein_tensor = np.zeros((4, 4), dtype=dtype)
        else:
            metric = audit.metric[point]
            inverse = audit.inverse[point]
            connection = audit.connection[point]
            deturck_vector = audit.deturck[point]
            einstein_tensor = audit.einstein[point]
            einstein_tensor.fill(0)
        metric_gradient = np.empty((4, 4, 4), dtype=dtype)
        metric_hessian = np.empty((3, 3, 4, 4), dtype=dtype)
        inverse_gradient = np.empty((4, 4, 4), dtype=dtype)
        lowered_connection = np.empty((4, 4, 4), dtype=dtype)
        reference_connection = np.empty((4, 4, 4))
        reference_gradient = np.empty((4, 4, 4, 4))
        map_gradient = transverse_map_gradient(geometry.wall_profiles[:, ir, ix], r, geometry.y[iy])
        potential, volume = evaluate_static_metric(
            fields,
            map_gradient,
            geometry.planar_factors[ir],
            r,
            geometry.mu,
            metric,
            metric_gradient,
            metric_hessian,
        )
        pull_back_rn_connection(
            geometry.planar_connection[ir], map_gradient, reference_connection, reference_gradient
        )
        invert_static_metric(metric, inverse)
        compute_christoffel_symbols(metric_gradient, inverse, lowered_connection, connection)
        compute_deturck_vector(inverse, connection, reference_connection, deturck_vector)
        if audit is None and (iy == 0 or iy == len(geometry.y) - 1):
            assemble_wall_equations(
                rows[:, local_r, ix, iy],
                -1 if iy == 0 else 1,
                r,
                zh,
                geometry.L,
                fields,
                inverse,
                connection,
                deturck_vector,
                potential,
            )
            continue

        raised_gradient = differentiate_inverse_metric(metric_gradient, inverse, inverse_gradient)
        if audit is None:
            compute_harmonic_ricci(
                metric,
                metric_gradient,
                metric_hessian,
                inverse,
                inverse_gradient,
                raised_gradient,
                lowered_connection,
                connection,
                reference_connection,
                reference_gradient,
                einstein_tensor,
            )
        else:
            connection_gradient = np.empty((4, 4, 4, 4))
            differentiate_christoffel_symbols(
                metric_gradient,
                metric_hessian,
                inverse,
                inverse_gradient,
                lowered_connection,
                connection_gradient,
            )
            compute_ricci_tensor(connection, connection_gradient, einstein_tensor)
        maxwell_divergence = add_einstein_maxwell_terms(
            metric,
            inverse,
            inverse_gradient,
            connection,
            potential,
            volume,
            geometry.L,
            geometry.coupling,
            einstein_tensor,
        )
        if audit is None:
            assemble_bulk_equations(
                rows[:, local_r, ix, iy], r, zh, einstein_tensor, maxwell_divergence
            )
        else:
            maxwell[point] = maxwell_divergence
            volumes[point] = volume
            electric[point, 0] = 0
            for k in range(1, 4):
                electric[point, k] = potential[k]
