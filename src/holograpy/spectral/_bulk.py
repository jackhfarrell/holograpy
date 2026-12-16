"""Differentiate modal fields on one radial patch at a time."""

import numpy as np

from . import layout
from .pointwise import EquilibriumGeometry, evaluate_equilibrium_panel


def allocate_derivative_panel(grid):
    """Allocate a flat derivative buffer large enough for any single radial patch."""
    largest = max(s.stop - s.start for s in grid.radial.patches)
    return np.empty(
        layout.FIELD_COUNT * layout.COMPONENT_COUNT * largest * len(grid.x) * len(grid.y)
    )


def differentiate_radial_patch(grid, coefficients, patch, storage):
    """Evaluate the fields and derivatives in a contiguous slice of the panel buffer.

    :param grid: Modal equilibrium grid.
    :param coefficients: Modal fields on all patches.
    :param patch: Radial slice to differentiate.
    :param storage: Reusable real buffer for one panel.
    :returns: View of the workspace indexed by field, derivative, r, x and y.
    """
    radial_count = patch.stop - patch.start
    shape = (radial_count, len(grid.x), len(grid.y))
    derivatives = storage[: layout.FIELD_COUNT * layout.COMPONENT_COUNT * np.prod(shape)].reshape(
        layout.FIELD_COUNT, layout.COMPONENT_COUNT, *shape
    )
    scratch = np.empty(shape)
    for field_coefficients, field in zip(coefficients[:, patch], derivatives):
        grid.differentiate_into(
            field_coefficients,
            layout.ScalarDerivatives3D(*field[1:]),
            scratch=scratch,
            nodal=field[0],
            patch=patch,
        )
    return derivatives


class BulkOperator:
    """Keep the affine reference fixed and recycle the two real derivative panels."""

    def __init__(self, problem):
        """Prepare the fixed reference and select rows away from patch joins."""
        self.grid = grid = problem.grid
        self.geometry = EquilibriumGeometry.from_problem(problem)
        self.panels = []
        # Matching replaces both copies of each join, but the audit still visits them
        for patch in grid.radial.patches:
            active = np.arange(int(patch.start > 0), patch.stop - patch.start - 1)
            self.panels.append((patch, active))
        self.transverse = np.delete(np.arange(len(grid.y)), grid.transverse.interfaces.ravel())
        self.derivative_storage = allocate_derivative_panel(grid)
        self.background_storage = None

    def apply(self, fields, rows, iterate=None):
        """Evaluate the bulk, wall and AdS rows patch by patch.

        :param fields: Modal coefficients, or a perturbation for a Jacobian product.
        :param rows: Output array for the assembled equations, excluding interface matching.
        :param iterate: Linearization point, or ``None`` to evaluate the nonlinear residual.
        """
        grid = self.grid
        if iterate is not None and self.background_storage is None:
            self.background_storage = np.empty_like(self.derivative_storage)
        for patch, active in self.panels:
            derivatives = differentiate_radial_patch(grid, fields, patch, self.derivative_storage)
            background_derivatives = (
                None
                if iterate is None
                else differentiate_radial_patch(grid, iterate, patch, self.background_storage)
            )
            panel = rows[:, patch]
            panel_rows = panel if iterate is None else np.zeros(panel.shape, complex)
            evaluate_equilibrium_panel(
                self.geometry,
                derivatives,
                background_derivatives,
                patch.start,
                active,
                self.transverse,
                panel_rows,
            )
            if iterate is not None:
                np.multiply(panel_rows.imag, layout.INVERSE_STEP, out=panel)
        rows[:, -1] = derivatives[:, 0, -1]
        for field in layout.RADIAL_SHIFTS:
            rows[field, -1] /= self.geometry.zh
