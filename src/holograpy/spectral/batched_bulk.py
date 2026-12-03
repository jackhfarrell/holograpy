"""Reuse derivative buffers across radial patches.

To save memory, we recompute the background derivatives for each Jacobian product. The last
PDE row of each patch is still replaced by matching or boundary conditions.
"""

from copy import copy

import numpy as np

from ._bulk import DisplacementBulk, MetricWorkspace
from .grid import ScalarDerivatives3D
from .reference import RNReference


def _panel_grid(grid, selected):
    local = copy(grid)
    local.r = grid.r[selected]
    local.Dr = grid.Dr[selected, selected]
    local.Drr = grid.Drr[selected, selected]
    local.interior = slice(None, -1)
    local.radial_bounds = np.tile(np.array([0, len(local.r)], dtype=np.int64), (len(local.r), 1))
    local.radial_interfaces = np.empty((0, 2), dtype=np.int64)
    matrices = list(grid.real_matrices)
    for index in (0, 2, 3):
        matrices[index] = np.ascontiguousarray(matrices[index][selected, selected])
    local.real_matrices = tuple(matrices)
    local.complex_matrices = tuple(np.asarray(m, dtype=complex) for m in matrices)
    return local


def _workspace_view(work, count):
    jets = work.derivative_values[:, :, :count]
    return work._replace(
        nodal=work.nodal[:, :count],
        derivative_values=jets,
        derivatives=tuple(ScalarDerivatives3D(*jets[field]) for field in range(8)),
        differentiation_scratch=work.differentiation_scratch[:count],
    )


class BatchedDisplacementBulk:
    """Evaluate one modal patch at a time using shared derivative buffers.

    This needs a streaming modal grid and real split Jacobian products, and the frozen state
    must stay unchanged until the next freeze call.
    """

    def __init__(
        self,
        grid,
        parameters,
        *,
        linearization=True,
        harmonic_jvp=True,
        streaming=True,
        split_jvp=True,
    ):
        if not streaming or (linearization and not split_jvp):
            raise ValueError("Batched jets require streaming real/split operators")
        if not hasattr(grid, "radial_bounds"):
            raise ValueError("Batched jets require independent radial modal panels")
        self.grid, self.parameters = grid, parameters
        self.reference = RNReference.from_parameters(parameters)
        self.current = None
        selections = [slice(int(a), int(b)) for a, b in np.unique(grid.radial_bounds, axis=0)]
        largest = max(selections, key=lambda s: s.stop - s.start)
        template = _panel_grid(grid, largest)
        shape = (len(template.r) - 1, len(grid.x), len(grid.y))
        real = MetricWorkspace.workspace(template, shape, streaming=True)
        direction = (
            MetricWorkspace.workspace(template, shape, complex, streaming=True, field_dtype=float)
            if linearization
            else None
        )
        self.jet_storage_bytes = sum(
            w.nodal.nbytes + w.derivative_values.nbytes + w.differentiation_scratch.nbytes
            for w in (real, direction)
            if w is not None
        )
        self.panels = []
        for selected in selections:
            local = _panel_grid(grid, selected)
            count = len(local.r)
            block = DisplacementBulk(
                local,
                parameters,
                linearization=linearization,
                harmonic_jvp=harmonic_jvp,
                streaming=True,
                split_jvp=split_jvp,
                metric_workspaces=(
                    _workspace_view(real, count),
                    _workspace_view(direction, count) if direction is not None else None,
                ),
            )
            self.panels.append((selected, block))

    def residual_into(self, fields, rows):
        """Fill the equations a radial patch at a time."""
        if np.iscomplexobj(fields):
            raise ValueError("Batched residuals require real fields. Use the split JVP")
        for selected, block in self.panels:
            block.residual_into(fields[:, selected], rows[:, selected])
        return rows

    def freeze_linearization(self, fields):
        """Hold a real field state for later Jacobian products."""
        self.current = fields

    def linearized_residual_into(self, direction, rows):
        """Apply the frozen Jacobian in radial batches."""
        if self.current is None:
            raise ValueError("Freeze a background before evaluating its split JVP")
        for selected, block in self.panels:
            block.freeze_linearization(self.current[:, selected])
            block.linearized_residual_into(direction[:, selected], rows[:, selected])
        return rows
