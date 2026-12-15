"""Stream the static Einstein–Maxwell equations through per-thread tensor buffers."""

from typing import NamedTuple

import numpy as np
from numba import get_num_threads

from .grid import ScalarDerivatives3D
from .pointwise import evaluate_residual, reference_radial, reference_workspace
from .reference import RNReference
from .static_metric import MetricJets, MetricJetScratch
from .static_tensors import StaticScratch, StaticTensors


class MetricWorkspace(NamedTuple):
    """Store real field derivatives and one metric per thread."""

    nodal: np.ndarray
    derivatives: tuple
    derivative_values: np.ndarray
    differentiation_scratch: np.ndarray
    flat: MetricJets
    jet_scratch: MetricJetScratch

    @classmethod
    def workspace(cls, grid, dtype=float):
        shape = (len(grid.r), len(grid.x), len(grid.y))
        derivative_values = np.empty((8, 9, *shape))
        return cls(
            np.empty((8, *shape)),
            tuple(ScalarDerivatives3D(*derivative_values[field]) for field in range(8)),
            derivative_values,
            np.empty(shape),
            MetricJets.workspace(get_num_threads(), dtype),
            MetricJetScratch.workspace(dtype),
        )


class DisplacementBulk:
    """Reuse tensor buffers at a fixed mapped RN reference."""

    def __init__(self, grid, parameters, *, linearization=True, metric_workspaces=None):
        self.grid, self.parameters = grid, parameters
        self.reference = RNReference.from_parameters(parameters)
        count = get_num_threads()
        self.real = StaticTensors.workspace(count)
        self.complex = StaticTensors.workspace(count, complex) if linearization else None
        self.real_scratch = StaticScratch.workspace()
        self.complex_scratch = StaticScratch.workspace(complex) if linearization else None
        if metric_workspaces is not None:
            self.real_metric, self.complex_metric = metric_workspaces
        else:
            self.real_metric = MetricWorkspace.workspace(grid)
            self.complex_metric = (
                MetricWorkspace.workspace(grid, complex) if linearization else None
            )
        self.radial_start = grid.interior.indices(len(grid.r))[0]
        self.height_second, self.height_third = np.empty_like(grid.h), np.empty_like(grid.h)
        np.matmul(grid.Dx, grid.dh, out=self.height_second)
        np.matmul(grid.Dx, self.height_second, out=self.height_third)
        self.geometry = None
        self.reference_polynomial = None
        if grid.warp_roughness:
            from .warped import height_jets

            self.geometry = height_jets(grid, self.reference.zh)
        self.radial_reference, self.radial_first = reference_radial(
            grid, self.reference, self.parameters
        )
        if self.geometry is not None:
            from .warped import reference_polynomials

            self.reference_polynomial = reference_polynomials(
                self.radial_reference, self.radial_first, self.geometry, grid.r
            )
        self.reference_work = reference_workspace()

    def residual_into(self, fields, rows):
        self.differentiate_fields(fields)
        self._evaluate_streamed(self.real_metric, rows)

    def differentiate_fields(self, fields, workspace=None):
        """Evaluate nodal fields and their derivatives."""
        if workspace is None:
            workspace = self.real_metric
        for value, derivative, nodal in zip(fields, workspace.derivatives, workspace.nodal):
            self.grid.differentiate_into(
                value, derivative, scratch=workspace.differentiation_scratch, nodal=nodal
            )
        return workspace

    def linearized_residual_into(self, direction, rows):
        """Add the imaginary direction to the real metric derivatives at each point."""
        self.differentiate_fields(direction, workspace=self.complex_metric)
        self._evaluate_streamed(self.complex_metric, rows, background=self.real_metric)

    def freeze_linearization(self, fields):
        """Cache the real background for split Jacobian products."""
        self.differentiate_fields(fields)

    def _evaluate_streamed(self, workspace, rows, *, background=None):
        p, reference, grid = self.parameters, self.reference, self.grid
        is_complex = background is not None
        evaluate_residual(
            grid.r,
            grid.y,
            grid.h,
            grid.dh,
            self.height_second,
            self.height_third,
            workspace.nodal,
            workspace.derivative_values,
            self.radial_start,
            reference.zh,
            reference.Q2,
            p.mu,
            p.L,
            p.kappa2 / p.gF2,
            workspace.flat,
            workspace.jet_scratch,
            self.complex if is_complex else self.real,
            self.complex_scratch if is_complex else self.real_scratch,
            self.radial_reference,
            self.radial_first,
            *self.reference_work,
            grid.half,
            rows,
            self.geometry,
            self.reference_polynomial,
            None if background is None else background.nodal,
            None if background is None else background.derivative_values,
        )
