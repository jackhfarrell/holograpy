"""Compiled static Einstein–Maxwell equations for a rough strip.

We keep the analytic metric derivatives in (r,x,y). Real and complex-step calls have
separate buffers, but each call overwrites the result of the previous call of its kind.
"""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from numba import get_num_threads

from ._tensor_reference import BulkState
from .grid import ScalarDerivatives3D
from .pointwise import evaluate_points, evaluate_residual, reference_radial, reference_workspace
from .reference import RNReference
from .static_metric import MetricJets, MetricJetScratch
from .static_tensors import StaticScratch, StaticTensors


class MetricWorkspace(NamedTuple):
    """Store nodal fields, derivatives and views of the metric arrays."""

    nodal: np.ndarray
    derivatives: tuple
    derivative_values: np.ndarray
    differentiation_scratch: np.ndarray
    flat: MetricJets
    shaped: MetricJets
    jet_scratch: MetricJetScratch

    @classmethod
    def workspace(cls, grid, point_shape, dtype=float, *, streaming=False, field_dtype=None):
        """Allocate fields on the nodal grid and metric arrays at the interior points.

        Each thread reuses one metric slot, and streaming also omits the metric outputs on the
        full grid. Setting field_dtype stores the field derivatives at a different precision.
        """
        field_dtype = dtype if field_dtype is None else field_dtype
        shape = (len(grid.r), len(grid.x), len(grid.y))
        flat = MetricJets.workspace(get_num_threads(), dtype, static=True)
        derivative_values = np.empty((8, 9, *shape), field_dtype)
        if streaming:
            shaped = MetricJets(
                np.empty((0, 4, 4), dtype),
                np.empty((0, 4, 4, 4), dtype),
                np.empty(0, dtype),
                np.empty((0, 4, 4), dtype),
                np.empty(0, dtype),
                np.empty(0, dtype),
            )
        else:
            shaped = MetricJets(
                np.empty((*point_shape, 4, 4), dtype),
                np.empty((*point_shape, 4, 4, 4), dtype),
                np.empty(0, dtype),
                np.empty((*point_shape, 4, 4), dtype),
                np.empty(0, dtype),
                np.empty(point_shape, dtype),
            )
        return cls(
            np.empty((8, *shape), field_dtype),
            tuple(ScalarDerivatives3D(*derivative_values[field]) for field in range(8)),
            derivative_values,
            np.empty(shape, field_dtype),
            flat,
            shaped,
            MetricJetScratch.workspace(dtype),
        )


class DisplacementBulk:
    """Reuse tensor buffers at a fixed mapped RN reference."""

    def __init__(
        self,
        grid,
        parameters,
        *,
        linearization=True,
        harmonic_jvp=False,
        streaming=False,
        split_jvp=False,
        metric_workspaces=None,
    ):
        if split_jvp and not (streaming and linearization):
            raise ValueError("Split real jets require streaming linearization")
        self.split_jvp = split_jvp
        self.streaming = streaming
        self.harmonic_jvp = harmonic_jvp
        self.grid, self.parameters = grid, replace(parameters)
        self.reference = RNReference.from_parameters(self.parameters)
        self.point_shape = (len(grid.r[grid.interior]), len(grid.x), len(grid.y))
        count = get_num_threads() if streaming else int(np.prod(self.point_shape))
        self.real = StaticTensors.workspace(count)
        self.complex = StaticTensors.workspace(count, complex) if linearization else None
        self.real_scratch = StaticScratch.workspace()
        self.complex_scratch = StaticScratch.workspace(complex) if linearization else None
        if metric_workspaces is not None:
            self.real_metric, self.complex_metric = metric_workspaces
        else:
            self.real_metric = MetricWorkspace.workspace(
                grid, self.point_shape, streaming=streaming
            )
            self.complex_metric = (
                MetricWorkspace.workspace(
                    grid,
                    self.point_shape,
                    complex,
                    streaming=streaming,
                    field_dtype=float if split_jvp else complex,
                )
                if linearization
                else None
            )
        self.radial_start = grid.interior.indices(len(grid.r))[0]
        self.height_second, self.height_third = np.empty_like(grid.h), np.empty_like(grid.h)
        np.matmul(grid.Dx, grid.dh, out=self.height_second)
        np.matmul(grid.Dx, self.height_second, out=self.height_third)
        self.real_state = None if streaming else self._state(self.real_metric, self.real)
        self.complex_state = (
            self._state(self.complex_metric, self.complex)
            if linearization and not streaming
            else None
        )
        self.geometry = None
        self.reference_polynomial = None
        if getattr(grid, "warp_roughness", False):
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
        self.complex_reference_work = reference_workspace() if linearization else None

    def evaluate(self, fields):
        """Evaluate the fields against the fixed reference metric.

        The next call with the same scalar type overwrites the returned tensors, and complex
        fields require linearization buffers.
        """
        if np.iscomplexobj(fields) and self.complex is None:
            raise ValueError("Complex evaluations require linearization workspaces")
        self._metric_derivatives(fields)
        return self.complex_state if np.iscomplexobj(fields) else self.real_state

    def _state(self, workspace, tensors):
        shape, jets = self.point_shape, workspace.shaped
        return BulkState(
            jets.metric,
            tensors.inverse.reshape(*shape, 4, 4),
            jets.first,
            tensors.connection.reshape(*shape, 4, 4, 4),
            tensors.deturck.reshape(*shape, 4),
            tensors.einstein.reshape(*shape, 4, 4),
            tensors.deturck_term.reshape(*shape, 4, 4),
            tensors.maxwell.reshape(shape),
            jets.potential_first,
        )

    def residual_into(self, fields, rows):
        """Fill the bulk and boundary rows."""
        if not self.streaming:
            raise ValueError("Use a streaming workspace for direct residual assembly")
        self._metric_derivatives(fields, rows=rows)
        return rows

    def differentiate_fields(self, fields, *, workspace=None):
        """Evaluate nodal fields and their derivatives."""
        if workspace is None:
            workspace = self.complex_metric if np.iscomplexobj(fields) else self.real_metric
        for value, derivative, nodal in zip(fields, workspace.derivatives, workspace.nodal):
            self.grid.differentiate_into(
                value, derivative, scratch=workspace.differentiation_scratch, nodal=nodal
            )
        return workspace

    def linearized_residual_into(self, direction, rows):
        """Add the imaginary direction to the real metric derivatives at each point."""
        if not self.split_jvp:
            raise ValueError("Construct with split_jvp=True for separate real jets")
        self.differentiate_fields(direction, workspace=self.complex_metric)
        self._evaluate_streamed(self.complex_metric, rows, background=self.real_metric)

    def freeze_linearization(self, fields):
        """Cache the real background for split Jacobian products."""
        self.differentiate_fields(fields)

    def _evaluate_streamed(self, workspace, rows, *, background=None):
        p, reference, grid = self.parameters, self.reference, self.grid
        is_complex = np.iscomplexobj(rows)
        refs = self.complex_reference_work if is_complex else self.reference_work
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
            *refs,
            grid.half,
            rows,
            self.geometry,
            self.reference_polynomial,
            None if background is None else background.nodal,
            None if background is None else background.derivative_values,
        )

    def _metric_derivatives(self, fields, rows=None):
        workspace = self.differentiate_fields(fields)
        p, reference, grid = self.parameters, self.reference, self.grid
        tensors = self.complex if np.iscomplexobj(fields) else self.real
        scratch = self.complex_scratch if np.iscomplexobj(fields) else self.real_scratch
        refs = self.complex_reference_work if np.iscomplexobj(fields) else self.reference_work
        shaped = workspace.shaped
        if self.streaming:
            self._evaluate_streamed(workspace, rows)
            return shaped
        evaluate_points(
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
            tensors,
            scratch,
            self.radial_reference,
            self.radial_first,
            *refs,
            shaped.metric.reshape(-1, 4, 4),
            shaped.first.reshape(-1, 4, 4, 4),
            shaped.potential_first.reshape(-1, 4, 4),
            shaped.volume.ravel(),
            self.geometry,
            self.reference_polynomial,
            self.harmonic_jvp and np.iscomplexobj(fields),
        )
        return shaped
