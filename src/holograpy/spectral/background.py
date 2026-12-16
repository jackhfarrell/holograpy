"""Read and write spectral equilibrium checkpoints."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import layout
from .equilibrium import ChannelProblem, Fields
from .grid import make_grid
from .parameters import Parameters
from .reference import BackgroundData, RNReference


def save_background(path, problem, fields, report, history=None, *, compressed=True):
    """Save a periodic modal background and its diagnostics as a NumPy archive.

    :param path: Destination for the NumPy archive.
    :param problem: Equilibrium specifying the channel geometry, sources and reference brane.
    :param fields: Equilibrium fields in the modal basis.
    :param report: Serializable solver and physics diagnostics.
    :param history: Optional Newton history.
    :param compressed: Compress the arrays when writing the checkpoint.
    """
    grid = problem.grid
    metadata = dict(
        format_version=1,
        wall_source="chi=kw*x" if problem.parameters.kw else None,
        parameters=asdict(problem.parameters),
        width=grid.width,
        length=grid.length,
        deformation=0.0,
        nx=len(grid.x),
        half=grid.half,
        radial_orders=grid.radial.orders,
        radial_breaks=grid.radial.breaks,
        transverse_orders=grid.transverse_orders,
        transverse_breaks=grid.transverse_breaks,
        width_cosines=grid.width_cosines,
        width_sines=grid.width_sines,
        center_cosines=grid.center_cosines,
        center_sines=grid.center_sines,
        warp_roughness=grid.warp_roughness,
        corner_subtraction=None,
        equilibrium_operator=dict(type="collocation_v1"),
        field_representation="modal_fields_v1",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save = np.savez_compressed if compressed else np.savez
    save(
        path,
        bulk=fields.bulk,
        metadata=json.dumps(metadata),
        diagnostics=json.dumps(report),
        history=np.asarray(history) if history is not None else np.empty((0, 5)),
    )


def load_background(path, *, operators=True, with_report=False):
    """Restore a modal equilibrium from a NumPy archive.

    :param path: Path to the NumPy archive.
    :param operators: Build the equilibrium operator for subsequent Newton steps.
    :param with_report: Include saved diagnostics and history.
    :returns: Problem and fields, followed by diagnostics and history when requested.
    :raises ValueError: If the source, discretization or field shape is incompatible.
    """
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        extras = ()
        if with_report:
            diagnostics = json.loads(str(saved["diagnostics"])) if "diagnostics" in saved else {}
            history = saved.get("history")
            # Older checkpoints may omit the history or store an empty vector.
            if history is None or history.size == 0:
                history = np.empty((0, 5))
            extras = (diagnostics, history)
        source_parameters = dict(metadata["parameters"])
        if source_parameters.get("kw") and metadata.get("wall_source") != "chi=kw*x":
            raise ValueError("Unrecognized wall-scalar source prescription")
        parameters = Parameters(**source_parameters)
        operator = metadata.get("equilibrium_operator") or {}
        if (
            "discretization" in metadata
            or metadata.get("corner_subtraction")
            or metadata.get("field_representation", "modal_fields_v1") != "modal_fields_v1"
            or operator.get("type", "collocation_v1") != "collocation_v1"
            or metadata.get("deformation", 0.0) != 0.0
        ):
            raise ValueError("The checkpoint uses a discretization holograpy does not support")
        grid = make_grid(
            tuple(metadata["radial_orders"]),
            tuple(metadata["radial_breaks"]),
            tuple(metadata["transverse_orders"]),
            tuple(metadata["transverse_breaks"]),
            metadata["nx"],
            length=metadata["length"],
            width=metadata["width"],
            half=metadata["half"],
            width_cosines=metadata.get("width_cosines", ()),
            width_sines=metadata.get("width_sines", ()),
            center_cosines=metadata.get("center_cosines", ()),
            center_sines=metadata.get("center_sines", ()),
            warp_roughness=metadata.get("warp_roughness", False),
        )
        fields = Fields(np.ascontiguousarray(saved["bulk"]))
    if fields.bulk.shape != (layout.FIELD_COUNT, len(grid.r), len(grid.x), len(grid.y)):
        raise ValueError("The checkpoint shape disagrees with its grid")
    if operators:
        problem = ChannelProblem(grid, parameters)
    else:
        problem = BackgroundData(grid, parameters, RNReference.from_parameters(parameters))
    return (problem, fields, *extras)
