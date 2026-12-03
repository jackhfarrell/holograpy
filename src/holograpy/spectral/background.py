"""Read and write spectral equilibrium checkpoints."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .equilibrium import ChannelProblem, Fields
from .grid import make_grid
from .parameters import Parameters


def save_background(path, problem, fields, report, history=None, *, compressed=True):
    """Save a periodic modal background and its diagnostics as a NumPy archive."""
    g = problem.grid
    metadata = dict(
        format_version=1,
        wall_source="chi=kw*x" if problem.parameters.kw else None,
        parameters=asdict(problem.parameters),
        width=g.width,
        length=g.length,
        deformation=0.0,
        nx=len(g.x),
        half=g.half,
        radial_orders=g.channel.radial_intervals,
        radial_breaks=g.channel.radial_breaks,
        transverse_orders=g.full_channel.transverse_intervals,
        transverse_breaks=g.full_channel.transverse_breaks,
        width_cosines=g.width_cosines,
        width_sines=g.width_sines,
        center_cosines=g.center_cosines,
        center_sines=g.center_sines,
        warp_roughness=g.warp_roughness,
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
        history=np.asarray(history) if history is not None else [],
    )


def load_background(path, *, operators=True, with_report=False):
    """Return the problem and fields saved in a background archive.

    With operators=False, we load the geometry and fields without building the Newton
    operator, which is enough for plotting or DC transport.
    """
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        extras = ()
        if with_report:
            diagnostics = json.loads(str(saved["diagnostics"])) if "diagnostics" in saved else {}
            history = saved["history"] if "history" in saved else np.empty(0)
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
    if fields.bulk.shape != (8, len(grid.r), len(grid.x), len(grid.y)):
        raise ValueError("The checkpoint shape disagrees with its grid")
    if operators:
        problem = ChannelProblem(grid, parameters)
    else:
        from .reference import RNReference

        problem = SimpleNamespace(
            grid=grid, parameters=parameters, reference=RNReference.from_parameters(parameters)
        )
    return (problem, fields, *extras)
