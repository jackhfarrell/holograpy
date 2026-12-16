"""Steady-state costs on a fixed RN sample and the wall-slice mesh."""

import argparse
import json
import os
from pathlib import Path
from timeit import repeat


def array_bytes(obj, seen=None):
    """Count distinct backing arrays reachable from the operator, including views once."""
    import numpy as np

    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        if isinstance(obj.base, np.ndarray):
            return array_bytes(obj.base, seen)
        return obj.nbytes
    if isinstance(obj, dict):
        obj = obj.values()
    elif not isinstance(obj, (tuple, list)):
        return array_bytes(vars(obj), seen) if hasattr(obj, "__dict__") else 0
    return sum(array_bytes(v, seen) for v in obj)


def measure(*, contractions=False):
    import numba
    import numpy as np
    from run import ROOT

    import holograpy as hp
    from holograpy.spectral import (
        _charged,
        _maxwell,
        _stokes,
        _tensor_reference,
        static_metric,
        static_tensors,
    )
    from holograpy.spectral.equilibrium import ChannelProblem, Fields
    from holograpy.spectral.grid import transfer_fields
    from holograpy.spectral.reference import BackgroundData
    from holograpy.spectral.validation import physical_diagnostics, refined_grid

    data = dict(threads=numba.get_num_threads(), source=hp.KERNEL_SOURCE_DIGEST, seconds={})

    def time(name, function, number=1):
        function()
        samples = repeat(function, number=number, repeat=5)
        data["seconds"][name] = [x / number for x in samples]
        print(name, round(np.median(samples) * 1000 / number, 4), flush=True)

    if contractions:
        from contractions import measure_contractions

        measure_contractions(time)
        return data

    background = hp.load_background(ROOT / "examples/data/wall-slice.npz")
    grid, parameters, reference = (
        background.grid,
        background.parameters,
        background.problem.reference,
    )
    bulk_fields = background.fields.bulk
    rng = np.random.default_rng(123)
    direction = rng.standard_normal(bulk_fields.size)
    result = np.empty_like(direction)
    options = {"batched_jets": True} if hasattr(static_metric, "static_metric_jets") else {}
    operator = ChannelProblem(grid, parameters, **options)
    operator.set_linearization(bulk_fields)
    time("reference_and_workspace", lambda: ChannelProblem(grid, parameters, **options), 3)
    time("differentiate", lambda: grid.differentiate(bulk_fields[0]), 10)
    time("residual", lambda: operator.residual_into(bulk_fields, result))
    time("jvp", lambda: operator.jvp_into(direction, result))
    data["operator_mib"] = array_bytes(operator) / 2**20
    print("operator MiB", data["operator_mib"])
    operator = None
    fine = refined_grid(grid, increment=3)
    time("transfer", lambda: transfer_fields(grid, bulk_fields, fine))
    for name, problem, fields in (
        ("original", background.problem, background.fields),
        (
            "enriched",
            BackgroundData(fine, parameters, reference),
            Fields(transfer_fields(grid, bulk_fields, fine)),
        ),
    ):
        time(name, lambda: physical_diagnostics(problem, fields, radial_rows=2))

    stokes = _stokes.HorizonStokes(
        background.problem, background.fields, longitudinal_points=17, transverse_intervals=24
    )
    x = rng.standard_normal(stokes.size)
    time("stokes", lambda: stokes.apply(x), 50)
    transport_grid, bulk = _maxwell._transport_geometry(
        background.problem, background.fields, 20, 24, 17
    )
    charged = _charged.ChargedStreamProblem(background.problem, transport_grid, bulk)
    if hasattr(static_metric, "static_metric_jets"):
        coefficients = _maxwell._coefficients
        curvature = _tensor_reference._geometry
    else:
        coefficients = _maxwell._maxwell_coefficients
        curvature = _tensor_reference.spacetime_curvature
    neutral = _maxwell.BulkStreamProblem(
        transport_grid, coefficients(background.problem, transport_grid, bulk)
    )
    streams = rng.standard_normal(charged.shape)
    time("neutral_stream", lambda: neutral.rows(streams[0]), 50)
    time("charged_stream", lambda: charged.rows(streams), 30)

    n = 4096
    r = np.linspace(0.05, 0.95, n)
    if hasattr(static_metric, "static_metric_jets"):
        a = np.zeros(1)
        v, dv = np.zeros((8, n, 1, 1)), np.zeros((8, 9, n, 1, 1))
        jets = static_metric.MetricJets.workspace(n)
        scratch = static_metric.MetricJetScratch.workspace()
        tensors = static_tensors.StaticTensors.workspace(n)
        work = static_tensors.StaticScratch.workspace()
        reference_connection = np.zeros((n, 4, 4, 4))
        reference_gradient = np.zeros((n, 4, 4, 4, 4))
        time(
            "metric",
            lambda: static_metric.static_metric_jets(
                r,
                a,
                a + 1,
                a,
                a,
                a,
                v,
                dv,
                0,
                reference.zh,
                reference.Q2,
                parameters.mu,
                parameters.L,
                jets,
                scratch,
            ),
            5,
        )
        time(
            "tensors",
            lambda: static_tensors.static_tensors(
                *jets,
                reference_connection,
                reference_gradient,
                parameters.L,
                parameters.kappa2 / parameters.gF2,
                tensors,
                work,
            ),
            5,
        )
        metric, first, second = jets[:3]
    else:
        from point_kernels import measure_points

        metric, first, second = measure_points(time, r, reference, parameters)
    metric_hessian = np.zeros((n, 4, 4, 4, 4))
    metric_hessian[:, 1:, 1:] = second
    time("numpy_geometry", lambda: curvature(metric, first, metric_hessian))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--contractions", action="store_true", help="isolate the RN map and Ricci tensor"
    )
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["NUMBA_NUM_THREADS"] = str(args.threads)
    args.output.mkdir(exist_ok=True, parents=True)
    name = "contractions" if args.contractions else "kernels"
    data = measure(contractions=args.contractions)
    (args.output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
