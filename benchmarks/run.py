"""Run each workload in its own process, with one untimed warmup."""

import argparse
import gc
import json
import os
import platform
import resource
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "neutral",
    "charged",
    "ripple",
    "scalar",
    "recycled",
    "moving",
    "refined",
    "large",
    "neutral_flow",
    "charged_flow",
    "flux",
    "drive",
)


def workload(case):
    import numpy as np

    import holograpy as hp

    period = 2 * np.pi
    ripple = hp.Channel.mirrored(period, hp.Wall(1.25, (0.00125,)))
    if case == "neutral_flow":
        b = hp.solve_background(ripple, T=0.5).require_accepted()
        return lambda: hp.neutral_current(b, transverse_intervals=48, atol=1e-8)
    if case in ("charged_flow", "drive", "flux"):
        b = hp.load_background(ROOT / "examples/data/wall-slice.npz").require_accepted()
        if case == "flux":
            return lambda: hp.horizon_transport(b, nx=17, ny=24)
        if case == "drive":
            return lambda: hp.driven_current(b, longitudinal_points=17, transverse_intervals=24)
        return lambda: hp.charged_current(
            b, radial_intervals=20, longitudinal_points=17, transverse_intervals=24
        )

    if case == "continuation":
        seed = hp.load_background(ROOT / "examples/data/wall-slice.npz").require_accepted()
        channel = hp.Channel.mirrored(period, hp.Wall(6, (0.101,)))
        mesh = hp.Mesh.near_wall(channel, order=10, nx=17)
        return lambda: hp.solve_background(channel, T=0.5, mu=2.5, seed=seed, mesh=mesh)

    channel, mesh = ripple, hp.Mesh()
    mu = 0.0 if case in ("neutral", "ripple") else 0.2
    kw = 0.01 if case in ("scalar", "recycled") else 0.0
    if case in ("neutral", "charged"):
        channel = hp.Channel.mirrored(period, hp.Wall(1.25))
    if case == "moving":
        channel = hp.Channel(period, hp.Wall(-1.25, (0.001,)), hp.Wall(1.25, (0.001,)))
    if case == "refined":
        channel = hp.Channel.mirrored(period, hp.Wall(1.25, (0.025,)))
        mesh = hp.Mesh.near_wall(channel, order=6, nx=11)
    if case == "large":
        mesh = hp.Mesh(radial_orders=(12, 8, 8), transverse_orders=(8, 12, 12, 8), nx=65)
    return lambda: hp.solve_background(
        channel, T=0.5, mu=mu, kw=kw, mesh=mesh, recycled=case == "recycled"
    )


def observe(result, path):
    import numpy as np

    if hasattr(result, "history"):
        return dict(
            size=result.fields.bulk.size,
            newton=len(result.history),
            krylov=int(result.history[:, 2].sum()),
            history=result.history.tolist(),
            diagnostics=result.diagnostics,
            passed=result.accepted,
        )
    if hasattr(result, "profiles"):
        profiles = np.array(result.profiles)
        np.savez(path, profiles=profiles)
        s = result.horizon
        fluxes = []
        for v, j in profiles:
            fluxes.append(
                [
                    (s.root * v) @ s.grid.integration_weights,
                    (s.root * j + s.density * v) @ s.grid.integration_weights,
                ]
            )
        error = float(abs(np.array(fluxes) - np.eye(2)[..., None]).max())
        return dict(flux_error=error, passed=error < 1e-9)
    if hasattr(result, "section_current"):
        arrays = {"current": result.cartesian_current}
        obs = dict(current=result.section_current.mean(), passed=bool(result.converged))
        if hasattr(result, "section_heat_current"):
            arrays["heat"] = result.cartesian_heat_current
            obs.update(
                heat=result.section_heat_current.mean(),
                residual=result.residual_norm,
                horizon_residual=result.horizon.residual_norm,
            )
        else:
            obs.update(
                residual=result.bulk_residual_norm, horizon_residual=result.horizon_residual_norm
            )
    else:
        arrays = dict(current=result.current, heat=result.heat_current)
        obs = dict(
            passed=result.info == 0,
            residual=result.residual_norm,
            power_mismatch=result.power_mismatch,
            variation=result.current_variation,
            leakage=result.wall_leakage,
        )
    np.savez(path, **arrays)
    return obs


def measure(args):
    import numba
    import numpy as np
    import scipy

    import holograpy as hp
    from holograpy import transport
    from holograpy.spectral import _charged, _maxwell, _stokes, linalg
    from holograpy.spectral.equilibrium import ChannelProblem
    from holograpy.spectral.preconditioning import RNPreconditioner

    run = workload(args.case)
    counts, times = defaultdict(int), defaultdict(float)

    def wrap(owner, method, name, *, solver=False):
        original = getattr(owner, method)

        def measured(*a, **kw):
            if solver:
                callback = kw.get("callback")

                def count(x):
                    counts[name] += 1
                    if callback:
                        callback(x)

                kw["callback"] = count
                if method == "gmres":
                    kw["callback_type"] = "pr_norm"
            start = perf_counter()
            value = original(*a, **kw)
            times[name] += perf_counter() - start
            if not solver:
                counts[name] += getattr(value, "iterations", 1)
            return value

        setattr(owner, method, measured)

    wrap(ChannelProblem, "jvp_into", "jvp")
    wrap(ChannelProblem, "residual_into", "residual")
    wrap(RNPreconditioner, "__init__", "setup")
    wrap(RNPreconditioner, "precondition_into", "inverse")
    for owner in (
        _maxwell._RNPreconditioner,
        _maxwell._HorizonPreconditioner,
        _charged._PlanarInverse,
        _stokes._StokesPreconditioner,
    ):
        wrap(owner, "__init__", "transport_setup")
        wrap(
            owner,
            "apply" if owner is _charged._PlanarInverse else "apply_into",
            "transport_inverse",
        )
    for owner in (_charged, _maxwell, _stokes, transport, linalg):
        for method in ("cg", "gmres"):
            if hasattr(owner, method):
                wrap(owner, method, method, solver=True)
    for owner, method in ((_maxwell, "gmres_into"), (_stokes, "cg_into")):
        if hasattr(owner, method) and not hasattr(linalg, method.split("_")[0]):
            wrap(owner, method, method.split("_")[0])

    samples = []
    for _ in range(args.repeat + 1):
        gc.collect()
        counts.clear()
        times.clear()
        start = perf_counter()
        result = run()
        seconds = perf_counter() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        samples.append(
            dict(
                seconds=seconds,
                peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024),
                counts=dict(counts),
                times=dict(times),
            )
        )
        if len(samples) <= args.repeat:
            del result
    row = dict(
        case=args.case,
        threads=numba.get_num_threads(),
        source=hp.KERNEL_SOURCE_DIGEST,
        platform=platform.platform(),
        versions=[platform.python_version(), np.__version__, scipy.__version__, numba.__version__],
        warmup=samples[0]["seconds"],
        samples=samples[1:],
        **observe(result, args.output / (args.case + ".npz")),
    )
    (args.output / (args.case + ".json")).write_text(json.dumps(row, indent=2) + "\n")
    print(
        args.case,
        round(np.median([r["seconds"] for r in samples[1:]]), 4),
        row["passed"],
        samples[-1]["counts"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--case", choices=(*CASES, "continuation"))
    parser.add_argument(
        "--threads", type=int, default=1, help="Numba workers, with BLAS fixed at one"
    )
    parser.add_argument("--cold", action="store_true", help="measure first use in an empty cache")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for key in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["NUMBA_NUM_THREADS"] = str(args.threads)
    if args.cold:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=args.output) as cache:
            os.environ["NUMBA_CACHE_DIR"] = cache
            from numba.core.event import install_timer

            import holograpy as hp

            times = {}
            for case in ("ripple", "recycled", "neutral_flow", "drive", "moving"):
                elapsed = []
                start = perf_counter()
                with install_timer("numba:compile", elapsed.append):
                    workload(case)()
                times[case] = dict(compile=sum(elapsed), wall=perf_counter() - start)
            data = dict(source=hp.KERNEL_SOURCE_DIGEST, threads=args.threads, times=times)
            (args.output / "cold.json").write_text(json.dumps(data, indent=2) + "\n")
            print(times, flush=True)
    elif args.case:
        measure(args)
    else:
        for case in CASES:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--case", case], check=True)


if __name__ == "__main__":
    main()
