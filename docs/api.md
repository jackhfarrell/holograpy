# API reference

The examples use `import holograpy as hp`. The [guide](README.md) shows these calls working together.

## Geometry and mesh

| Call | Behavior |
| --- | --- |
| `hp.Wall(mean, cosines=(), sines=())` | Mean position and Fourier coefficients in units of length, starting from the fundamental mode. |
| `hp.Channel(length, lower, upper)` | Period and two walls with opposite means. `channel.width` is their difference. |
| `hp.Channel.mirrored(length, upper)` | Reflects the upper wall across $y=0$. The solver then uses the half strip. |
| `hp.Mesh(...)` | Radial and transverse orders and patch breaks, and `nx` longitudinal Fourier points. `half=False` forces the full strip. |
| `hp.Mesh.near_wall(channel, order=..., nx=..., T=None)` | Patches clustered near the walls and the AdS boundary. Given `T`, wide channels also get patches on the thermal length scale. |

## Equilibrium

```python
hp.solve_background(
    channel, *, T, mu=0.0, kw=0.0, mesh=hp.Mesh(), seed=None,
    L=1.0, kappa2=0.5, gF2=1.0,
    tolerance=1e-8, restart=25, cycles=3, max_steps=12, recycled=False, callback=None,
)
```

Returns a `Background`. `T>0`, `mu`, and `kw` are inverse lengths. `L` is the AdS radius, `kappa2` the gravitational coupling $\kappa^2$, and `gF2` the Maxwell coupling.

`seed` is an earlier `Background` or the path to its checkpoint. Its mesh must have the same mean width and the same half- or full-strip layout. If the period changes, the new mesh must keep or split the patches of the old one.

The solver stops when the largest residual falls below `tolerance` or after `max_steps` Newton steps. Each linear solve uses at most `cycles` GMRES cycles of `restart` directions. `recycled=True` selects the solver with a recycled preconditioner, and `callback`, if given, runs after each accepted Newton step.

| Attribute or method | Meaning |
| --- | --- |
| `converged` | Whether Newton reached its tolerance. `None` if a checkpoint has no record of it. |
| `accepted`, `require_accepted()` | Whether the solve also passed the physical checks. `require_accepted()` returns the background or raises `ValueError`. |
| `diagnostics`, `history`, `audit()` | The recorded checks (including `root_reason`, `root_residual`, and `dense["einstein_max"]`), the Newton history, and a fresh evaluation of the checks from the fields. |
| `wall_scalar(side)` | The wall scalar on the lower (`side=0`) or upper (`side=-1`) wall: its horizon gradient, junction stress, and residual. |
| `save(path)`, `hp.load_background(path)` | Write or read the fields, diagnostics, and history as a NumPy checkpoint. |
| `parameters`, `grid` | The `hp.Parameters` of the solve and the collocation grid. |
| `mean_charge_density()` | The total conserved charge of the accepted background, divided by its projected area, which is the period times the mean channel width. |

`hp.Parameters` holds the physical scales, and `hp.RNReference.from_parameters(parameters)` gives the planar Reissner–Nordström reference at the same `T` and `mu`.

## Transport

Every solver requires an accepted background. Its grid is independent of the equilibrium mesh, so it can be refined without solving the equilibrium again.

| Call | Outputs |
| --- | --- |
| `hp.neutral_current(background, drive=1.0, ...)` | At neutrality, `cartesian_current` at the boundary and `section_current` at each radial and longitudinal point. Valid when `converged` is true. |
| `hp.charged_current(background, drive=1.0, ...)` | At finite density and zero thermal drive, `cartesian_current` and `cartesian_heat_current` at the boundary, and both section fluxes at each radial and longitudinal point, from the coupled bulk response. `converged` checks the collocation solves. Only refining the transport grid checks the spatial profiles. |
| `hp.driven_current(background, drive=1.0, ...)` | In a charged channel at zero thermal drive, `current` and `heat_current` on the horizon with their stream functions, and `current_variation`, `wall_leakage`, and `power_mismatch`. Valid when `info == 0`. Raises `ValueError` for a charged straight strip, which has no finite steady response. `hp.fixed_current` is the same function. |
| `hp.horizon_transport(background, nx=33, ny=90, rtol=1e-12)` | Profiles at unit velocity flux and at unit electric flux, each with the longitudinal velocity and the relative current. Raises `RuntimeError` if conjugate gradients fail. |

## Planar response

`hp.planar_response(wave, orders=(20, 16, 12), chemical_potential=0.5, *, audit=False, radial=False)` computes the response of a clean brane to a sinusoidal boundary perturbation. It takes `wave=q/T` and `chemical_potential=mu/T`, and it returns `S_over_eta`, its viscous and electrical parts, and `residual_max`. `audit=True` also checks the equations between collocation points, and `radial=True` keeps the radial coefficients.

At neutrality, `hp.neutral_profile(wave, depth)` evaluates the independent master field at the given radial depths.

## Kernel cache

holograpy compiles its kernels with Numba and caches them under the user cache directory, or under `NUMBA_CACHE_DIR` if that is set. The cache folder is named after `hp.KERNEL_SOURCE_DIGEST`, a SHA-256 hash of the package's Python and C++ sources, so editing either source changes the cache key. The digest can label results by their solver source, although it does not identify an independently built C++ library or its compiler flags.

## Experimental C++ assembly

Run `./scripts/build-native` from the repository root to build the experimental C++ assembly library on macOS or Linux. The script uses `c++` by default, and `CXX` can select another C++17 compiler.

```sh
./scripts/build-native
```

Pass a command to the script to build and enable the library for that command in one step.

```sh
./scripts/build-native python examples/sinusoidal_channel.py
```

To reuse the built library across several runs in the same shell, set `HOLOGRAPY_CPP_RN_ASSEMBLY="$PWD/build/rn_assembly.so"` and export it before running `hp.solve_background`.

During preconditioner setup, the library builds the real bulk coefficients $A_0$, $A_1$, and $A_2$ of the Fourier strip matrix $A(k) = A_0 + ikA_1 - k^2A_2$, after which Python supplies the boundary and patch interface rows and the usual sparse factorization proceeds. This targets the one-time setup for each background solve, while subsequent preconditioner applications use the resulting factors.

Python assembly remains the default, and it also handles custom coefficient data or clean RN coefficients and stencil weights that the kernel cannot use. The library is loaded from the specified path, so a missing library or symbol raises an error, and the library must be rebuilt after C++ source changes. To time a complete solve through its acceptance checks, use the charged narrow-channel equilibrium from `examples/plot_bulk_metric.py` before sampling or plotting the metric.
