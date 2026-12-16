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

Returns a `Background`, which keeps the same geometry, physical parameters, reference, fields and diagnostics as a restored checkpoint, without the Newton work arrays. `T>0`, `mu`, and `kw` are inverse lengths. `L` is the AdS radius, `kappa2` the gravitational coupling $\kappa^2$, and `gF2` the Maxwell coupling.

`seed` is an earlier `Background` or the path to its checkpoint. Its mesh must have the same mean width and the same half- or full-strip layout. If the period changes, the new mesh must keep or split the patches of the old one.

Newton converges when the largest absolute assembled residual is at most `tolerance`, including at the initial fields or on the last of `max_steps` steps. Each linear solve uses at most `cycles` GMRES cycles of `restart` directions. With `recycled=True`, LGMRES retains up to three correction directions between cycles and Newton steps, within the same restart budget, and can try an inexact correction when it reaches the cycle limit. A restart of one leaves room only for a new direction.

Each row of `history` records the zero-based step index, the maximum absolute residual **before** the step, the total Arnoldi directions across cycles, including augmentation directions but excluding residual checks, the final linear residual in the L2 norm, and the accepted damping factor. A failed attempt has zero damping. If no step was attempted, the array has shape `(0, 5)`.

After each accepted step, `callback(iteration, maximum, iterations, damping, fields)` receives the maximum absolute residual **after** the step and the corresponding fields. The solver updates the fields in place, so copy `fields.bulk` if you need a snapshot.

| Attribute or method | Meaning |
| --- | --- |
| `fields.bulk`, `history` | Read-only modal coefficients and Newton history for a solved or loaded background. |
| `editable_copy()` | A writable copy of the coefficients on the same grid, with empty diagnostics and history. After editing, pass the copy as `seed` to `hp.solve_background` to obtain a new accepted solution. |
| `converged` | Whether Newton reached its tolerance. `None` if a checkpoint has no record of it. |
| `accepted`, `require_accepted()` | Whether the solve also passed the physical checks. `require_accepted()` returns the background or raises `ValueError`. |
| `diagnostics`, `history`, `audit()` | The recorded checks (including `root_reason`, `root_residual`, and `dense["einstein_max"]`), the Newton history, and a fresh evaluation of the checks from the fields. An audit leaves the recorded acceptance status unchanged. |
| `wall_scalar(side)` | The wall scalar on the lower (`side=0`) or upper (`side=-1`) wall: its horizon gradient, junction stress, and residual. |
| `save(path)`, `hp.load_background(path)` | Write or read the fields, diagnostics, and history as a NumPy checkpoint. |
| `parameters`, `grid` | The `hp.Parameters` of the solve and the collocation grid. |
| `mean_charge_density()` | The total conserved charge of the accepted background, divided by its projected area, which is the period times the mean channel width. |

`hp.Parameters` holds the physical scales, and `hp.RNReference.from_parameters(parameters)` gives the planar Reissner–Nordström reference at the same `T` and `mu`.

## Transport

Every transport solver requires an accepted background. The transport grid is independent of the equilibrium mesh, so it can be refined without solving the equilibrium again.

The equilibrium nodes `background.grid.r` omit the horizon. Both boundary solvers return `rho`, the squared radius $\rho=r^2$, including the horizon at zero and the AdS boundary at one. The stream arrays have axes `(rho, x, y)`, while the section currents have axes `(rho, x)`. For code that accesses a transport grid directly, `rho` and `D_rho` replace the former `r` and `Dr` attributes.

| Call | Outputs |
| --- | --- |
| `hp.neutral_current(background, drive=1.0, ...)` | At neutrality, `cartesian_current` at the boundary and `section_current` at each radial and longitudinal point. Valid when `converged` is true. |
| `hp.charged_current(background, drive=1.0, ...)` | At finite density and zero thermal drive, `cartesian_current` and `cartesian_heat_current` at the boundary, and both section fluxes at each radial and longitudinal point, from the coupled bulk response. `converged` checks the collocation solves. Only refining the transport grid checks the spatial profiles. |
| `hp.driven_current(background, drive=1.0, ...)` | In a charged channel at zero thermal drive, `current` and `heat_current` on the horizon with their stream functions, and `current_variation`, `wall_leakage`, and `power_mismatch`. Valid when `info == 0`. Raises `ValueError` for a charged straight strip with conserved momentum, where both `kw` and `inverse_slip` are zero. `hp.fixed_current` is the same function. |
| `hp.horizon_transport(background, nx=33, ny=90, rtol=1e-12)` | Profiles at unit velocity flux and at unit electric flux, each with the longitudinal velocity and the relative current. Raises `RuntimeError` if conjugate gradients fail. |

## Planar response

`hp.planar_response(wave, orders=(20, 16, 12), chemical_potential=0.5, *, audit=False, radial=False)` computes the response of a clean brane to a sinusoidal boundary perturbation. It takes `wave=q/T` and `chemical_potential=mu/T`, and it returns `S_over_eta`, its viscous and electrical parts, and `residual_max`. `audit=True` also checks the equations between collocation points, and `radial=True` keeps the radial coefficients.

At neutrality, `hp.neutral_profile(wave, depth)` evaluates the independent master field at the given radial depths.

## Kernel cache

holograpy uses Numba's normal cache location, which you can set with `NUMBA_CACHE_DIR` before starting Python. When you change a compiled helper or a field layout constant, the next Python process recompiles the kernels that share those sources, including callers in other modules. Edits to the public API or transport solvers leave the compiled kernels available for reuse.

For reproducible benchmarks, `hp.KERNEL_SOURCE_DIGEST` identifies the full Python package source by its SHA-256 hash. This digest changes even when an edit leaves the compiled kernels untouched.
