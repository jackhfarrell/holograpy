# holograpy documentation

These notes pick up from the [quick start](quick-start.md), which solves a neutral channel and saves it to `ripple.npz`. The [API reference](api.md) lists every argument and output, while the [numerical methods](numerics.md) follow the equations from the metric ansatz through the transport calculations.

## Channels and walls

We measure $y$ from the mean centerline, so the mean positions of the two walls must sum to zero. In a channel of period $\ell$, the first cosine coefficient of `hp.Wall` multiplies $\cos(2\pi x/\ell)$ and has units of length. A positive coefficient on the lower wall moves it toward the center at $x=0$.

If one wall is the mirror image of the other, build the channel with `hp.Channel.mirrored(length, upper)`, and the solver works on the half strip. A centerline that moves with $x$ breaks that symmetry. Pass both walls to `hp.Channel(length, lower, upper)` instead, and the solver uses the full strip.

## Resolving the walls

The default mesh is enough for the weak ripple in the quick start. A stronger ripple needs patch boundaries close to each wall. There we can raise the transverse resolution without adding Fourier points along the channel.

```python
T, mu = 0.5, 1.0
mesh = hp.Mesh.near_wall(channel, order=10, nx=13, T=T)
background = hp.solve_background(channel, mesh=mesh, T=T, mu=mu)
```

The patches are laid out on a straight strip of width $W$ and then mapped onto the curved walls. Given `T`, the mesh adds boundaries at $0.7/T$ and $1.6/T$ from each wall, but only where that distance lies between $2.6$ and $0.4W$. Leave out `T` if the mesh should stay fixed during a temperature scan.

For other layouts, construct `hp.Mesh` directly. Radial breaks run from 0 to 1 and transverse breaks from $-1$ to $1$, and a half-strip solve needs a transverse break at zero.

## Continuation and checks

To step to a nearby temperature, chemical potential `mu`, or wall scalar gradient `kw` (all inverse lengths), pass the previous `Background` or its checkpoint as `seed`. A longer scan hands each accepted background to the next step.

```python
warmer = hp.solve_background(channel, T=0.55, seed="ripple.npz")
warmer.require_accepted()
```

A ripple can satisfy the equations at the collocation points and still be poorly resolved between them. For that reason the solver also evaluates the bulk and horizon equations on a finer grid. `background.accepted` is true only if Newton converged and these checks passed.

Every transport solver calls `require_accepted()` first and raises an error for a failed background. A failed solve can still be saved and reloaded, so its fields, Newton history, and `diagnostics` remain available for inspection.

If you want to change the coefficients before continuing, call `seed = background.editable_copy()` and edit `seed.fields.bulk`. The original coefficients and Newton history are read-only. Since the original checks apply only to the original fields, pass the edited seed to `hp.solve_background` and check the new solution before computing transport.

By default, each Newton step uses restarted GMRES. With `recycled=True`, SciPy's LGMRES reuses up to three correction directions across cycles and Newton steps, within the same `restart` budget. Both solvers use double precision and apply the same [Newton convergence test](numerics.md#krylov-iteration-and-line-search).

## Transport

An electric field applied at the boundary sets up a stationary response throughout the bulk. At the horizon, the equations for that response become those of a viscous fluid that carries charge and heat. The fluid has an Ohmic resistivity. When a wall scalar is present, it also loses momentum at the walls.

The current through a cross section of the channel is the same at every radius. The total electric and heat fluxes at the boundary therefore equal those of the horizon fluid. The profiles across the channel are a different matter: the local current at a point on the boundary generally differs from the horizon current beneath it. We read the DC fluxes and the flow pattern near the walls (as in the [wall figure](img/wall-slice.md)) from the horizon. We solve through the bulk only when the local boundary profile is what we want.

### Neutral and charged channels

At charge neutrality, the field drives a current without pushing on the fluid. `hp.neutral_current`, used in the quick start, finds that current by solving Maxwell's equation from the horizon to the boundary. `flow.cartesian_current` holds its two components, and `flow.section_current[-1]` the current through each cross section.

In a charged channel, the field drives the fluid as well. The included checkpoint at $\mu/T=5$ holds the equilibrium behind the [wall figure](img/wall-slice.md), and we solve for its response on the horizon.

```python
charged = hp.load_background("examples/data/wall-slice.npz")
print(charged.mean_charge_density())
flow = hp.driven_current(charged, drive=1.0, longitudinal_points=25, transverse_intervals=48)
assert flow.info == 0
```

`charged.mean_charge_density()` divides the conserved charge in one period by the projected area, which is the period times the mean channel width.

`flow.current` and `flow.heat_current` are the electric and heat current densities in mapped horizon coordinates. The [figure script](https://github.com/jackhfarrell/holograpy/blob/main/examples/plot_wall_slice.py) converts them to Cartesian components. Their integrals across the channel do not change with radius, so integrating them gives the DC fluxes at the boundary.

### Currents at the boundary

The local boundary currents need a solve through the bulk. `hp.charged_current` solves the stationary linearized Einstein–Maxwell equations, starting from the Stokes streams at the horizon. At the AdS boundary it sets the magnetic field and the metric perturbation to zero.

```python
boundary = hp.charged_current(
    charged, drive=1.0, longitudinal_points=25, transverse_intervals=36, radial_intervals=24
)
assert boundary.converged
jx, jy = boundary.cartesian_current
qx, qy = boundary.cartesian_heat_current
```

`converged` checks the two solves on their collocation grids. The two entries of `horizon_bulk_defect` are the largest residuals of the scaled electric and heat equations at the horizon. Neither tells us whether the profiles are resolved. To check that, refine the transport grid and compare the boundary profiles.

### Prescribed fluxes

`hp.horizon_transport` fixes the fluxes instead of the field. It solves on its own horizon grid and returns two profiles. The first carries unit velocity flux $\Phi_v=\int dy\,\sqrt{\det g}\,v^x$, where $g$ is the spatial horizon metric, and no net electric current. The second carries unit electric current and $\Phi_v=0$.

```python
response = hp.horizon_transport(charged, nx=33, ny=90)
vx, j_rel = response.profiles.unit_velocity_flux
```

In each profile, `vx` is the longitudinal velocity and `j_rel` the longitudinal current relative to the moving fluid. The heat flux is $Q=(2\pi T/\kappa^2)\Phi_v$. Multiplying the first profile by $\kappa^2/(2\pi T)$ gives the response per unit heat flux.
