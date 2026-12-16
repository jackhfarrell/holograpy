# Changelog

## Unreleased

- Keep Numba's cache settings unchanged when importing holograpy. Compiled kernels can be reused after unrelated package edits, while changes to their helpers or field layout still invalidate cached callers. `KERNEL_SOURCE_DIGEST` continues to identify the full package source for benchmarks.

## 0.2.0

`Background.mean_charge_density()` now reports the conserved charge in one period of an accepted equilibrium, divided by the period times the mean channel width. The new [numerical methods guide](docs/numerics.md) explains how the solvers compute the equilibrium and currents, and how to check the spatial resolution of the resulting profiles.

### Upgrading from 0.1.0

- Solved and loaded backgrounds now have read-only coefficients and Newton histories. For ordinary continuation, pass the background or checkpoint directly as `seed`. To modify the fields first, call `seed = background.editable_copy()`, edit `seed.fields.bulk`, then solve again with `seed=seed`. The copy carries no prior acceptance record.
- If you access a transport grid directly, replace `grid.r` and `grid.Dr` with `grid.rho` and `grid.D_rho`, since transport uses the squared radius. The equilibrium grid still uses `background.grid.r`, and both boundary current results still expose `rho`.
- Newton callbacks now run only after accepted steps and report the updated residual, while the corresponding history row records the residual before the step. Both solvers count Krylov directions across all cycles, where the old recycled solver counted Jacobian products. Existing checkpoints retain their recorded counts.

### Solvers and diagnostics

- With `recycled=True`, SciPy LGMRES now retains up to three correction directions between cycles and Newton steps. Both Newton solvers use double precision.
- Failed Newton attempts have zero damping in `Background.history`, and `diagnostics["root_reason"]` records why the solve stopped. An empty history has shape `(0, 5)`, including when an older checkpoint omits it or stores an empty vector.
- The equilibrium solver evaluates the metric and Einstein–Maxwell equations together on each radial patch. It builds the planar preconditioner only when a Newton correction is needed and shares factorizations across nearby high Fourier modes on large grids.
- The horizon and bulk transport solves are separate, with a common reconstruction of Cartesian boundary currents for neutral and charged channels.

## 0.1.0

Initial release with periodic Einstein–Maxwell channel equilibria and electric and heat transport at the horizon and the AdS boundary.
