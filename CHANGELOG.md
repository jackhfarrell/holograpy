# Changelog

## 0.2.0

- Evaluate the metric and Einstein–Maxwell equations together on each radial patch, and reuse planar factors across nearby Fourier modes on large grids.
- Make the coefficients and Newton history of solved and loaded backgrounds read-only. Use `background.editable_copy()` to prepare a continuation seed, which carries no prior acceptance record.
- Distinguish the equilibrium radius `r` from the squared radius `rho` in transport. Code that accesses a transport grid directly should use `rho` and `D_rho` in place of `r` and `Dr`.
- Separate the horizon and bulk transport solves, with a shared reconstruction of Cartesian boundary currents. The [numerical methods](docs/numerics.md) explain how to check spatial resolution.
- Add `Background.mean_charge_density()` to report the total conserved charge of an accepted background divided by its projected area.
- Simplify the spectral solvers by removing unused internal options and consolidating the checks of the Einstein–Maxwell equations.
- Fix Newton callbacks so they run only after an accepted step and report the residual of the updated fields.
- Count GMRES iterations across all cycles in both Newton solvers. The recycled solver previously reported Jacobian products in callbacks and `Background.history`.
- Record failed Newton attempts with zero damping and report the reason when GMRES fails. If the initial fields already satisfy the tolerance, `Background.history` has shape `(0, 5)`.

## 0.1.0

Initial release with periodic Einstein–Maxwell channel equilibria and electric and heat transport at the horizon and the AdS boundary.
