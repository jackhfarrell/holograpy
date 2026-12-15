# Changelog

## 0.2.0

- Add `Background.mean_charge_density()` to report the total conserved charge of an accepted background divided by its projected area.
- Simplify the spectral solvers by removing unused internal options and consolidating the checks of the Einstein–Maxwell equations.

## 0.1.0

First release. It solves the same equations as the version used for arXiv:2612.02626 (commit `8f8962a`), and checkpoints written by that version load unchanged.

Changes since that commit:

- Add `hp.neutral_current` and `hp.charged_current`, which solve through the bulk for the local currents at the AdS boundary.
- Rename `hp.fixed_current` to `hp.driven_current`. The old name remains as an alias, so the paper scripts keep working.
- `hp.horizon_transport` returns its profiles as a named tuple with fields `unit_velocity_flux` and `unit_electric_flux`.
- Remove the finite-element horizon solver (`hp.HorizonElements`, `hp.horizon_power`, and `hp.audit_horizon`), which served only as a cross-check of `hp.driven_current`.
- Remove unused internal discretizations (nodal grids, Fourier dealiasing, and the analytic corner lift). Nothing in the public API reached them, and the package no longer compiles C++ at run time.
- Release under the MIT license.
