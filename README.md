<h1 align="center"><img src="docs/img/logo.png" alt="holograpy" width="280"></h1>

<p align="center">
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-0366d6" alt="Documentation"></a>
</p>

holograpy solves the Einstein–Maxwell equations in $3+1$ dimensions for a periodic channel of finite width. From the equilibrium it computes the electric and heat currents, both on the horizon and at the boundary.

<p align="center">
  <a href="docs/img/wall-slice.pdf"><img src="docs/img/wall-slice.png" alt="Electric current bends along the upper wall of the channel."></a>
</p>

Horizon electric current near a nonuniform upper wall $y=w(x)$ at $\mu/T=5$. Color is the magnitude of the current in units of $I/W$, the total current over the mean channel width. Neighboring white streamlines are $I/48$ apart.
[Figure details and plotting command](docs/img/wall-slice.md)

## Quick start

holograpy needs Python 3.12 or later. Install it from GitHub,

```sh
python3 -m pip install git+https://github.com/jackhfarrell/holograpy
```

or run `python3 -m pip install .` in a clone. As a first solve, take a neutral channel at $T=0.5$ whose upper wall is $y = 1.25 + 0.00125\cos x$. The lower wall is its mirror image.

```python
from math import pi

import holograpy as hp

upper = hp.Wall(mean=1.25, cosines=(0.00125,))
channel = hp.Channel.mirrored(length=2 * pi, upper=upper)

# Equilibrium metric, saved so later runs can start from it
background = hp.solve_background(channel, T=0.5)
background.require_accepted().save("ripple.npz")

# Electric current at zero charge density
flow = hp.neutral_current(background, transverse_intervals=48, atol=1e-8)
assert flow.converged
print(flow.section_current[-1].mean())
```

The script prints the total boundary current at unit electric field, about 2.49999816. The Einstein residual on a finer check grid is in `background.diagnostics["dense"]["einstein_max"]`. The [documentation](docs/README.md) covers mesh refinement, continuation from a checkpoint, and the other transport solvers.

## Citation

If you use holograpy, please cite the [paper on arXiv](https://arxiv.org/abs/2612.02626).

```bibtex
@misc{farrell2026patterned,
  author = {Farrell, Jack H.},
  title = {Patterned edges and the nonlocal viscosity of electron fluids},
  year = {2026},
  eprint = {2612.02626},
  archivePrefix = {arXiv},
  primaryClass = {cond-mat.str-el},
  url = {https://arxiv.org/abs/2612.02626}
}
```

## License

MIT. See [LICENSE](LICENSE).
