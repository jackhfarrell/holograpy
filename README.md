<h1 align="center"><img src="docs/img/logo.png" alt="holograpy" width="280"></h1>

<p align="center">
  <a href="https://jackhfarrell.com/holograpy/"><img src="https://img.shields.io/badge/docs-latest-blue" alt="Documentation"></a>
</p>

holograpy solves the Einstein–Maxwell equations in $3+1$ spacetime dimensions for a periodic channel of finite width. From the equilibrium it computes the electric and heat currents, both on the horizon and at the boundary. It is meant for studying strongly-coupled electro fluids described by holographic duality.

<p align="center">
  <a href="docs/img/bulk-metric.pdf"><img src="docs/img/bulk-metric.png" alt="Translucent red and blue isosurfaces of the bulk metric spanning a narrow rippled channel, between the AdS boundary and the horizon."></a>
</p>

The figure shows the bulk metric in a narrow rippled channel at $\mu/T=5$, and the translucent surfaces span the channel where $g_{tt}$ changes by $\pm 0.1\%$ relative to the planar brane. The inner surfaces mark $\pm 0.35\%$. The outlines mark the AdS boundary at $z=0$ and the horizon at $z=z_h$.
[Figure details and plotting command](docs/img/bulk-metric.md)

## Quick start

holograpy needs Python 3.12 or later. It can be installed from github

```sh
python3 -m pip install git+https://github.com/jackhfarrell/holograpy
```

or it can be installed locally with `python3 -m pip install .` from the root of a repo clone. 

As a little example, we could take a neutral channel at $T=0.5$ whose upper wall is $y = 1.25 + 0.00125\cos x$. The lower wall is just its mirror image. The following code snippet computes the equilibrium metric and then the total boundary current at unit electric field:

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

The script prints the total boundary current at unit electric field, about 2.49999816. The Einstein residual on a finer check grid is in `background.diagnostics["dense"]["einstein_max"]`. The [documentation](https://jackhfarrell.com/holograpy/) covers mesh refinement, continuation from a checkpoint, and the other transport solvers.

## Citation

If you happen to find this package useful, it would be great if you cite the [paper on arXiv](https://arxiv.org/abs/2612.02626).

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