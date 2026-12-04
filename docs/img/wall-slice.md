# Electric current at a rippled wall

[![Electric current bends along the upper wall of the channel.](wall-slice.png)](wall-slice.pdf)

The figure shows the horizon current at $T=0.5$ and $\mu=2.5$ under a unit electric field along a mirrored channel, with no thermal drive. The black curve traces one period of the upper wall $y=6+0.1\cos x$. The ripple amplitude is only $0.1$, so the vertical axis is stretched to make it visible. Color is the magnitude of the Cartesian current density in units of $I/W$, the total current over the mean width $W=12$. The white lines are contours of the electric stream function, spaced $I/48$ apart.

To redraw it, install the plotting dependencies and run the script from the repository root.

```sh
python3 -m pip install . matplotlib seaborn
python3 examples/plot_wall_slice.py examples/data/wall-slice.npz docs/img/wall-slice
```

The script loads the [equilibrium checkpoint](https://github.com/jackhfarrell/holograpy/blob/main/examples/data/wall-slice.npz), which was solved on `hp.Mesh.near_wall(channel, order=10, nx=17)`. Its SHA-256 is `947d4b6c3fd929ead8a37d746a84f4e77df3164cb60f190fe4204223d9d4edb2`. The script then solves for the horizon current with 25 longitudinal points and 48 transverse intervals and writes the [PDF](wall-slice.pdf) and [PNG](wall-slice.png).
