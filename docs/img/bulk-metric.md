# Bulk metric in a rippled channel

[![Translucent red and blue isosurfaces of the bulk metric spanning a narrow rippled channel, between the AdS boundary and the horizon.](bulk-metric.png)](bulk-metric.pdf)

The equilibrium has $T=0.5$ and $\mu=2.5$. The upper wall at the boundary is $Y=0.35+0.018\cos x$ and the lower wall is its mirror image. The mean width is $W=0.7$. The horizontal coordinates are $x/\ell$ along one period and $Y/W$ across the channel, where $Y$ is the transverse position from the bulk wall map. The depth $z$ increases downward from the AdS boundary at $z=0$ to the horizon at $z=z_h$.

Each isosurface follows one value of $100(g_{tt}/g_{tt}^{\mathrm{RN}}-1)$ through the bulk. The translucent outer surfaces at $\pm 0.1\%$ extend across the channel. The inner surfaces at $\pm 0.35\%$ stay closer to the walls. The planar Reissner–Nordström metric $g_{tt}^{\mathrm{RN}}$ has the same temperature and chemical potential. The two components share the same radial factors, which cancel in the ratio. This gives a finite horizon limit and a zero percent change at the boundary.

The plotting script solves the narrow-channel equilibrium before making the figure. Run these commands from the repository root.

```sh
python3 -m pip install . matplotlib scikit-image
python3 examples/plot_bulk_metric.py docs/img/bulk-metric
```
