"""Plot the electric current near the upper wall of a charged channel."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.interpolate import CubicSpline

import holograpy as hp


def plot_slice(background, output):
    flow = hp.driven_current(background, longitudinal_points=25, transverse_intervals=48)
    if flow.info:
        raise RuntimeError(f"Horizon solve stopped at residual {flow.residual_norm:.3g}")
    g = flow.grid
    h = g.h[:, None]
    y = g.center[:, None] + h * g.y
    # The solver gives flux per unit mapped width, so we undo the wall map to get the Cartesian
    # magnitude
    slope = g.dcenter[:, None] + g.dh[:, None] * g.y
    jx = flow.current[0] / h
    jy = flow.current[1] + slope * jx
    flux = np.mean(flow.charge_stream[:, -1] - flow.charge_stream[:, 0])
    magnitude = np.hypot(jx, jy) / (abs(flux) / g.width)

    x = np.linspace(-g.length / 2, g.length / 2, 241)

    def periodic(field):
        return CubicSpline(
            np.r_[g.x, g.x[0] + g.length],
            np.concatenate((field, field[:1])),
            bc_type="periodic",
        )(x)

    y = periodic(y)
    magnitude = periodic(magnitude)
    stream = periodic(flow.charge_stream / flux)
    x_grid = np.broadcast_to(x[:, None] / g.length, y.shape)
    depth = g.width / 8
    bottom = y[:, -1].min() - depth

    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    visible = magnitude[y >= bottom]
    mesh = ax.pcolormesh(
        x_grid,
        y,
        magnitude,
        cmap=sns.color_palette("mako", as_cmap=True),
        shading="gouraud",
        vmin=visible.min(),
        vmax=visible.max(),
        rasterized=True,
    )
    ax.contour(x_grid, y, stream, levels=np.arange(1, 48) / 48, colors="white")
    ax.plot(x / g.length, y[:, -1], color="black")
    ax.set(
        xlim=(-0.5, 0.5),
        ylim=(bottom, y[:, -1].max() + 0.06 * depth),
        xlabel=r"$x/\ell$",
        ylabel=r"$y$",
    )
    fig.colorbar(mesh, ax=ax, label=r"$|\mathbf{j}|/(I/W)$")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("background", type=Path)
    parser.add_argument("output", type=Path, help="output stem for the PDF and PNG")
    args = parser.parse_args()
    plot_slice(hp.load_background(args.background), args.output)
