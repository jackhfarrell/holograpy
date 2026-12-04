"""Plot the bulk time component of the metric relative to the planar brane."""

import argparse
from math import pi
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes

import holograpy as hp
from holograpy.spectral._maxwell import _transport_geometry
from holograpy.spectral.warped import height_jets


def solve_narrow_channel():
    upper = hp.Wall(mean=0.35, cosines=(0.018,))
    channel = hp.Channel.mirrored(length=2 * pi, upper=upper)
    mesh = hp.Mesh(
        radial_orders=(12, 8, 8, 8),
        radial_breaks=(0, 0.9, 0.99, 0.999, 1),
        transverse_orders=(8, 14, 14, 8),
        transverse_breaks=(-1, -0.9, 0, 0.9, 1),
        nx=17,
    )
    return hp.solve_background(channel, T=0.5, mu=2.5, mesh=mesh).require_accepted()


def sample_metric(background):
    background.require_accepted()
    source = background.grid
    grid, fields = _transport_geometry(background.problem, background.fields, 48, 114, 101)
    rho = grid.r[:, None, None]

    # The common blackening and conformal factors cancel, so the ratio extends to both ends
    theta, log_metric_factor = fields[:2]
    deviation = 100 * np.expm1(log_metric_factor + rho * theta)
    if source.warp_roughness:
        geometry = height_jets(source, background.problem.reference.zh, np.sqrt(grid.r), grid.x)
        width = geometry[0, :, :, 0]
        center = geometry[5, :, :, 0] if len(geometry) > 3 else np.zeros_like(width)
    else:
        width, center = grid.h, grid.center
    y = (center[..., None] + width[..., None] * grid.y) / grid.width
    y = np.broadcast_to(y, deviation.shape)

    # Close the period between the crest and trough so their isosurfaces stay intact
    start = len(grid.x) // 4
    columns = (start + np.arange(len(grid.x) + 1)) % len(grid.x)
    x = grid.x[start] / grid.length + np.arange(len(columns)) / len(grid.x)
    z = background.problem.reference.z(np.sqrt(rho))
    deviation = deviation[:, columns]
    x = np.broadcast_to(x[None, :, None], deviation.shape)
    z = np.broadcast_to(z, deviation.shape)
    return x, y[:, columns], z, deviation


def plot_isosurfaces(ax, x, y, z, deviation, levels, colors):
    coordinates = (x, y, z)
    scale = np.array(ax.get_box_aspect()) / [np.ptp(axis) for axis in coordinates]
    scale[2] *= -1
    polygons, facecolors = [], []
    for level, color in zip(levels, colors):
        if not deviation.min() < level < deviation.max():
            continue
        vertices, faces, _, _ = marching_cubes(deviation, level, allow_degenerate=False)
        points = np.column_stack(
            [map_coordinates(axis, vertices.T, order=1, mode="nearest") for axis in coordinates]
        )
        triangles = points[faces]
        polygons.append(triangles)

        # Shade in the displayed aspect ratio so the thin sheets still show their curvature
        edges = np.diff(triangles, axis=1) * scale
        normals = np.cross(edges[:, 0], edges[:, 1])
        size = np.linalg.norm(normals, axis=1)
        light = np.array([-0.36, -0.48, 0.8])
        cosine = np.abs(normals @ light) / np.maximum(size, np.finfo(float).tiny)
        rgba = np.tile(color, (len(faces), 1))
        rgba[:, :3] *= 0.48 + 0.52 * cosine[:, None]
        facecolors.append(rgba)
    if polygons:
        # Sort all faces together so the inner surfaces show through the outer ones
        collection = Poly3DCollection(
            np.concatenate(polygons),
            facecolors=np.concatenate(facecolors),
            antialiased=True,
            linewidths=0,
            rasterized=True,
        )
        ax.add_collection3d(collection)


def plot_metric(background, output, magnitudes=(0.1, 0.35)):
    x, y, z, deviation = sample_metric(background)
    cmap = plt.colormaps["RdBu_r"]
    outer, inner = magnitudes
    levels = np.array([-inner, -outer, outer, inner])
    colors = cmap([0.09, 0.24, 0.76, 0.91])
    colors[:, 3] = (0.94, 0.5, 0.5, 0.94)

    fig = plt.figure(figsize=(7.1, 5.1))
    ax = fig.add_axes((0.06, 0.19, 0.88, 0.76), projection="3d", computed_zorder=False)
    ax.set(
        xlim=(x.min(), x.max()),
        ylim=(y.min(), y.max()),
        zlim=(z.max(), 0),
        xlabel=r"$x/\ell$",
        ylabel=r"$Y/W$",
        zlabel=r"$z$",
    )
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.zaxis.set_major_locator(MaxNLocator(5))
    ax.set_box_aspect((1.45, 1.14, 0.95), zoom=1.02)
    ax.set_proj_type("persp", focal_length=0.9)
    ax.view_init(elev=27, azim=-130)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False

    plot_isosurfaces(ax, x, y, z, deviation, levels, colors)
    ax.plot_wireframe(
        x[-1], y[-1], z[-1], rstride=16, cstride=24, color="0.35", linewidth=0.6, alpha=0.33
    )
    for index in (0, -1):
        ax.plot(x[-1, :, index], y[-1, :, index], z[-1, :, index], color="0.25", linewidth=0.8)
        ax.plot(x[-1, index], y[-1, index], z[-1, index], color="0.25", linewidth=0.8)
        ax.plot(x[0, :, index], y[0, :, index], z[0, :, index], color="0.35", linewidth=0.75)
        ax.plot(x[0, index], y[0, index], z[0, index], color="0.35", linewidth=0.75)
        for end in (0, -1):
            ax.plot(
                x[:, end, index], y[:, end, index], z[:, end, index], color="0.55", linewidth=0.6
            )

    for label, point, offset in (
        (r"AdS boundary  $z=0$", np.s_[-1, 0, -1], (-34, 35)),
        (r"Horizon  $z=z_h$", np.s_[0, -1, 0], (19, 9)),
    ):
        position = proj3d.proj_transform(x[point], y[point], z[point], ax.get_proj())[:2]
        ax.annotate(
            label,
            position,
            xytext=offset,
            textcoords="offset points",
            va="center",
            arrowprops={"arrowstyle": "-", "color": "0.35", "linewidth": 0.8},
        )

    low, high = deviation.min(), deviation.max()
    handles = [
        Patch(facecolor=color, label=f"{level:+g}%")
        for level, color in zip(levels, colors)
        if low < level < high
    ]
    fig.legend(
        handles=handles,
        title=r"Change in $g_{tt}$ relative to the planar brane",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncols=4,
        frameon=False,
    )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("background", type=Path, nargs="?", help="checkpoint to plot")
    parser.add_argument("output", type=Path, help="output stem for the PDF and PNG")
    parser.add_argument(
        "--levels",
        nargs=2,
        type=float,
        default=(0.1, 0.35),
        metavar=("OUTER", "INNER"),
        help="positive magnitudes of the symmetric isosurface levels in percent",
    )
    args = parser.parse_args()
    if not 0 < args.levels[0] < args.levels[1] < float("inf"):
        parser.error("--levels requires 0 < OUTER < INNER")
    background = hp.load_background(args.background) if args.background else solve_narrow_channel()
    plot_metric(background, args.output, args.levels)
