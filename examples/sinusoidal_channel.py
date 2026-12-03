"""Solve and save a small neutral channel with a sinusoidal ripple."""

import argparse
from math import pi
from pathlib import Path

import holograpy as hp


def solve_background(output):
    channel = hp.Channel.mirrored(2 * pi, hp.Wall(1.25, cosines=(0.00125,)))
    background = hp.solve_background(channel, T=0.5)
    background.require_accepted().save(output)
    print(f"Wrote {output} (Newton residual {background.diagnostics['root_residual']:.2g})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/sinusoidal-channel.npz"))
    solve_background(parser.parse_args().output)
