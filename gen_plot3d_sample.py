#!/usr/bin/env python3
"""Generate and check a one-block, wall-clustered Plot3D ASCII grid."""

import argparse
import math
from pathlib import Path


def make_channel(nx: int, ny: int) -> tuple[list[float], list[float]]:
    length, height = 0.006, 0.003
    x_nodes, y_nodes = [], []
    stretch = 2.0
    for j in range(ny + 1):
        eta = math.expm1(stretch * j / ny) / math.expm1(stretch)
        for i in range(nx + 1):
            xi = i / nx
            ramp = max(0.0, (xi - 0.3) / 0.7)
            wall = 0.18 * height * ramp**2
            x_nodes.append(length * (xi + 0.035 * eta * math.sin(math.pi * xi)))
            y_nodes.append(wall + eta * (height - wall))
    return x_nodes, y_nodes


def write_plot3d(path: Path, ni: int, nj: int, x_nodes: list[float], y_nodes: list[float]) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"1\n{ni} {nj}\n")
        for nodes in (x_nodes, y_nodes):
            for start in range(0, len(nodes), 5):
                stream.write(" ".join(f"{value:.17e}" for value in nodes[start : start + 5]))
                stream.write("\n")


def verify_plot3d(path: Path, ni: int, nj: int, x_nodes: list[float], y_nodes: list[float]) -> None:
    with path.open(encoding="ascii") as stream:
        if stream.readline().split() != ["1"] or stream.readline().split() != [str(ni), str(nj)]:
            raise ValueError("Plot3D header does not match the generated block")
        values = (float(token) for line in stream for token in line.split())
        for nodes in (x_nodes, y_nodes):
            for expected in nodes:
                if next(values, None) != expected:
                    raise ValueError("Plot3D coordinate did not round-trip")
        if next(values, None) is not None:
            raise ValueError("Plot3D file has extra coordinates")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("sample_curvilinear.xyz"))
    parser.add_argument("--nx", type=int, default=120, help="number of cells in i (default: 120)")
    parser.add_argument("--ny", type=int, default=60, help="number of cells in j (default: 60)")
    args = parser.parse_args()
    if args.nx < 1 or args.ny < 1:
        parser.error("--nx and --ny must be positive")
    ni, nj = args.nx + 1, args.ny + 1
    x_nodes, y_nodes = make_channel(args.nx, args.ny)
    write_plot3d(args.output, ni, nj, x_nodes, y_nodes)
    verify_plot3d(args.output, ni, nj, x_nodes, y_nodes)
    print(f"Verified {args.output} ({ni} x {nj} nodes, {args.nx} x {args.ny} cells)")


if __name__ == "__main__":
    main()
