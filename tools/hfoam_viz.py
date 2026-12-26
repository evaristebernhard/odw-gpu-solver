#!/usr/bin/env python3
"""
HFOAM Scientific Visualization & Multi-Design Comparison Engine (tools/hfoam_viz.py)

Standalone offscreen visualization CLI supporting HFOAM (.vtk, .vtu), OpenFOAM (.foam),
and standard VTK datasets. Designed for Business Line D (Scientific Visualization),
Business Line A (Benchmark showcases), and Business Line B (Multi-design nozzle/valve comparisons).

Features:
  - Automatic derived fields: Numerical Schlieren (|grad(rho)|), Mach, Vorticity, Q-Criterion
  - 2D/3D Slice, Contour, Numerical Schlieren, Isosurface, Streamlines, and Q-Criterion rendering
  - Multi-design side-by-side comparison with locked colorbar & locked camera
  - Headless 4K PNG export + batch frame sequence -> MP4 via ffmpeg

Examples:
  # 4K Numerical Schlieren + Temperature slice from a 3D VTK/VTU file
  python3 tools/hfoam_viz.py render --input nozzle_out.vtk --field schlieren --slice-normal z --out schlieren_4k.png --res 3840x2160

  # Side-by-side comparison of 3 nozzle designs with locked colorbar
  python3 tools/hfoam_viz.py compare --inputs base.vtk opt1.vtk opt2.vtk --labels "Baseline" "Opt-A" "Opt-B" --field p --slice-normal z --out compare_p.png

  # Q-Criterion 3D vortex structures colored by velocity magnitude
  python3 tools/hfoam_viz.py render --input jet.vtu --mode q-criterion --iso 1e5 --color-by U_mag --out q_vortex.png
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def _require_pyvista():
    try:
        import pyvista as pv  # type: ignore
        pv.OFF_SCREEN = True
        return pv
    except ImportError as exc:
        raise SystemExit(
            "Error: 'pyvista' is not installed. Install with: pip install pyvista"
        ) from exc


def _first_present(dataset, candidates: List[str]) -> Optional[str]:
    names = set(dataset.array_names)
    for c in candidates:
        if c in names:
            return c
    return None


def enrich_derived_fields(mesh, pv):
    """Compute Numerical Schlieren, velocity magnitude, vorticity, and Q-Criterion on demand."""
    # Ensure point data is available for smooth gradients / contours
    work = mesh.cell_data_to_point_data() if len(mesh.point_data) == 0 and len(mesh.cell_data) > 0 else mesh.copy()

    # Velocity vector assembly if stored as separate scalar components (u, v, w)
    u_name = _first_present(work, ["U", "velocity", "Velocity"])
    if u_name is None:
        ux = _first_present(work, ["u", "Ux", "vx"])
        uy = _first_present(work, ["v", "Uy", "vy"])
        uz = _first_present(work, ["w", "Uz", "vz"])
        if ux and uy:
            u_arr = np.asarray(work[ux], dtype=float)
            v_arr = np.asarray(work[uy], dtype=float)
            w_arr = np.asarray(work[uz], dtype=float) if uz else np.zeros_like(u_arr)
            vel = np.column_stack([u_arr, v_arr, w_arr])
            work["U"] = vel
            u_name = "U"

    if u_name is not None:
        vel = np.asarray(work[u_name], dtype=float)
        if vel.ndim == 2 and vel.shape[1] >= 2:
            work["U_mag"] = np.linalg.norm(vel, axis=1)

    # Numerical Schlieren from density gradient magnitude: exp(-k * |grad(rho)| / max)
    rho_name = _first_present(work, ["rho", "density", "Density", "RHO"])
    if rho_name is not None:
        try:
            grad_mesh = work.compute_derivative(scalars=rho_name, gradient="grad_rho")
            g = np.asarray(grad_mesh["grad_rho"], dtype=float)
            gmag = np.linalg.norm(g, axis=1) if g.ndim == 2 else np.abs(g)
            work["grad_rho_mag"] = gmag
            p99 = float(np.percentile(gmag, 99.5)) if gmag.size else 1.0
            scale = max(p99, 1e-12)
            # Inverted exponential Schlieren (classic dark-shock-on-light-background look)
            work["schlieren"] = np.exp(-3.5 * np.clip(gmag / scale, 0.0, 2.5))
        except Exception:
            pass

    # Q-Criterion & Vorticity from velocity gradient tensor
    if u_name is not None:
        try:
            deriv = work.compute_derivative(scalars=u_name, vorticity=True, qcriterion=True)
            if "qcriterion" in deriv.array_names:
                work["Q_criterion"] = deriv["qcriterion"]
            if "vorticity" in deriv.array_names:
                vort = np.asarray(deriv["vorticity"], dtype=float)
                work["vorticity_mag"] = np.linalg.norm(vort, axis=1) if vort.ndim == 2 else np.abs(vort)
        except Exception:
            pass

    return work


def parse_res(res: str) -> Tuple[int, int]:
    w, h = res.lower().split("x")
    return int(w), int(h)


def parse_normal(spec: str) -> Tuple[float, float, float]:
    preset = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    if spec.lower() in preset:
        return preset[spec.lower()]
    parts = [float(v) for v in spec.split(",")]
    if len(parts) != 3:
        raise SystemExit(f"Invalid slice normal '{spec}'; expected x, y, z, or nx,ny,nz")
    return (parts[0], parts[1], parts[2])


def load_dataset(path: Path, pv):
    data = pv.read(str(path))
    if isinstance(data, pv.MultiBlock):
        data = data.combine()
    return enrich_derived_fields(data, pv)


def add_scene(plotter, mesh, pv, args, clim=None, title: Optional[str] = None):
    field = args.field
    if field not in mesh.array_names:
        available = ", ".join(sorted(mesh.array_names))
        raise SystemExit(f"Field '{field}' not found. Available fields: {available}")

    cmap = args.cmap or ("gray" if field == "schlieren" else "inferno")
    sbar_args = {"title": field, "color": "black" if args.bg == "white" else "white"}

    if args.mode == "slice":
        normal = parse_normal(args.slice_normal)
        geom = mesh.slice(normal=normal) if mesh.get_data_range() is not None else mesh
        if geom.n_points == 0:
            geom = mesh
        plotter.add_mesh(geom, scalars=field, cmap=cmap, clim=clim, scalar_bar_args=sbar_args)
    elif args.mode == "surface":
        plotter.add_mesh(mesh, scalars=field, cmap=cmap, clim=clim, scalar_bar_args=sbar_args)
    elif args.mode == "iso":
        val = args.iso if args.iso is not None else float(np.median(mesh[field]))
        iso = mesh.contour(isosurfaces=[val], scalars=field)
        color_field = args.color_by if (args.color_by and args.color_by in iso.array_names) else field
        plotter.add_mesh(mesh.outline(), color="gray", opacity=0.35)
        plotter.add_mesh(iso, scalars=color_field, cmap=cmap, clim=clim, scalar_bar_args=sbar_args)
    elif args.mode == "q-criterion":
        if "Q_criterion" not in mesh.array_names:
            raise SystemExit("Q_criterion could not be computed (velocity vector field missing).")
        qvals = np.asarray(mesh["Q_criterion"], dtype=float)
        val = args.iso if args.iso is not None else float(np.percentile(qvals[qvals > 0], 92)) if np.any(qvals > 0) else 1.0
        iso = mesh.contour(isosurfaces=[val], scalars="Q_criterion")
        color_field = args.color_by or ("U_mag" if "U_mag" in iso.array_names else "Q_criterion")
        plotter.add_mesh(mesh.outline(), color="gray", opacity=0.35)
        plotter.add_mesh(iso, scalars=color_field, cmap=cmap, clim=clim, scalar_bar_args=sbar_args)
    elif args.mode == "streamlines":
        if "U" not in mesh.array_names:
            raise SystemExit("Streamlines require velocity vector field 'U' (or u,v,w).")
        plotter.add_mesh(mesh.outline(), color="gray", opacity=0.3)
        streams = mesh.streamlines("U", n_points=args.n_streams, max_time=10.0)
        color_field = args.color_by or ("U_mag" if "U_mag" in streams.array_names else field)
        plotter.add_mesh(streams.tube(radius=args.tube_radius), scalars=color_field, cmap=cmap, clim=clim, scalar_bar_args=sbar_args)

    if title:
        plotter.add_text(title, font_size=12, color="black" if args.bg == "white" else "white")
    if args.view == "xy":
        plotter.view_xy()
    elif args.view == "xz":
        plotter.view_xz()
    elif args.view == "yz":
        plotter.view_yz()
    else:
        plotter.view_isometric()


def cmd_render(args) -> int:
    pv = _require_pyvista()
    mesh = load_dataset(args.input, pv)
    w, h = parse_res(args.res)
    plotter = pv.Plotter(off_screen=True, window_size=(w, h))
    plotter.set_background(args.bg)
    clim = (args.vmin, args.vmax) if (args.vmin is not None and args.vmax is not None) else None
    add_scene(plotter, mesh, pv, args, clim=clim, title=args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(args.out))
    plotter.close()
    print(f"Rendered: {args.out} ({w}x{h}, field={args.field}, mode={args.mode})")
    return 0


def cmd_compare(args) -> int:
    pv = _require_pyvista()
    meshes = [load_dataset(p, pv) for p in args.inputs]
    labels = args.labels if args.labels and len(args.labels) == len(meshes) else [p.stem for p in args.inputs]

    # Shared colorbar range across all designs
    if args.vmin is not None and args.vmax is not None:
        clim = (args.vmin, args.vmax)
    else:
        gmin = min(float(np.nanmin(m[args.field])) for m in meshes)
        gmax = max(float(np.nanmax(m[args.field])) for m in meshes)
        clim = (gmin, gmax)

    w, h = parse_res(args.res)
    plotter = pv.Plotter(off_screen=True, shape=(1, len(meshes)), window_size=(w, h))
    plotter.set_background(args.bg)
    for idx, (m, lbl) in enumerate(zip(meshes, labels)):
        plotter.subplot(0, idx)
        add_scene(plotter, m, pv, args, clim=clim, title=lbl)
    plotter.link_views()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(args.out))
    plotter.close()
    print(f"Compared {len(meshes)} designs -> {args.out} (locked clim={clim})")
    return 0


def cmd_animate(args) -> int:
    pv = _require_pyvista()
    files = sorted(args.input_dir.glob(args.glob))
    if not files:
        raise SystemExit(f"No files matched {args.input_dir / args.glob}")
    frames_dir = args.out.parent / f".{args.out.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h = parse_res(args.res)
    clim = (args.vmin, args.vmax) if (args.vmin is not None and args.vmax is not None) else None
    for idx, f in enumerate(files):
        mesh = load_dataset(f, pv)
        plotter = pv.Plotter(off_screen=True, window_size=(w, h))
        plotter.set_background(args.bg)
        add_scene(plotter, mesh, pv, args, clim=clim, title=f"{args.title or args.field} | {f.name}")
        plotter.screenshot(str(frames_dir / f"frame_{idx:05d}.png"))
        plotter.close()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print(f"Frames saved to {frames_dir} (ffmpeg not found to encode MP4)")
        return 0
    cmd = [
        ffmpeg, "-y", "-framerate", str(args.fps),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(args.out),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Encoded {len(files)} frames -> {args.out}")
    return 0


def _add_common_flags(p):
    p.add_argument("--field", default="schlieren", help="Scalar field name (default: schlieren)")
    p.add_argument("--mode", choices=["slice", "surface", "iso", "q-criterion", "streamlines"], default="slice")
    p.add_argument("--slice-normal", default="z", help="Slice normal: x, y, z, or nx,ny,nz")
    p.add_argument("--iso", type=float, default=None, help="Isosurface value for iso / q-criterion")
    p.add_argument("--color-by", default=None, help="Secondary field to color iso/q-criterion/streamlines")
    p.add_argument("--n-streams", type=int, default=80, help="Number of streamline seed points")
    p.add_argument("--tube-radius", type=float, default=0.0005, help="Streamline tube radius [m]")
    p.add_argument("--cmap", default=None, help="Matplotlib/PyVista colormap name")
    p.add_argument("--vmin", type=float, default=None)
    p.add_argument("--vmax", type=float, default=None)
    p.add_argument("--bg", default="white", help="Background color (white/black)")
    p.add_argument("--view", choices=["xy", "xz", "yz", "iso"], default="xy")
    p.add_argument("--res", default="1920x1080", help="Output resolution WxH (e.g. 3840x2160)")
    p.add_argument("--title", default=None)


def main() -> int:
    ap = argparse.ArgumentParser(description="HFOAM Scientific Visualization Engine (PyVista/VTK)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ren = sub.add_parser("render", help="Render single VTK/VTU/OpenFOAM dataset")
    p_ren.add_argument("--input", type=Path, required=True)
    p_ren.add_argument("--out", type=Path, required=True)
    _add_common_flags(p_ren)
    p_ren.set_defaults(func=cmd_render)

    p_cmp = sub.add_parser("compare", help="Side-by-side locked-colorbar comparison")
    p_cmp.add_argument("--inputs", type=Path, nargs="+", required=True)
    p_cmp.add_argument("--labels", nargs="*", default=None)
    p_cmp.add_argument("--out", type=Path, required=True)
    _add_common_flags(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    p_ani = sub.add_parser("animate", help="Batch-render VTK sequence to MP4 via ffmpeg")
    p_ani.add_argument("--input-dir", type=Path, required=True)
    p_ani.add_argument("--glob", default="*.vtk")
    p_ani.add_argument("--fps", type=int, default=24)
    p_ani.add_argument("--out", type=Path, required=True)
    _add_common_flags(p_ani)
    p_ani.set_defaults(func=cmd_animate)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
