#!/usr/bin/env python3
"""
HFOAM Industrial Mesher & GPU VRAM Pre-Flight Estimator (tools/cad_to_msh.py)

Capabilities:
  1. Convert STEP / STL CAD geometry -> Gmsh v4.1 ASCII .msh for odw3d_gpu / odw3d_cpu
  2. Built-in parametric industrial geometries (De Laval nozzle, sudden-expansion duct)
     for rapid prototyping, validation, and benchmarking without external CAD
  3. Automatic mesh quality audit (cell count, element types, min/mean/max Jacobian,
     bounding box, physical patch surface areas)
  4. Single-GPU VRAM pre-flight estimator (default RTX 5060 8 GB, configurable)

Usage examples:
  # Parametric converging-diverging supersonic nozzle -> Gmsh v4.1 .msh
  python3 tools/cad_to_msh.py --preset nozzle --out nozzle.msh --lc 0.004

  # Convert client STEP file -> Gmsh v4.1 .msh with auto patch tagging along X axis
  python3 tools/cad_to_msh.py --input valve.step --out valve.msh --lc 0.002 --auto-axis x

  # Audit an existing .msh file and estimate VRAM for 1-species cold flow & 9-species H2/air
  python3 tools/cad_to_msh.py --audit nozzle.msh --vram-gb 8.0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Bytes per 3D unstructured cell (empirically calibrated to odw3d_gpu FP64 buffers:
# conservative state U/U_new/U_star + gradients + flux + cell geometry + face buffers)
def estimate_vram_mb(
    n_cells: int,
    n_faces: int,
    n_species: int = 1,
    turb: bool = True,
    fp32: bool = False,
) -> Dict[str, float]:
    word = 4 if fp32 else 8
    nvar = 5 + n_species  # rho, rhou, rhov, rhow, rhoE, rho*Y_k (or merged)
    # 3 RK state copies + gradients (3*nvar) + Tv/aux + SST (k,omega,mu_t,grad)
    cell_scalars = 3 * nvar + 3 * nvar + 8 + (10 if turb else 0)
    # Geometry per cell (vol, centroid, connectivity) + per face (normal, area, owner/neighbor, flux)
    cell_bytes = n_cells * (cell_scalars * word + 64)
    face_bytes = n_faces * ((nvar + 6) * word + 48)
    cuda_ctx_overhead = 280 * 1024 * 1024  # ~280 MB CUDA runtime + driver context
    total_mb = (cell_bytes + face_bytes + cuda_ctx_overhead) / (1024 * 1024)
    return {
        "cell_arrays_mb": round(cell_bytes / (1024 * 1024), 2),
        "face_arrays_mb": round(face_bytes / (1024 * 1024), 2),
        "cuda_overhead_mb": 280.0,
        "total_estimated_mb": round(total_mb, 2),
    }


def _require_gmsh():
    try:
        import gmsh  # type: ignore
        return gmsh
    except ImportError as exc:
        raise SystemExit(
            "Error: 'gmsh' Python package is not installed. "
            "Install with: pip install gmsh"
        ) from exc


def build_nozzle_preset(gmsh, lc: float, length: float, r_in: float, r_throat: float, r_out: float):
    """Build a 3D axisymmetric-revolved converging-diverging (De Laval) nozzle."""
    occ = gmsh.model.occ
    # Smooth cosine-bell profile sampled along X in [0, length], throat at 0.35*length
    x_throat = 0.35 * length
    n_pts = 25
    pts = []
    for i in range(n_pts):
        s = i / (n_pts - 1)
        x = s * length
        if x <= x_throat:
            t = x / x_throat
            r = r_throat + 0.5 * (r_in - r_throat) * (1.0 + math.cos(math.pi * t))
        else:
            t = (x - x_throat) / (length - x_throat)
            r = r_throat + 0.5 * (r_out - r_throat) * (1.0 - math.cos(math.pi * t))
        pts.append(occ.addPoint(x, r, 0.0, lc))

    p_axis_in = occ.addPoint(0.0, 0.0, 0.0, lc)
    p_axis_out = occ.addPoint(length, 0.0, 0.0, lc)

    wall_spline = occ.addSpline(pts)
    l_out = occ.addLine(pts[-1], p_axis_out)
    l_axis = occ.addLine(p_axis_out, p_axis_in)
    l_in = occ.addLine(p_axis_in, pts[0])
    loop = occ.addCurveLoop([wall_spline, l_out, l_axis, l_in])
    surf = occ.addPlaneSurface([loop])

    # Revolve 90 deg (quarter-symmetry nozzle) for fast, crisp single-GPU runs
    rev = occ.revolve([(2, surf)], 0, 0, 0, 1, 0, 0, math.pi / 2.0)
    occ.synchronize()

    vols = [tag for dim, tag in rev if dim == 3]
    gmsh.model.addPhysicalGroup(3, vols, name="fluid")

    # Classify boundary surfaces by bounding box / normal
    inlet_s, outlet_s, sym_s, wall_s = [], [], [], []
    eps = 1e-3 * max(length, r_in, r_out)
    for dim, tag in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        if abs(xmin) < eps and abs(xmax) < eps:
            inlet_s.append(tag)
        elif abs(xmin - length) < eps and abs(xmax - length) < eps:
            outlet_s.append(tag)
        elif (abs(zmin) < eps and abs(zmax) < eps) or (abs(ymin) < eps and abs(ymax) < eps):
            sym_s.append(tag)
        else:
            wall_s.append(tag)

    if inlet_s:
        gmsh.model.addPhysicalGroup(2, inlet_s, name="inlet")
    if outlet_s:
        gmsh.model.addPhysicalGroup(2, outlet_s, name="outlet")
    if sym_s:
        gmsh.model.addPhysicalGroup(2, sym_s, name="symmetry")
    if wall_s:
        gmsh.model.addPhysicalGroup(2, wall_s, name="wall")


def build_duct_preset(gmsh, lc: float, length: float, width: float, height: float):
    """Build a 3D rectangular duct with named inlet, outlet, and wall patches."""
    occ = gmsh.model.occ
    box = occ.addBox(0.0, 0.0, 0.0, length, width, height)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [box], name="fluid")

    inlet_s, outlet_s, wall_s = [], [], []
    eps = 1e-6 * max(length, width, height)
    for dim, tag in gmsh.model.getEntities(2):
        xmin, _, _, xmax, _, _ = gmsh.model.getBoundingBox(dim, tag)
        if abs(xmin) < eps and abs(xmax) < eps:
            inlet_s.append(tag)
        elif abs(xmin - length) < eps and abs(xmax - length) < eps:
            outlet_s.append(tag)
        else:
            wall_s.append(tag)

    gmsh.model.addPhysicalGroup(2, inlet_s, name="inlet")
    gmsh.model.addPhysicalGroup(2, outlet_s, name="outlet")
    gmsh.model.addPhysicalGroup(2, wall_s, name="wall")


def import_cad_and_tag(gmsh, input_path: Path, auto_axis: Optional[str]):
    ext = input_path.suffix.lower()
    if ext in {".step", ".stp", ".iges", ".igs", ".brep"}:
        gmsh.model.occ.importShapes(str(input_path))
        gmsh.model.occ.synchronize()
    elif ext == ".stl":
        gmsh.merge(str(input_path))
        # Classify triangles into surface patches by feature angle (40 deg)
        gmsh.model.mesh.classifySurfaces(math.radians(40.0), True, False, math.radians(180.0))
        gmsh.model.mesh.createGeometry()
        surfs = [tag for _, tag in gmsh.model.getEntities(2)]
        sl = gmsh.model.geo.addSurfaceLoop(surfs)
        gmsh.model.geo.addVolume([sl])
        gmsh.model.geo.synchronize()
    else:
        raise SystemExit(f"Unsupported CAD extension '{ext}'. Use .step/.stp/.iges/.brep/.stl")

    vols = [tag for _, tag in gmsh.model.getEntities(3)]
    if not vols:
        raise SystemExit("No 3D solid volume found in CAD file.")
    if not gmsh.model.getPhysicalGroups(3):
        gmsh.model.addPhysicalGroup(3, vols, name="fluid")

    if auto_axis and not gmsh.model.getPhysicalGroups(2):
        axis_idx = {"x": 0, "y": 1, "z": 2}[auto_axis.lower()]
        surfs = gmsh.model.getEntities(2)
        bboxes = [(tag, gmsh.model.getBoundingBox(2, tag)) for _, tag in surfs]
        gmin = min(bb[axis_idx] for _, bb in bboxes)
        gmax = max(bb[axis_idx + 3] for _, bb in bboxes)
        tol = 1e-4 * max(1e-9, gmax - gmin)
        inlet_s, outlet_s, wall_s = [], [], []
        for tag, bb in bboxes:
            if abs(bb[axis_idx] - gmin) < tol and abs(bb[axis_idx + 3] - gmin) < tol:
                inlet_s.append(tag)
            elif abs(bb[axis_idx] - gmax) < tol and abs(bb[axis_idx + 3] - gmax) < tol:
                outlet_s.append(tag)
            else:
                wall_s.append(tag)
        if inlet_s:
            gmsh.model.addPhysicalGroup(2, inlet_s, name="inlet")
        if outlet_s:
            gmsh.model.addPhysicalGroup(2, outlet_s, name="outlet")
        if wall_s:
            gmsh.model.addPhysicalGroup(2, wall_s, name="wall")


def audit_loaded_mesh(gmsh, vram_gb: float) -> Dict:
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(3)
    cell_counts: Dict[str, int] = {}
    total_cells = 0
    all_tags: List[int] = []
    type_names = {4: "tet4", 5: "hex8", 6: "prism6", 7: "pyramid5"}
    for et, tags in zip(elem_types, elem_tags):
        name = type_names.get(int(et), f"type_{et}")
        c = len(tags)
        cell_counts[name] = c
        total_cells += c
        all_tags.extend(tags.tolist())

    # Estimate internal + boundary faces (~2.1 * n_cells for tet, ~3.1 for hex)
    n_tet = cell_counts.get("tet4", 0)
    n_hex = cell_counts.get("hex8", 0)
    n_other = total_cells - n_tet - n_hex
    est_faces = int(2.1 * n_tet + 3.1 * n_hex + 2.6 * n_other)

    # Scaled Jacobian quality metric
    q_min = q_mean = q_p05 = None
    if all_tags:
        qual = gmsh.model.mesh.getElementQualities(all_tags, "minSJ")
        if len(qual) > 0:
            import numpy as np
            q = np.asarray(qual, dtype=float)
            q_min = round(float(q.min()), 4)
            q_p05 = round(float(np.percentile(q, 5)), 4)
            q_mean = round(float(q.mean()), 4)

    # Physical 2D boundary patches
    patches = []
    for dim, ptag in gmsh.model.getPhysicalGroups(2):
        pname = gmsh.model.getPhysicalName(dim, ptag) or f"patch_{ptag}"
        entities = gmsh.model.getEntitiesForPhysicalGroup(dim, ptag)
        n_bfaces = 0
        for ent in entities:
            _, btags, _ = gmsh.model.mesh.getElements(2, ent)
            n_bfaces += sum(len(t) for t in btags)
        patches.append({"name": pname, "tag": int(ptag), "faces": int(n_bfaces)})

    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
    vram_air_fp64 = estimate_vram_mb(total_cells, est_faces, n_species=1, turb=True, fp32=False)
    vram_h2_fp64 = estimate_vram_mb(total_cells, est_faces, n_species=9, turb=True, fp32=False)
    limit_mb = vram_gb * 1024.0

    return {
        "total_cells": total_cells,
        "cell_types": cell_counts,
        "estimated_faces": est_faces,
        "bbox_m": {
            "min": [round(xmin, 6), round(ymin, 6), round(zmin, 6)],
            "max": [round(xmax, 6), round(ymax, 6), round(zmax, 6)],
        },
        "quality_scaled_jacobian": {
            "min": q_min,
            "p05": q_p05,
            "mean": q_mean,
            "status": "PASS" if (q_min is not None and q_min > 0.05) else "WARN_LOW_QUALITY",
        },
        "boundary_patches": patches,
        "vram_preflight": {
            "gpu_budget_gb": vram_gb,
            "air_1sp_fp64_mb": vram_air_fp64["total_estimated_mb"],
            "air_1sp_fits": vram_air_fp64["total_estimated_mb"] < 0.90 * limit_mb,
            "h2_9sp_fp64_mb": vram_h2_fp64["total_estimated_mb"],
            "h2_9sp_fits": vram_h2_fp64["total_estimated_mb"] < 0.90 * limit_mb,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="HFOAM CAD -> Gmsh v4.1 mesher & VRAM pre-flight auditor")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Input CAD file (.step/.stp/.stl/.iges/.brep)")
    src.add_argument("--preset", choices=["nozzle", "duct"], help="Built-in parametric geometry preset")
    src.add_argument("--audit", type=Path, help="Audit an existing .msh file without remeshing")

    ap.add_argument("--out", type=Path, help="Output Gmsh v4.1 ASCII .msh path")
    ap.add_argument("--lc", type=float, default=0.005, help="Target mesh element size [m] (default: 0.005)")
    ap.add_argument("--auto-axis", choices=["x", "y", "z"], help="Auto-tag inlet/outlet along axis for CAD")
    ap.add_argument("--length", type=float, default=0.10, help="Preset length [m]")
    ap.add_argument("--r-in", type=float, default=0.025, help="Nozzle inlet radius [m]")
    ap.add_argument("--r-throat", type=float, default=0.012, help="Nozzle throat radius [m]")
    ap.add_argument("--r-out", type=float, default=0.020, help="Nozzle outlet radius [m]")
    ap.add_argument("--width", type=float, default=0.02, help="Duct width [m]")
    ap.add_argument("--height", type=float, default=0.02, help="Duct height [m]")
    ap.add_argument("--vram-gb", type=float, default=8.0, help="Target single-GPU VRAM budget [GB] (default: 8.0)")
    ap.add_argument("--json-out", type=Path, help="Optional path to save audit JSON")
    args = ap.parse_args()

    if not args.audit and not args.out:
        ap.error("--out is required when generating a mesh (--input or --preset)")

    gmsh = _require_gmsh()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        if args.audit:
            gmsh.open(str(args.audit))
        else:
            gmsh.model.add("hfoam_industrial")
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", args.lc * 0.4)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", args.lc)
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)

            if args.preset == "nozzle":
                build_nozzle_preset(gmsh, args.lc, args.length, args.r_in, args.r_throat, args.r_out)
            elif args.preset == "duct":
                build_duct_preset(gmsh, args.lc, args.length, args.width, args.height)
            else:
                import_cad_and_tag(gmsh, args.input, args.auto_axis)

            gmsh.model.mesh.generate(3)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            gmsh.write(str(args.out))

        report = audit_loaded_mesh(gmsh, args.vram_gb)
        if args.out:
            report["output_msh"] = str(args.out)
        if args.audit:
            report["audited_msh"] = str(args.audit)

        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(json.dumps(report, indent=2))
        return 0
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    sys.exit(main())
