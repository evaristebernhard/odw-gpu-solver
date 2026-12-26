#!/usr/bin/env python3
"""
HFOAM Single-GPU Benchmark Suite (tools/hfoam_bench.py)

Business Line A (HFOAM Benchmark):
  - Auto-detects GPU model, VRAM, driver, CUDA version, CPU model
  - Runs standardized 2D / 3D GPU & CPU benchmark cases
  - Measures Million Cell-Updates Per Second (MCUPS / MLUPS), ms/step, peak VRAM,
    GPU temperature/power, and GPU vs CPU speedup
  - Emits machine-readable JSON + shareable Markdown report

Usage:
  python3 tools/hfoam_bench.py --suite quick --out bench_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent


def detect_hardware() -> Dict:
    info: Dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "gpu": None,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,temperature.gpu,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            info["gpu"] = {
                "name": parts[0],
                "vram_total_mb": float(parts[1]),
                "driver_version": parts[2],
                "idle_temp_c": float(parts[3]) if parts[3] not in ("", "[N/A]") else None,
                "power_limit_w": float(parts[4]) if len(parts) > 4 and parts[4] not in ("", "[N/A]") else None,
            }
    except Exception:
        pass
    return info


def query_gpu_telemetry() -> Dict[str, Optional[float]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "vram_used_mb": float(parts[0]) if parts[0] not in ("", "[N/A]") else None,
            "temp_c": float(parts[1]) if parts[1] not in ("", "[N/A]") else None,
            "power_w": float(parts[2]) if parts[2] not in ("", "[N/A]") else None,
        }
    except Exception:
        return {"vram_used_mb": None, "temp_c": None, "power_w": None}


def run_case(name: str, binary: Path, args: List[str], n_cells: int, workdir: Path) -> Dict:
    if not binary.exists():
        return {"name": name, "status": "SKIPPED_MISSING_BINARY", "binary": str(binary)}

    cmd = [str(binary), *args, "--out", str(workdir / name)]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 4)))

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=workdir, env=env, text=True, capture_output=True)
    wall_s = time.perf_counter() - t0
    telem = query_gpu_telemetry()

    if proc.returncode != 0:
        return {
            "name": name,
            "status": "FAILED",
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr.strip()[-400:],
        }

    # Parse steps & ms/step from solver stdout
    steps_match = re.findall(r"steps?=(\d+)", proc.stdout)
    steps = int(steps_match[-1]) if steps_match else None
    ms_match = re.findall(r"ms/step=([0-9.eE+-]+)", proc.stdout)
    ms_per_step = float(ms_match[-1]) if ms_match else (1000.0 * wall_s / steps if steps else None)
    mcu_s = (n_cells * steps / wall_s / 1e6) if (steps and wall_s > 0) else None

    return {
        "name": name,
        "status": "PASS",
        "binary": binary.name,
        "n_cells": n_cells,
        "steps": steps,
        "wall_time_s": round(wall_s, 4),
        "ms_per_step": round(ms_per_step, 4) if ms_per_step is not None else None,
        "mcups": round(mcu_s, 3) if mcu_s is not None else None,
        "gpu_telemetry": telem,
    }


def format_markdown(report: Dict) -> str:
    hw = report["hardware"]
    gpu = hw.get("gpu") or {}
    lines = [
        "# HFOAM Single-GPU Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: `{hw['timestamp_utc']}`",
        f"- **GPU**: `{gpu.get('name', 'N/A')}` ({gpu.get('vram_total_mb', 'N/A')} MB VRAM, Driver `{gpu.get('driver_version', 'N/A')}`)",
        f"- **CPU**: `{hw['cpu']}` ({hw['cpu_cores']} threads)",
        "",
        "| Case | Binary | Cells | Steps | Wall (s) | ms/step | MCUPS (M cells/s) | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['name']} | `{r.get('binary', '-')}` | {r.get('n_cells', '-')} | "
            f"{r.get('steps', '-')} | {r.get('wall_time_s', '-')} | "
            f"{r.get('ms_per_step', '-')} | {r.get('mcups', '-')} | {r['status']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="HFOAM Single-GPU Benchmark Runner")
    ap.add_argument("--suite", choices=["quick", "standard"], default="quick")
    ap.add_argument("--repo", type=Path, default=ROOT, help="Path to odw-gpu-solver root with compiled binaries")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON report path")
    ap.add_argument("--md-out", type=Path, default=None, help="Output Markdown report path")
    args = ap.parse_args()

    hw = detect_hardware()
    results = []
    with tempfile.TemporaryDirectory(prefix="hfoam_bench_") as td:
        workdir = Path(td)
        if args.suite == "quick":
            cases = [
                ("odw2d_gpu_eq_100um", args.repo / "odw2d_gpu",
                 ["--mode", "eq", "--dx", "100e-6", "--max_steps", "200", "--tend", "1e-3"], 150000),
                ("odw2d_cpu_eq_100um", args.repo / "odw2d_cpu",
                 ["--mode", "eq", "--dx", "100e-6", "--max_steps", "50", "--tend", "1e-3"], 150000),
                ("odw3d_gpu_hex_192x96x2", args.repo / "odw3d_gpu",
                 ["--mesh_type", "hex", "--nx", "192", "--ny", "96", "--nz", "2", "--mode", "eq", "--max_steps", "100", "--tend", "1e-3"],
                 192 * 96 * 2),
                ("odw3d_cpu_hex_96x48x2", args.repo / "odw3d_cpu",
                 ["--mesh_type", "hex", "--nx", "96", "--ny", "48", "--nz", "2", "--mode", "eq", "--max_steps", "30", "--tend", "1e-3"],
                 96 * 48 * 2),
            ]
        else:
            cases = [
                ("odw2d_gpu_eq_50um", args.repo / "odw2d_gpu",
                 ["--mode", "eq", "--dx", "50e-6", "--max_steps", "400", "--tend", "1e-3"], 600000),
                ("odw2d_gpu_neq_50um", args.repo / "odw2d_gpu",
                 ["--mode", "neq", "--dx", "50e-6", "--max_steps", "400", "--tend", "1e-3"], 600000),
                ("odw3d_gpu_hex_256x128x4", args.repo / "odw3d_gpu",
                 ["--mesh_type", "hex", "--nx", "256", "--ny", "128", "--nz", "4", "--mode", "eq", "--max_steps", "100", "--tend", "1e-3"],
                 256 * 128 * 4),
            ]

        for name, binary, cli_args, n_cells in cases:
            results.append(run_case(name, binary, cli_args, n_cells, workdir))

    report = {"suite": args.suite, "hardware": hw, "results": results}
    md = format_markdown(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
