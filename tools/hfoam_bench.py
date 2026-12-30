#!/usr/bin/env python3
"""
HFOAM Single-GPU Benchmark Suite (tools/hfoam_bench.py)

Business Line A (HFOAM Benchmark):
  - Auto-detects GPU model, VRAM, driver, CUDA version, CPU model
  - Runs standardized 2D / 3D GPU & CPU benchmark cases
  - Reads cell counts and loop timing from the solver's performance JSON
  - Records end-to-end process time and post-run telemetry separately
  - Emits machine-readable JSON + shareable Markdown report

Usage:
  python3 tools/hfoam_bench.py --suite quick --out bench_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import math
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


def run_case(name: str, binary: Path, args: List[str], workdir: Path) -> Dict:
    binary = binary.resolve()
    if not binary.exists():
        return {"name": name, "status": "SKIPPED_MISSING_BINARY", "binary": str(binary)}

    perf = workdir.resolve() / (name + ".json")
    cmd = [str(binary), *args, "--out", name, "--out_fmt", "none", "--snap", "0",
           "--perf_json", str(perf)]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 4)))

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=workdir, env=env, text=True, capture_output=True)
    wall_s = time.perf_counter() - t0
    telem = query_gpu_telemetry() if binary.name.endswith('_gpu') else None

    if proc.returncode != 0:
        return {
            "name": name,
            "status": "FAILED",
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr.strip()[-400:],
        }

    # Only the solver knows the total updates including foreground subcycles.
    try:
        info = json.loads(perf.read_text(encoding="utf-8"))
        if info["binary"] != binary.name:
            raise ValueError("performance JSON binary mismatch")
        for key in ("n_cells", "steps", "wall_s", "ms_per_step", "mcups"):
            if not (math.isfinite(info[key]) and info[key] > 0):
                raise ValueError(f"invalid performance metric {key}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"name": name, "binary": binary.name, "status": "FAILED",
                "stderr_tail": f"invalid --perf_json report: {exc}"}

    return {
        "name": name,
        "status": "PASS",
        "binary": binary.name,
        "n_cells": info["n_cells"],
        "steps": info["steps"],
        "wall_time_s": wall_s,
        "loop_s": info["wall_s"],
        "ms_per_step": info["ms_per_step"],
        "mcups": info["mcups"],
        "gpu_telemetry_after_exit": telem,
        "solver": info,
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
        "| Case | Binary | Cells | Steps | Process (s) | Loop (s) | ms/step | MCUPS (M cells/s) | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in report["results"]:
        def metric(key):
            return f"{r[key]:.6g}" if key in r else "-"
        lines.append(
            f"| {r['name']} | `{r.get('binary', '-')}` | {r.get('n_cells', '-')} | "
            f"{r.get('steps', '-')} | {metric('wall_time_s')} | {metric('loop_s')} | "
            f"{metric('ms_per_step')} | {metric('mcups')} | {r['status']} |"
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
                 ["--mode", "eq", "--dx", "100e-6", "--max_steps", "200", "--tend", "1e-3"]),
                ("odw2d_cpu_eq_100um", args.repo / "odw2d_cpu",
                 ["--mode", "eq", "--dx", "100e-6", "--max_steps", "50", "--tend", "1e-3"]),
                ("odw3d_gpu_hex_192x96x2", args.repo / "odw3d_gpu",
                 ["--mesh_type", "hex", "--nx", "192", "--ny", "96", "--nz", "2", "--mode", "eq", "--max_steps", "100", "--tend", "1e-3"]),
                ("odw3d_cpu_hex_96x48x2", args.repo / "odw3d_cpu",
                 ["--mesh_type", "hex", "--nx", "96", "--ny", "48", "--nz", "2", "--mode", "eq", "--max_steps", "30", "--tend", "1e-3"]),
            ]
        else:
            cases = [
                ("odw2d_gpu_eq_50um", args.repo / "odw2d_gpu",
                 ["--mode", "eq", "--dx", "50e-6", "--max_steps", "400", "--tend", "1e-3"]),
                ("odw2d_gpu_neq_50um", args.repo / "odw2d_gpu",
                 ["--mode", "neq", "--dx", "50e-6", "--max_steps", "400", "--tend", "1e-3"]),
                ("odw3d_gpu_hex_256x128x4", args.repo / "odw3d_gpu",
                 ["--mesh_type", "hex", "--nx", "256", "--ny", "128", "--nz", "4", "--mode", "eq", "--max_steps", "100", "--tend", "1e-3"]),
            ]

        for name, binary, cli_args in cases:
            results.append(run_case(name, binary, cli_args, workdir))

    report = {"suite": args.suite, "hardware": hw, "results": results}
    md = format_markdown(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return int(any(r["status"] == "FAILED" for r in results) or
               not any(r["status"] == "PASS" for r in results))


if __name__ == "__main__":
    sys.exit(main())
