#!/usr/bin/env python3
"""Plan, preflight or time the standalone 2D and 3D CUDA solvers.

--plan prints argument vectors without querying a device or spawning a process.
--preflight calls each solver with --dry_run 1. Timed runs use independent
working directories and read performance counters from the solver JSON.
"""

from __future__ import annotations

import argparse
import json
import platform
import shlex
import statistics
import math
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
# nvidia-smi reports memory in MiB. The CUDA --perf_json and --dry_run
# contracts use 1e6 bytes per MB.
MIB_TO_MB = 2**20 / 1.e6


def detect_hardware() -> Dict:
    info: Dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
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
        # CUDA_VISIBLE_DEVICES may select a different GPU from the first
        # physical nvidia-smi row. Avoid attributing another GPU's metadata.
        if len(out.splitlines()) == 1:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            info["gpu"] = {
                "name": parts[0],
                "vram_total_mb": float(parts[1])*MIB_TO_MB,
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
        if len(out.splitlines()) != 1:
            return {}
        parts = [p.strip() for p in out.split(",")]
        return {
            "vram_used_mb": float(parts[0])*MIB_TO_MB if parts[0] not in ("", "[N/A]") else None,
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
    cmd = command(name, binary, args, perf)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=workdir, text=True, capture_output=True)
    except OSError as exc:
        return failure(name, binary, str(exc))
    wall_s = time.perf_counter() - t0
    telem = query_gpu_telemetry() if binary.name.endswith('_gpu') else None

    if proc.returncode != 0:
        return {
            "name": name,
            "binary": binary.name,
            "status": "FAILED",
            "returncode": proc.returncode,
            "stderr_tail": (proc.stderr or proc.stdout or f'exit {proc.returncode}').strip()[-400:],
        }

    # Only the solver knows the total updates including foreground subcycles.
    try:
        info = json.loads(perf.read_text(encoding="utf-8"))
        if info["binary"] != binary.name:
            raise ValueError("performance JSON binary mismatch")
        for key in ("n_cells", "steps"):
            if type(info[key]) is not int or info[key] <= 0:
                raise ValueError(f"invalid performance counter {key}")
        for key in ("wall_s", "ms_per_step", "mcups"):
            if type(info[key]) not in (float, int) or not (math.isfinite(info[key]) and info[key] > 0):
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
    successful = next((r for r in report['results'] if r['status'] == 'PASS'), None)
    if successful:
        solver = successful.get('samples', [successful])[0]['solver']
        if solver.get('gpu_name') and solver['gpu_name'] != gpu.get('name'):
            gpu = dict(name=solver['gpu_name'], vram_total_mb=solver.get('vram_total_mb', 'N/A'))
    lines = [
        "# ODW CUDA benchmark",
        "",
        f"- Measured at `{hw['timestamp_utc']}`",
        f"- GPU `{gpu.get('name', 'N/A')}` ({gpu.get('vram_total_mb', 'N/A')} MB VRAM, driver `{gpu.get('driver_version', 'N/A')}`)",
        f"- Medians of {report.get('repeat', 1)} run(s) after {report.get('warmup', 0)} warm-up run(s) per case",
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
    for r in report['results']:
        if r.get('stderr_tail'):
            lines.extend(['', r['name'], '', '    ' + r['stderr_tail'].replace("\n", "\n    ")])
    return "\n".join(lines) + "\n"


def suite_cases(suite, folder):
    """Stable case names make reports comparable across builds."""
    def flow2d(mode, spacing, steps):
        return (f'odw2d_gpu_{mode}_{spacing}um', folder/'odw2d_gpu',
                ['--mode', mode, '--dx', f'{spacing}e-6', '--max_steps', str(steps), '--tend', '1e-3'])

    def flow3d(nx, ny, nz):
        return (f'odw3d_gpu_hex_{nx}x{ny}x{nz}', folder/'odw3d_gpu',
                ['--mesh_type', 'hex', '--nx', str(nx), '--ny', str(ny), '--nz', str(nz),
                 '--mode', 'eq', '--max_steps', '100', '--tend', '1e-3'])

    if suite == 'quick':
        return [flow2d('eq', 100, 200), flow3d(192, 96, 2)]
    return [flow2d('eq', 50, 400), flow2d('neq', 50, 400), flow3d(256, 128, 4)]


def command(name, binary, args, perf):
    return [str(binary), *args, '--out', name, '--out_fmt', 'none', '--snap', '0',
            '--perf_json', str(perf)]


def failure(name, binary, why):
    return dict(name=name, binary=binary.name, status='FAILED', stderr_tail=why.strip()[-400:])


def preflight(name, binary, args, folder):
    cmd = command(name, binary, args, name+'.json') + ['--dry_run', '1']
    try:
        p = subprocess.run(cmd, cwd=folder, text=True, capture_output=True)
        if p.returncode:
            return failure(name, binary, p.stderr or p.stdout or f'exit {p.returncode}')
        line, = [s for s in p.stdout.splitlines() if s.startswith('dry_run ')]
        info = dict(item.split('=', 1) for item in shlex.split(line)[1:])
        cells, memory = int(info['n_cells']), int(info['est_mem_bytes'])
        free = float(info['vram_free_mb'])
        if info['binary'] != binary.name or min(cells, memory) <= 0 or not math.isfinite(free) or free <= 0:
            raise ValueError('invalid CUDA preflight data')
        return dict(name=name, binary=binary.name, status='READY', n_cells=cells,
                    est_mem_bytes=memory, gpu_name=info['gpu_name'], vram_free_mb=free, steps=0)
    except (OSError, ValueError, KeyError) as exc:
        return failure(name, binary, str(exc))


def measure(case, warmup, repeat):
    name, binary, args = case
    samples = []
    for i in range(warmup + repeat):
        # A successful process that forgets its JSON must never inherit
        # the preceding repetition's metrics or leave output in the repo.
        with tempfile.TemporaryDirectory(prefix='odw-bench-') as temp:
            row = run_case(name, binary, args, Path(temp))
        if row['status'] != 'PASS':
            row['phase'] = 'warmup' if i < warmup else 'measured'
            row['sample_index'] = i+1 if i < warmup else i+1-warmup
            return row
        if i >= warmup:
            samples.append(row)
    if repeat == 1:
        return samples[0]
    if len({(r['steps'], r['n_cells'], r['solver'].get('gpu_name')) for r in samples}) != 1:
        return failure(name, binary, 'inconsistent work or device across repetitions')
    first = samples[0]
    result = {key: first[key] for key in ('name', 'binary', 'n_cells', 'steps', 'status')}
    for field in ('wall_time_s', 'loop_s', 'ms_per_step', 'mcups'):
        result[field] = statistics.median(r[field] for r in samples)
    result['samples'] = samples
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ODW CUDA benchmark runner")
    ap.add_argument('--suite', choices=['quick', 'standard'], default='quick')
    ap.add_argument('--bin-dir', '--repo', type=Path, default=ROOT, help='Directory of CUDA executables')
    ap.add_argument('--out', type=Path, help='Write JSON report')
    ap.add_argument('--md-out', type=Path, help='Write Markdown timing report')
    ap.add_argument('--warmup', type=int, default=0, help='Untimed runs before each timed case')
    ap.add_argument('--repeat', type=int, default=1, help='Report medians of N independent runs per case')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Print JSON commands without launching any processes')
    mode.add_argument('--preflight', action='store_true', help='Check CUDA setup and memory without stepping')
    args = ap.parse_args(argv)
    if args.warmup < 0 or args.repeat < 1:
        ap.error('--warmup must be nonnegative and --repeat must be positive')
    if (args.plan or args.preflight) and args.md_out:
        ap.error('--md-out requires a timing run')
    cases = suite_cases(args.suite, args.bin_dir.resolve())
    files = [p for p in (args.out, args.md_out) if p]
    inputs = [case[1] for case in cases]
    for i, file in enumerate(files):
        for other in files[:i]+inputs:
            if file.resolve() == other.resolve() or (file.exists() and other.exists() and file.samefile(other)):
                ap.error(f'conflicting file paths {file} and {other}')

    report = dict(suite=args.suite, warmup=args.warmup, repeat=args.repeat)
    if args.plan:
        report.update(mode='plan', results=[
            dict(name=name, argv=command(name, exe, cli, name+'.json')) for name, exe, cli in cases])
    elif args.preflight:
        with tempfile.TemporaryDirectory(prefix='odw-preflight-') as temp:
            report.update(mode='preflight', results=[preflight(*case, Path(temp)) for case in cases])
    else:
        missing = [str(binary) for _, binary, _ in cases if not binary.is_file()]
        if missing:
            ap.error('missing CUDA executables ' + ', '.join(sorted(set(missing))))
        report.update(mode='timing', hardware=detect_hardware(),
                      results=[measure(case, args.warmup, args.repeat) for case in cases])
    raw = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(raw+'\n', encoding='utf-8')
    if args.plan or args.preflight:
        print(raw)
        return int(any(r.get('status') == 'FAILED' for r in report['results']))
    md = format_markdown(report)
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding='utf-8')
    print(md)
    return int(any(r['status'] != 'PASS' for r in report['results']))


if __name__ == '__main__':
    sys.exit(main())
