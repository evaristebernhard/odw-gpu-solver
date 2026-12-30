"""Short air-only smoke tests of generation, execution and comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import sod_check as sod


def check(folder, binary_dir, exe):
    nx, tau = 32, .025
    spec = folder / (exe + '.json')
    target = folder / exe
    spec.write_text(json.dumps(sod.case(nx, tau, exe)), encoding='utf-8')
    proc = subprocess.run([sys.executable, ROOT / 'tools/odw_case.py', 'run', spec,
                           '--bin-dir', binary_dir, '--set', 'max_steps=12', '--out-dir', target],
                          env=dict(os.environ, OMP_NUM_THREADS='2'), cwd=folder, timeout=90,
                          capture_output=True, text=True)
    job = target / 'case-0001'
    if proc.returncode:
        log = job / 'solver.log'
        raise RuntimeError(proc.stderr + proc.stdout + (log.read_text() if log.is_file() else ''))
    metrics, _, actual = sod.compare(job / 'points.csv', tau)
    print(exe, json.dumps(metrics, allow_nan=False))
    # Coarse-mesh regression only. This bound does not measure convergence.
    if metrics['nx'] != nx or metrics['steps'] > 12 or metrics['max_l1'] > .03:
        raise AssertionError(metrics)
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin-dir', type=Path, default=ROOT / 'build/air')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--gpu', action='store_true')
    mode.add_argument('--gpu-only', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for prefix in ('odw2d_', 'odw3d_'):
            if args.gpu_only:
                check(Path(tmp), args.bin_dir.resolve(), prefix + 'gpu')
                continue
            cpu = check(Path(tmp), args.bin_dir.resolve(), prefix + 'cpu')
            if args.gpu:
                gpu = check(Path(tmp), args.bin_dir.resolve(), prefix + 'gpu')
                error = max(abs(x - y) for a, b in zip(cpu, gpu) for x, y in zip(a, b))
                print(prefix[:-1], 'max normalized CPU/GPU difference', error)
                if error > 1e-4:
                    raise AssertionError(f'{prefix} backend mismatch')


if __name__ == '__main__':
    main()
