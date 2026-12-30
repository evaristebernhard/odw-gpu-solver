"""Checkpoint compatibility tests. Only the Python standard library is needed."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = Path(os.environ.get('ODW_BIN_DIR', ROOT)).resolve()
BACKGROUNDS = {2: '--dx 1e-4', 3: '--nx 10 --ny 5 --nz 2'}


def run(tmp, exe, args, error=None):
    cmd = [BIN_DIR / exe, *args.split()]
    p = subprocess.run(cmd, cwd=tmp, env=dict(os.environ, OMP_NUM_THREADS='2'),
                       text=True, capture_output=True, timeout=90)
    if error:
        assert p.returncode > 0 and error in p.stderr, (cmd, p)
    else:
        assert p.returncode == 0, (cmd, p)
    return p.stdout


def compatibility(tmp, exe, dim):
    base = BACKGROUNDS[dim] + ' --snap 0 --tend 1e-5 --max_steps 13'
    run(tmp, exe, base + ' --restart_save mid')
    saved = (tmp / 'mid').read_bytes()
    read = base + ' --restart_load mid --max_steps 17 --dry_run 1 '
    # Reordering options and using a different spelling of the same number is fine.
    run(tmp, exe, read + '--out next --T1 3e2 --out_fmt both --perf_json run.json')
    assert not (tmp / 'run.json').exists()
    for key in ('--chem 0', '--cfl 0.2', '--move_vy 2', '--move_freq 100',
                *(['--diff 1', '--lts 1'] if dim == 2 else ['--order 1', '--snap 1e-8'])):
        run(tmp, exe, read + key, 'model or time stepping')
    for key in ('--T1 400', '--phi 0.5', '--theta 30', '--inflow_bl_delta 1e-4'):
        run(tmp, exe, read + key, 'checkpoint inflow')
    run(tmp, exe, read + '--noslip 1', 'boundary conditions')
    run(tmp, exe, read + '--max_steps 12', '--max_steps precedes')
    run(tmp, exe, read + '--perf_json ./mid', 'conflicting file paths')
    assert (tmp / 'mid').read_bytes() == saved

    # Hash parsed inputs, so moving a table is fine and replacing its contents is not.
    data = 't_s,p_Pa,T_K,Mach,phi\n0,101325,300,7,1\n1e-6,110000,300,7,1\n'
    table = tmp / 'table.csv'
    table.write_text(data)
    (tmp / 'same.csv').write_text(data)
    run(tmp, exe, base + ' --inflow_csv table.csv --restart_save mid')
    run(tmp, exe, read + '--inflow_csv same.csv')
    table.write_text(data.replace('110000', '110001'))
    run(tmp, exe, read + '--inflow_csv table.csv', 'checkpoint inflow')
    if dim == 3:
        bc = tmp / 'patches.txt'
        bc.write_text('outlet:pressure_outlet:p=101325\n')
        run(tmp, exe, base + ' --bc_file patches.txt --restart_save mid')
        run(tmp, exe, read + '--bc outlet:pressure_outlet:p=101325')
        bc.write_text('outlet:pressure_outlet:p=101324\n')
        run(tmp, exe, read + '--bc_file patches.txt', 'boundary conditions')
    print(exe, 'checkpoint input checks passed', flush=True)


def periodic(tmp, exe, dim):
    # A failed final snapshot must leave an earlier *complete* checkpoint on disk.
    # Step 21 lies inside a ten-step CUDA graph, and the interval is not a multiple
    # of the 3D graph batch length either.
    base = (BACKGROUNDS[dim] + ' --snap 0 --tend 1e-5 --turb 2 --pasr 1 --noslip 1 '
            '--inflow_unsteady sin --inflow_p_amp 0.04 --move_vy 2')
    every = ' --restart_every 7 --restart_save periodic'
    run(tmp, exe, base + ' --restart_every 7 --dry_run 1', 'requires --restart_save')
    for bad in ('0', '-1', '2.5', '3x', '2147483648'):
        run(tmp, exe, base + every + ' --restart_every ' + bad, 'positive integer')
    run(tmp, exe, base + every + ' --dry_run 1')
    assert not (tmp / 'periodic').exists()
    blocked = tmp / ('blocked_neq_snap1.dat' if dim == 2 else 'blocked_27.dat')
    blocked.mkdir()
    log = run(tmp, exe, base + every + ' --out blocked --out_fmt tecplot --max_steps 27', 'error' if dim == 2 else 'odw3d:')
    assert re.findall(r'checkpoint_step=(\d+)', log) == ['7', '14', '21'], log
    run(tmp, exe, base + ' --restart_load periodic --max_steps 20 --dry_run 1', 'precedes')
    log = run(tmp, exe, base + every + ' --restart_load periodic --max_steps 43 --out resumed')
    assert re.findall(r'checkpoint_step=(\d+)', log) == ['28', '35', '42', '43'], log
    run(tmp, exe, base + ' --max_steps 43 --restart_save direct --out direct')
    assert (tmp / 'periodic').read_bytes() == (tmp / 'direct').read_bytes(), exe
    assert not list(tmp.glob('*.tmp.*'))
    print(exe, 'interruption and periodic restart passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--gpu', action='store_true', help='also check both CUDA binaries')
    mode.add_argument('--gpu-only', action='store_true')
    args = parser.parse_args()
    for backend in (['cpu', 'gpu'] if args.gpu else ['gpu'] if args.gpu_only else ['cpu']):
        for dim in BACKGROUNDS:
            with tempfile.TemporaryDirectory() as tmp:
                exe = f'odw{dim}d_{backend}'
                compatibility(Path(tmp), exe, dim)
                periodic(Path(tmp), exe, dim)


if __name__ == '__main__':
    main()
