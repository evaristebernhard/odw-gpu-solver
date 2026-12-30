"""Configuration-only checks for the real binaries. Never advance a CFD step."""
import argparse
import os
from pathlib import Path
import tempfile

from restart_checks import BACKGROUNDS, run


def file_safety(tmp, exe, dim):
    table = tmp / 'inlet.csv'
    table.write_text('t_s,p_Pa,T_K,Mach,phi\n0,101325,300,7,1\n1e-6,110000,300,7,1\n')
    os.link(table, tmp / 'hardlink')
    if dim == 3:
        (tmp / 'patches.txt').write_text('outlet:pressure_outlet:p=101325\n')
    expected = {p.name: p.read_bytes() for p in tmp.iterdir()}
    base = BACKGROUNDS[dim] + ' --dry_run 1 --out case --mode neq --inflow_csv inlet.csv '
    stem = 'case_neq_snap123' if dim == 2 else 'case_123'
    for args in ('--history_csv ./inlet.csv', '--perf_json hardlink', '--restart_save inlet.csv',
                 f'--restart_save ./{stem}.vtk', f'--out_fmt both --perf_json {stem}.dat',
                 '--history_csv out.csv --perf_json ./out.csv'):
        run(tmp, exe, base + args, 'conflicting file paths')
    if dim == 2:
        run(tmp, exe, base + '--history_csv case_neq_probes.csv', 'conflicting file paths')
    else:
        run(tmp, exe, base + '--bc_file patches.txt --perf_json patches.txt', 'conflicting file paths')
    # Files in a different directory and disabled formats do not collide.
    log = run(tmp, exe, base + f'--out_fmt none --perf_json {stem}.vtk --history_csv history.csv')
    assert f'dry_run binary={exe}' in log
    run(tmp, exe, base + f'--out sub/case --restart_save {stem}.vtk')
    assert {p.name: p.read_bytes() for p in tmp.iterdir()} == expected
    print(exe, 'preflight aliases and output isolation passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    for dim in BACKGROUNDS:
        with tempfile.TemporaryDirectory() as tmp:
            file_safety(Path(tmp), f'odw{dim}d_{args.backend}', dim)
