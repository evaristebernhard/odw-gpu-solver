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


def thermal_inputs(tmp, exe, dim):
    base = BACKGROUNDS[dim] + ' --mode neq --dry_run 1 '
    table = tmp / 'profile.csv'
    for header in ('y_m,T_K,p_Pa,Mach,phi', 't_s,p_Pa,T_K,phi,Mach', 'time_ms,p_Pa,T_K,Mach,phi'):
        table.write_text(header + '\n0,101325,300,1,1\n')
        run(tmp, exe, base + '--inflow_csv profile.csv', 'CSV header')
    table.write_text('t_s,p_Pa,T_K,Mach,phi\n0,101325,90,1,1\n')
    run(tmp, exe, base + '--inflow_csv profile.csv', 'CSV row')
    table.write_text('\ufeff y , p , T , Ma , phi , Tv_K \n0,101325,300,1,1,110\n',
                     encoding='utf-8')
    run(tmp, exe, base + '--inflow_csv profile.csv')
    wave = base + '--inflow_unsteady sin '
    run(tmp, exe, wave + '--inflow_csv profile.csv --inflow_Tv_amp 0.15', 'inflow Tv')
    run(tmp, exe, wave + '--T1 120 --inflow_T_amp 0.2', 'inflow T')
    run(tmp, exe, wave + '--T1 300 --Tv1 20000 --inflow_Tv_amp 0.6', 'inflow Tv')
    run(tmp, exe, wave + '--T1 300 --inflow_T_y0 400 --inflow_T_y1 31000', 'inflow T')
    run(tmp, exe, base + '--T1 30001', '--T1')
    # A missing explicit Tv means both amplitudes apply to local T.
    run(tmp, exe, wave + '--T1 150 --inflow_T_amp 0.2 --inflow_Tv_amp 0.2', 'inflow Tv')
    run(tmp, exe, wave + '--T1 150 --Tv1 150 --inflow_T_amp 0.2 --inflow_Tv_amp 0.2')
    print(exe, 'thermal input limits and CSV column order passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    for dim in BACKGROUNDS:
        with tempfile.TemporaryDirectory() as tmp:
            file_safety(Path(tmp), f'odw{dim}d_{args.backend}', dim)
            thermal_inputs(Path(tmp), f'odw{dim}d_{args.backend}', dim)
