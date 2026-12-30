"""CUDA-only V-T source, diagnostic, energy and checkpoint checks."""
import argparse
import math
from pathlib import Path
import re
import tempfile

from point_checks import rows
from restart_checks import run


BASE = '--mode neq --chem 1 --vt_only 1 --theta 0 --Ma1 0 --snap 0 --out_fmt none --dt_max 1e-8 '
GRID = {2: '--dx 2e-4 ', 3: '--nx 6 --ny 3 --nz 2 '}


def preflight(tmp, dim, exe):
    args = GRID[dim] + BASE
    for extra, error in [('--mode eq', '--mode neq'), ('--chem 0', '--chem 1'), ('--vt_only 2', '0 or 1')]:
        run(tmp, exe, args + '--dry_run 1 ' + extra, error)
    sizes = []
    for enabled in (0, 1):
        log = run(tmp, exe, args + f'--dry_run 1 --vt_only {enabled}')
        sizes.append(int(re.search(r'est_mem_bytes=(\d+)', log)[1]))
    assert sizes[1] < sizes[0], sizes
    # Dense NEQ needs just the second-tier index and remaining time.
    count = int(re.search(r'n_cells=(\d+)', log)[1])
    assert sizes[0] - sizes[1] == 12*count + (8 if dim == 2 else 0), sizes
    if dim == 3:
        pasr = run(tmp, exe, args+'--vt_only 0 --dry_run 1 --turb 2 --pasr 1')
        assert int(re.search(r'est_mem_bytes=(\d+)', pasr)[1]) == sizes[0] + 4*count
    run(tmp, exe, args + '--init_only 1 --restart_save initial')
    run(tmp, exe, args + '--dry_run 1 --restart_load initial')
    run(tmp, exe, args + '--dry_run 1 --restart_load initial --vt_only 0', 'model or time stepping')
    print(exe, 'V-T only validation, allocation and checkpoint isolation passed', flush=True)


def uniform(tmp, dim, exe, T, Tv, extra=''):
    z = ',0.0001' if dim == 3 else ''
    args = GRID[dim] + BASE + f'--T1 {T} --Tv1 {Tv} --max_steps 1 --history_csv h.csv ' + extra
    log = run(tmp, exe, args + ' --point_csv p.csv --point_probe mid:0.003,0.0015' + z)
    p, q = rows(tmp / 'p.csv')
    before, after = rows(tmp / 'h.csv')
    assert q['step'] == '1' and float(q['time_s']) == 1.e-8
    for name in p:
        if name.startswith('Y_') or name == 'rho_kg_m3':
            assert math.isclose(float(q[name]), float(p[name]), abs_tol=1.e-14, rel_tol=1.e-10), name
    for name in ('mass_kg', 'E_tot_J'):
        assert math.isclose(float(before[name]), float(after[name]), rel_tol=1.e-11), name
    t, tv = float(q['T_K']), float(q['Tv_K'])
    assert (Tv < tv < t < T) if Tv < T else (T < t < tv < Tv), (t, tv)
    assert math.isclose(float(after['max_abs_T_Tv_K']), abs(t-tv), rel_tol=1.e-10)
    if dim == 2:
        # A signed maximum must stay negative when all cells have Tv > T.
        match = re.search(r'maxT=([-\d.]+) K max\(T-Tv\)=([-\d.]+)', log)
        assert match and abs(float(match[1])-t) <= .051 and abs(float(match[2])-(t-tv)) <= .051, log
    print(exe, f'V-T only {T}/{Tv} K -> {t:.6f}/{tv:.6f} K {extra}', flush=True)
    return t, tv, float(q['p_Pa'])


def continuation(tmp, dim, exe):
    args = GRID[dim] + BASE + '--T1 1700 --Tv1 900 --max_steps 11 '
    run(tmp, exe, args + '--restart_save full')
    run(tmp, exe, args + '--max_steps 4 --restart_save part')
    run(tmp, exe, args + '--restart_load part --restart_save resumed --history_csv h.csv --history_every 3')
    assert (tmp / 'full').read_bytes() == (tmp / 'resumed').read_bytes()
    assert [int(row['step']) for row in rows(tmp / 'h.csv')] == [4, 6, 9, 11]
    grid = '--dx 1e-4 ' if dim == 2 else '--nx 30 --ny 15 --nz 2 --ov_nz 2 '
    z = ',0.0001' if dim == 3 else ''
    run(tmp, exe, grid + BASE + '--T1 2200 --Tv1 500 --overset 1 --ov_dx 8e-5 --ov_alpha 0 '
        f'--max_steps 1 --point_csv fg.csv --point_probe core:0.002,0.0008{z}')
    first, last = rows(tmp / 'fg.csv')
    assert first['grid'] == last['grid'] == 'fg'
    assert float(last['Tv_K']) > 501 and float(last['T_K']) < 2199, last
    print(exe, 'V-T only overset foreground and bytewise continuation passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--advance', action='store_true')
    opt = parser.parse_args()
    reference = {}
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for T, Tv in ((2200, 500), (1100, 2600)) if opt.advance else ():
            run(tmp, 'odw0d_gpu', f'--mode neq --vt_only 1 --T1 {T} --Tv1 {Tv} '
                '--dt 1e-8 --tend 1e-8 --summary_only 1 --out reference.csv')
            cell, = rows(tmp / 'reference.csv')
            reference[T, Tv] = tuple(float(cell[key]) for key in ('T_K', 'Tv_K', 'p_Pa'))
    for dim in (2, 3):
        exe = f'odw{dim}d_gpu'
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            preflight(tmp, dim, exe)
            if not opt.advance:
                continue
            for pair in ((2200, 500), (1100, 2600)):
                sample = uniform(tmp, dim, exe, *pair)
                for value, expected in zip(sample, reference[pair]):
                    assert math.isclose(value, expected, rel_tol=1.e-9), (pair, sample, expected)
            if dim == 2:
                uniform(tmp, dim, exe, 2200, 500, '--lts 1')
            continuation(tmp, dim, exe)


if __name__ == '__main__':
    main()
