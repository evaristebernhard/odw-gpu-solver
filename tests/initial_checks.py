"""Inspect real CPU/CUDA initial states without taking any time steps."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from restart_checks import BACKGROUNDS, BIN_DIR, ROOT, run


def read_fields(path, dim, zone=0):
    title, *zones = path.read_text().split('ZONE T=')
    lines = (title + zones[zone]).splitlines()
    names = re.findall(r'"([^"]+)"', lines[1])
    if dim == 2:
        return [dict(zip(names, map(float, line.split()))) for line in lines[3:]]
    nodes, cells = map(int, re.search(r'N=(\d+), E=(\d+)', lines[2]).groups())
    start = 3 + nodes * 3
    return [{name: float(lines[start + j * cells + i]) for j, name in enumerate(names[3:])}
            for i in range(cells)]


def near(value, target):
    assert math.isclose(value, target, abs_tol=.005, rel_tol=2e-6), (value, target)


def inspect(tmp, exe, dim):
    base = (BACKGROUNDS[dim] + ' --init_only 1 --mode neq --T1 600 --Ma1 1 --theta 0'
            ' --turb 2 --pasr 1 --out preview --out_fmt both ')
    boxes = ('--init_box x=0:0.003,T=800,p=90000,Mach=0.4,theta=90,phi=0.5 '
             '--init_box x=0.002:0.004,T=1500,Tv=700,p=130000,Mach=0,phi=0 ')
    first, second, total = (600, 600, 1800) if dim == 2 else (30, 40, 100)
    stem = 'preview_neq_init' if dim == 2 else 'preview_init'
    args = base + boxes + '--history_csv h.csv --perf_json stats.json --restart_save initial'
    log = run(tmp, exe, args + ' --dry_run 1')
    assert f'init_box=1 bg_cells={first} fg_cells=0' in log, log
    assert f'init_box=2 bg_cells={second} fg_cells=0' in log, log
    assert not list(tmp.iterdir())
    run(tmp, exe, base + f'--perf_json {stem}.vtk --dry_run 1', 'conflicting file paths')
    run(tmp, exe, args)
    assert not list(tmp.glob('*probes.csv'))
    info = json.loads((tmp / 'stats.json').read_text())
    assert info['steps'] == info['final_time'] == info['mcups'] == 0
    with (tmp / 'h.csv').open(newline='') as f:
        row, = csv.DictReader(f)
    assert int(row['step']) == 0 and float(row['time_s']) == 0
    near(float(row['T_max_K']), 1500)
    near(float(row['T_min_K']), 600)
    near(float(row['max_abs_T_Tv_K']), 800)
    near(float(row['Ma_max']), 1)
    assert (tmp / (stem + '.vtk')).stat().st_size > 500
    data = read_fields(tmp / (stem + '.dat'), dim)
    assert len(data) == total, len(data)
    counts = {800: 0, 1500: 0, 600: 0}
    for state in data:
        assert all(math.isfinite(v) for v in state.values())
        T = round(state['T'])
        counts[T] += 1
        near(state['T'], T)
        near(state['Tv'], 700 if T == 1500 else T)
        p = {800: 90000, 1500: 130000, 600: 101325}[T]
        near(state['p'], p)
        near(state['p_max_smokefoil'], p)
        near(state['Mach'], {800: .4, 1500: 0, 600: 1}[T])
        near(sum(v for k, v in state.items() if k.startswith('Y_')), 1)
        if T == 1500:
            assert state['Y_H2'] == 0
        if T == 800:
            assert state['v'] < 0 and abs(state['u']) < 1.e-8
        assert state['mu_t'] == 0
    assert counts == {800: first, 1500: second, 600: total - first - second}
    # Reading the checkpoint must leave the field unchanged and take no steps.
    run(tmp, exe, base + boxes + '--restart_load initial --restart_save reread --out copy')
    assert (tmp / 'initial').read_bytes() == (tmp / 'reread').read_bytes()
    assert (tmp / (stem + '.dat')).read_bytes() == (tmp / (stem.replace('preview', 'copy') + '.dat')).read_bytes()
    run(tmp, exe, base + boxes.replace('T=800,', 'T=801,') + '--restart_load initial --dry_run 1',
        'checkpoint inflow')
    for spec in ('x=0:0.1', 'x=1:0,T=500', 'T=500,T=600', 'T=nan', 'Tv=0', 'Mach=-1', 'q=0', 'p=0'):
        run(tmp, exe, base + '--dry_run 1 --init_box ' + spec, '--init_box')
    run(tmp, exe, base + '--dry_run 1 --init_box x=1:2,T=900', 'no cell centres')
    run(tmp, exe, base + '--dry_run 1 --init_box T=900 --init_box p=80000', 'no cell centres')
    run(tmp, exe, base + '--dry_run 1 --mode eq --init_box Tv=400', '--mode neq')
    axis = base + '--dry_run 1 --init_box z=0:0.0002,T=700'
    if dim == 2:
        run(tmp, exe, axis, 'requires a 3D mesh')
    else:
        assert 'bg_cells=50' in run(tmp, exe, axis)
    print(exe, 'initial fields, region selection and zero-step checkpoint passed', flush=True)


def check_tv_limits(tmp, exe, dim):
    # The point output uses the stored hint. Field output also needs to
    # recover the correct state when starting from a generic 1000 K guess.
    base = (BACKGROUNDS[dim] + ' --mode neq --init_only 1 --Ma1 0 --T1 1800 --out_fmt tecplot '
            '--init_box x=0:0.002,Tv=100 --init_box x=0.002:0.004,Tv=120 '
            '--init_box x=0.004:0.006,Tv=30000 --out limits --point_csv limits.csv ')
    z = ',0.0001' if dim == 3 else ''
    run(tmp, exe, base + ' '.join(f'--point_probe p{i}:{x},0.001{z}'
                                   for i, x in enumerate((.001, .003, .005))))
    name = 'limits_neq_init.dat' if dim == 2 else 'limits_init.dat'
    data = read_fields(tmp / name, dim)
    assert {round(row['Tv']) for row in data} == {100, 120, 30000}
    with (tmp / 'limits.csv').open(newline='') as f:
        points = list(csv.DictReader(f))
    assert len(points) == 3
    for point, expected in zip(points, [100, 120, 30000]):
        near(float(point['Tv_K']), expected)
        near(float(point['T_K']), 1800)


def check_meshes(tmp, exe, dim):
    base = '--mode neq --T1 600 --Ma1 0 --init_only 1 --out_fmt both '
    if dim == 2:
        subprocess.run([sys.executable, ROOT / 'gen_plot3d_sample.py', 'curved.xyz',
                        '--nx', '40', '--ny', '20'], cwd=tmp, check=True, capture_output=True)
        log = run(tmp, exe, base + '--grid curved.xyz --out curved --init_box x=0:0.002,y=0:0.001,T=960')
        rows = read_fields(tmp / 'curved_neq_init.dat', dim)
        for cell in rows:
            near(cell['T'], 960 if cell['X'] < .002 and cell['Y'] < .001 else 600)
        count = sum(r['T'] > 900 for r in rows)
        assert 0 < count < len(rows) and f'bg_cells={count} ' in log
        background = '--dx 1e-4'
    else:
        (tmp / 'mixed.msh').write_bytes((ROOT / 'tests/odw3d_mixed.msh').read_bytes())
        log = run(tmp, exe, base + '--msh mixed.msh --init_box x=0:1,T=820 --out mixed')
        assert 'init_box=1 bg_cells=' in log
        rows = read_fields(tmp / 'mixed_init.dat', dim)
        assert any(abs(r['T'] - 820) < .005 for r in rows)
        background = '--nx 30 --ny 15 --nz 2'
    overset = base + background + ' --overset 1 --ov_dx 80e-6 --ov_alpha 15 --out overlap '
    log = run(tmp, exe, overset + '--init_box Mach=0,T=750,Tv=500')
    prefix = 'overlap_neq' if dim == 2 else 'overlap'
    counts = re.search(r'init_box=1 bg_cells=(\d+) fg_cells=(\d+)', log)
    assert counts, log
    for index, count in enumerate(map(int, counts.groups())):
        assert count > 0
        stem = prefix + ('_fg' if index else '') + '_init.vtk'
        assert (tmp / stem).is_file()
        rows = read_fields(tmp / (prefix + '_init.dat'), dim, index)
        assert count == len(rows)
        for row in rows:
            near(row['T'], 750)
            near(row['Tv'], 500)
    print(exe, 'imported and overset initial fields passed', flush=True)


def case_runner(tmp, backend):
    target = tmp / 'result'
    cmd = [sys.executable, ROOT / 'tools/odw_case.py', 'init', ROOT / 'examples/initial_regions.json',
           '--backend', backend, '--bin-dir', BIN_DIR, '--out-dir', target]
    p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=90)
    assert not p.returncode, p
    job, = json.loads((target / 'manifest.json').read_text())['jobs']
    assert job['initial_regions'] == ['init_box=1 bg_cells=800 fg_cells=0',
                                      'init_box=2 bg_cells=200 fg_cells=0']
    folder = target / job['id']
    assert len(job['probes']) == 3
    with (folder / 'points.csv').open(newline='') as f:
        points = list(csv.DictReader(f))
    assert [r['name'] for r in points] == ['left', 'centre', 'right']
    for point, T in zip(points, [800, 1500, 600]):
        near(float(point['T_K']), T)
    for name in ('flow_neq_init.vtk', 'flow_neq_init.dat', 'state.odwrst', 'history.csv'):
        assert (folder / name).is_file(), name
    with (target / 'summary.csv').open(newline='') as f:
        row, = csv.DictReader(f)
    assert row['steps'] == '0' and row['status'] == 'ok'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        case_runner(Path(tmp), opts.backend)
    for dim in BACKGROUNDS:
        with tempfile.TemporaryDirectory() as tmp:
            inspect(Path(tmp), f'odw{dim}d_{opts.backend}', dim)
            check_tv_limits(Path(tmp), f'odw{dim}d_{opts.backend}', dim)
            check_meshes(Path(tmp), f'odw{dim}d_{opts.backend}', dim)
