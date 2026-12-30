"""3D boundary/plane sampling on known fields, with optional inert time stepping."""
import argparse
import csv
import math
from pathlib import Path
import re
import tempfile

from restart_checks import ROOT, run

L, H, W = .006, .003, .0004
BASE = ('--nx 12 --ny 6 --nz 4 --theta 0 --Ma1 0.3 --mode neq --chem 0 --T1 600 --Tv1 450 '
        '--p1 101325 --out_fmt none --snap 0 --tend 1e-5 ')
SURF = ('--surface_csv sections.csv --surface_every 3 --wall_forces 1 --patch_stats 1 '
        '--plane_probe mid:x=0.003 --plane_probe across:y=0.00134 --plane_probe span:z=0.0002 ')


def near(actual, expected, tol=2e-6):
    assert math.isclose(float(actual), expected, rel_tol=tol, abs_tol=1e-13), (actual, expected)


def records(tmp, filename='sections.csv'):
    with (tmp / filename).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        assert None not in row and None not in row.values()
        assert all(math.isfinite(float(v)) for k, v in row.items()
                   if v and k not in ('kind', 'name', 'axis'))
    return rows


def setup(tmp, exe):
    dry = BASE + '--dry_run 1 '
    log = run(tmp, exe, dry + SURF)
    n = int(re.search(r'surface_cells=(\d+)', log).group(1))
    assert 0 < n < 12 * 6 * 4
    assert not (tmp / 'sections.csv').exists()
    for args, why in [
        ('--surface_every 1', 'requires --surface_csv'),
        (SURF + '--surface_every 0', 'positive integer'),
        (SURF + '--plane_probe mid:z=0.0001', 'duplicate --plane_probe'),
        (SURF + '--plane_probe bad:x=0.03', 'does not intersect'),
        (SURF + '--perf_json ./sections.csv', 'conflicting file paths'),
        (SURF + '--history_csv sections.csv', 'conflicting file paths'),
        (SURF + '--restart_save sections.csv', 'conflicting file paths'),
        (SURF + '--stop_file sections.csv', 'conflicting file paths'),
        (SURF + '--out_fmt vtk --out field --surface_csv field_123.vtk', 'conflicting file paths'),
    ]:
        run(tmp, exe, dry + args, why)
    assert not (tmp / 'sections.csv').exists()
    print(exe, 'surface geometry and path preflight passed', flush=True)


def uniform(tmp, exe, extra):
    cmd = (BASE + SURF + '--init_only 1 --noslip 1 --point_probe core:0.003,0.0015,0.0002 '
           '--point_csv point.csv --plane_probe edge:x=0 --plane_probe last:x=0.006 '
           '--plane_probe line,4:x=0.0035 ' + extra)
    log = run(tmp, exe, cmd)
    assert log.count('plane_probe=mid ') == log.count('wall_forces patch=wall ') == 1
    assert log.count('Patch summary') == 1
    point, = records_point(tmp)
    rows = records(tmp)
    assert all(r['step'] == '0' and float(r['time_s']) == 0 for r in rows)
    data = {(r['kind'], r['name']): r for r in rows}
    assert len(data) == len(rows)
    flow = float(point['rho_kg_m3']) * float(point['u_m_s']) * H * W
    for name, area, expected, axis in [('mid', H*W, flow, 'x'), ('edge', H*W, flow, 'x'),
                                       ('last', H*W, flow, 'x'), ('line,4', H*W, flow, 'x'),
                                       ('across', L*W, 0., 'y'), ('span', L*H, 0., 'z')]:
        cut = data['plane', name]
        assert cut['axis'] == axis and not cut['Fx_N']
        near(cut['area_m2'], area)
        near(cut['mdot_kg_s'], expected)
        near(cut['U_unif'], 1.)
        near(cut['Mach'], float(point['Mach']))
        assert float(cut['pt_Pa']) > float(cut['p_Pa'])
    for row in rows:
        near(row['T_K'], 600.)
        near(row['p_Pa'], 101325.)
        fractions = {k[2:]: float(v) for k, v in row.items() if k.startswith('Y_')}
        near(sum(fractions.values()), 1.)
        assert 'H2' in fractions and 'O2' in fractions
        for name, v in fractions.items():
            near(v, float(point['Y_' + name]))
            near(row['mdot_' + name + '_kg_s'], v * float(row['mdot_kg_s']))
    near(data['patch', 'inlet']['mdot_kg_s'], -flow)
    near(data['patch', 'outlet']['mdot_kg_s'], flow)
    wall = data['patch', 'wall']
    near(wall['area_m2'], L*W)
    near(wall['Fy_N'], -101325. * L * W)
    near(wall['mdot_kg_s'], 0.)
    assert float(wall['Fvx_N']) > 0 and not wall['axis'] and not wall['U_unif']
    print(exe, 'surface areas, species flows and pressure/shear loads passed', extra, flush=True)


def records_point(tmp):
    with (tmp / 'point.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def imported(tmp, exe):
    (tmp / 'mixed.msh').write_bytes((ROOT / 'tests/odw3d_mixed.msh').read_bytes())
    run(tmp, exe, BASE + '--msh mixed.msh --surface_csv sections.csv --init_only 1')
    rows = records(tmp)
    assert all(r['kind'] == 'patch' and not r['Fx_N'] for r in rows)
    print(exe, 'imported-mesh patches passed', flush=True)


def advance(tmp, exe):
    base = BASE + '--move_vy 2 --inflow_unsteady sin --inflow_p_amp 0.02 --inflow_freq 5000 '
    run(tmp, exe, base + '--max_steps 7 --restart_save plain')
    run(tmp, exe, base + SURF + '--max_steps 7 --restart_save full --history_csv run.csv --history_every 4')
    assert (tmp / 'plain').read_bytes() == (tmp / 'full').read_bytes()
    all_rows = records(tmp)
    assert sorted({int(r['step']) for r in all_rows}) == [0, 3, 6, 7]
    for row in all_rows:
        if row['kind'] == 'plane' and row['name'] == 'across':
            near(row['area_m2'], L*W)
        near(sum(float(v) for k, v in row.items() if k.startswith('mdot_') and k != 'mdot_kg_s'),
             float(row['mdot_kg_s']))
    run(tmp, exe, base + '--max_steps 4 --restart_save partial')
    run(tmp, exe, base + SURF + '--max_steps 7 --restart_load partial --restart_save resumed')
    assert (tmp / 'full').read_bytes() == (tmp / 'resumed').read_bytes()
    rows = records(tmp)
    assert sorted({int(r['step']) for r in rows}) == [4, 6, 7]
    assert [r for r in rows if int(r['step']) > 4] == [r for r in all_rows if int(r['step']) > 4]
    print(exe, 'surface time series, ALE and bytewise restart passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    exe = 'odw3d_' + args.backend
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        setup(tmp, exe)
        uniform(tmp, exe, '--mesh_type hex')
        uniform(tmp, exe, '--mesh_type tet')
        uniform(tmp, exe, '--nx 30 --ny 15 --nz 2 --overset 1 --ov_dx 80e-6 --ov_alpha 15')
        imported(tmp, exe)
        if args.advance:
            advance(tmp, exe)
