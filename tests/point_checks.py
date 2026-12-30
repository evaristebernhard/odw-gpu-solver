"""Probe placement and optional short, chemistry-free sampling checks."""
import argparse
import csv
import math
from pathlib import Path
import tempfile

from restart_checks import BACKGROUNDS, run


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def near(actual, expected):
    assert math.isclose(float(actual), expected, rel_tol=5e-6, abs_tol=1e-9), (actual, expected)


def placement(tmp, exe, dim):
    z = ',0.0001' if dim == 3 else ''
    grid = '--dx 0.0001' if dim == 2 else '--nx 30 --ny 15 --nz 2 --ov_nz 2'
    base = (grid + ' --init_only 1 --mode neq --overset 1 --ov_dx 8e-5 --ov_alpha 0'
            ' --out_fmt none --T1 600 --theta 0 --Ma1 1.2 --point_csv points.csv '
            '--init_box x=0.0018:0.0022,T=1100,Tv=700,Mach=0,p=88000,phi=0 ')
    probes = f'--point_probe core:0.002,0.0008{z} --point_probe exit-1:0.0051,0.0015{z}'
    log = run(tmp, exe, base + probes + ' --dry_run 1')
    assert 'point_probe=core grid=fg' in log and 'point_probe=exit-1 grid=bg' in log, log
    assert not (tmp / 'points.csv').exists()
    for extra, message in [
            ('', 'require --point_probe'),
            ('--point_probe missing:1', 'invalid --point_probe'),
            (f'--point_probe bad,name:0,0{z}', 'invalid --point_probe'),
            (f'--point_probe too:0,0{z},0', 'invalid --point_probe'),
            (f'--point_probe NaN:nan,0{z}', 'invalid --point_probe'),
            (probes + f' --point_probe core:0,0{z}', 'duplicate --point_probe'),
            (probes + ' --point_every 0', 'positive integer'),
            (probes + ' --point_max_dist -1', 'positive distance'),
            (probes + f' --point_probe far:1,1{z} --point_max_dist 1e-3', 'exceeds --point_max_dist'),
            (probes + ' --perf_json ./points.csv', 'conflicting file paths'),
            (probes + ' --history_csv ./points.csv', 'conflicting file paths')]:
        run(tmp, exe, base + '--dry_run 1 ' + extra, message)
    run(tmp, exe, BACKGROUNDS[dim] + ' --dry_run 1 ' + probes, 'requires --point_csv')
    run(tmp, exe, base + probes)
    core, outer = rows(tmp / 'points.csv')
    assert core['grid'] == 'fg' and outer['grid'] == 'bg'
    for r in (core, outer):
        assert int(r['step']) == 0 and float(r['time_s']) == 0
        assert float(r['distance_m']) < 8e-5
        near(sum(float(v) for k, v in r.items() if k.startswith('Y_')), 1.)
        near(r['w_m_s'], 0.)
    for key, value in [('T_K', 1100), ('Tv_K', 700), ('Mach', 0), ('p_Pa', 88000), ('Y_H2', 0)]:
        near(core[key], value)
    for key, value in [('T_K', 600), ('Tv_K', 600), ('Mach', 1.2), ('p_Pa', 101325)]:
        near(outer[key], value)
    print(exe, 'point locations, fields and validation passed', flush=True)


def cadence(tmp, exe, dim):
    z = ',0.0001' if dim == 3 else ''
    base = (BACKGROUNDS[dim] + ' --chem 0 --out_fmt none --snap 0 --tend 5e-7 --mode eq '
            '--T1 450 --theta 0 --Ma1 0.4 --move_vy 2 --dt_max 1e-9 --max_steps 11 ')
    probes = (f'--point_probe A:0.001,0.001{z} --point_probe B:0.004,0.001{z}'
              ' --point_csv p.csv --point_every 3 --history_csv h.csv --history_every 4 ')
    run(tmp, exe, base + '--restart_save reference')
    run(tmp, exe, base + probes + '--restart_save sampled --restart_every 5')
    assert (tmp / 'sampled').read_bytes() == (tmp / 'reference').read_bytes()
    data = rows(tmp / 'p.csv')
    assert [int(r['step']) for r in data] == [i for i in (0, 3, 6, 9, 11) for _ in range(2)]
    assert [int(r['step']) for r in rows(tmp / 'h.csv')] == [0, 4, 8, 11]
    assert [r['name'] for r in data] == ['A', 'B'] * 5
    for i, r in enumerate(data):
        step = int(r['step'])
        assert abs(float(r['time_s']) - step * 1e-9) < 1e-15
        assert abs(float(r['y_m']) - float(data[i % 2]['y_m']) - 2 * step * 1e-9) < 1e-14
        assert float(r['T_K']) > 0 and float(r['p_Pa']) > 0
    run(tmp, exe, base + '--max_steps 7 --restart_save mid')
    run(tmp, exe, base + probes + '--restart_load mid --restart_save resumed')
    assert [int(r['step']) for r in rows(tmp / 'p.csv')] == [7, 7, 9, 9, 11, 11]
    assert [int(r['step']) for r in rows(tmp / 'h.csv')] == [7, 8, 11]
    assert (tmp / 'resumed').read_bytes() == (tmp / 'reference').read_bytes()
    run(tmp, exe, base + probes + '--restart_load mid --init_only 1')
    assert [int(r['step']) for r in rows(tmp / 'p.csv')] == [7, 7]
    print(exe, 'independent probe cadence, ALE displacement and replay passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--advance', action='store_true', help='check sampling over eleven cold-flow steps')
    args = parser.parse_args()
    for dimension in BACKGROUNDS:
        with tempfile.TemporaryDirectory() as folder:
            test = cadence if args.advance else placement
            test(Path(folder), f'odw{dimension}d_{args.backend}', dimension)
