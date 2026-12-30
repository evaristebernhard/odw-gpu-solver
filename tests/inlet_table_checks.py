"""Time/height profile interpolation, query, restart and optional cold-flow tests."""
import argparse
import math
from pathlib import Path
import tempfile

from inspect_checks import HEADER
from restart_checks import BACKGROUNDS, ROOT, run

SAMPLE = ROOT / 'examples/time_height.csv'
HEAD = 't_s,y_m,p_Pa,T_K,Mach,phi,Tv_K\n'


def query(tmp, exe, args, coords):
    flags = ''.join(f' --inflow_at {y},{t}' for y, t in coords)
    output = run(tmp, exe, args + ' --dry_run 1 ' + flags)
    lines = [s for s in output.splitlines() if s.startswith('inflow_at=')]
    assert len(coords) == len(lines)
    values = [dict(item.split('=') for item in line.split()) for line in lines]
    return [[float(row[k]) for k in ('p_Pa', 'T_K', 'Mach', 'phi', 'Tv_K')] for row in values]


def close(result, expected):
    assert len(result) == len(expected)
    for row, target in zip(result, expected):
        assert all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(row, target)), (row, target)


def check(tmp, exe, dim):
    base = BACKGROUNDS[dim] + ' --mode neq --chem 0 --out_fmt none '
    profile = tmp / 'profile.csv'
    original = SAMPLE.read_text()
    profile.write_text(original)
    args = base + '--inflow_csv profile.csv '
    close(query(tmp, exe, args, [(-1, 0), (.001, 1.e-8), (.0001, 2e-8), (.002, 3e-8), (1, 1)]), [
        [100000, 500, 1, .5, 400], [125000, 900, 3, 1.5, 650], [140000, 1100, 4, 2, 800],
        [132500, 1000, 3.25, 1.6, 800], [130000, 1000, 3, 1.4, 900]])
    close(query(tmp, exe, args + '--inflow_unsteady step --inflow_t_step 1e-8 --inflow_p_amp 0.1 '
                '--inflow_Tv_y0 650 --inflow_Tv_y1 650 --inflow_Tv_amp 0.1', [(.001, 1.e-8)]),
          [[137500, 900, 3, 1.5, 715]])
    run(tmp, exe, args + '--init_only 1 --restart_save initial')
    run(tmp, exe, args + '--restart_load initial --dry_run 1 --inflow_at 0,1')
    profile.write_text(original.replace('2e-8,0.001', '3e-8,0.001'))
    run(tmp, exe, args + '--restart_load initial --dry_run 1', 'checkpoint inflow')
    for bad in ('0', '0,-1', '0.5,1,1', '0,nan', 'inf,0'):
        run(tmp, exe, base + '--dry_run 1 --inflow_at ' + bad, '--inflow_at')
    for content in [HEAD + '0,1,101325,400,1,1,300\n0,1,101325,500,1,1,300',
                    HEAD + '0,2,101325,400,1,1,300\n0,1,101325,500,1,1,300',
                    HEAD + '1,0,101325,400,1,1,300\n0,1,101325,500,1,1,300',
                    HEAD + '0,1,101325,400,1,1,10',
                    HEAD + '0,1,101325,400,1,1,300,6']:
        profile.write_text(content)
        run(tmp, exe, args + '--dry_run 1', 'inflow CSV row')
    profile.write_text('y_m,t_s,p_Pa,T_K,Mach,phi\n0,0,101325,400,1,1\n')
    run(tmp, exe, args + '--dry_run 1', 'CSV header')
    profile.write_text('t,y,p,T,Ma,phi\n' + ''.join(
        f'{i},0,{100000+i},600,2,1\n' for i in range(1100)))
    close(query(tmp, exe, args, [(1, 1098.5)]), [[101098.5, 600, 2, 1, 600]])
    close(query(tmp, exe, args + '--Tv1 700', [(0, 0)]), [[100000, 600, 2, 1, 700]])
    print(exe, 'space-time table, endpoint holds, overrides and time fingerprints passed', flush=True)


def advance(tmp, exe, dim):
    args = (BACKGROUNDS[dim] + ' --mode neq --chem 0 --out_fmt none --theta 0 --Ma1 2 '
            '--T1 700 --Tv1 500 --dt_max 5e-9 --max_steps 11 --snap 0 --tend 5e-7 '
            '--inflow_csv profile.csv --restart_save state ')
    profile = tmp / 'profile.csv'

    def state(content, extra=''):
        profile.write_text(content)
        run(tmp, exe, args + extra)
        return (tmp / 'state').read_bytes()

    # Zone-independent time evolution and steady spatial profiles should
    # give exactly the same updates as their respective 1D representations.
    for axis, coords in [('t_s', ['0', '2e-8', '4e-8']), ('y_m', ['0', '.001', '.003'])]:
        fields = ['100000,600,1,.8,450', '130000,900,2,1,700', '110000,800,1.2,1.2,500']
        data = dict(zip(coords, fields))
        one = state(axis + ',p_Pa,T_K,Mach,phi,Tv_K\n' +
                    ''.join(f'{value},{data[value]}\n' for value in coords))
        expanded = HEAD
        for t in ['0', '2e-8', '4e-8']:
            for y in ['0', '.001', '.003']:
                expanded += f"{t},{y},{data[t if axis == 't_s' else y]}\n"
        two = state(expanded)
        assert one[HEADER.size:-8] == two[HEADER.size:-8], (exe, axis)
    content = SAMPLE.read_text()
    full = state(content)
    assert full[HEADER.size:-8] != two[HEADER.size:-8]
    partial = state(content, '--max_steps 5')
    (tmp / 'part').write_bytes(partial)
    assert state(content, '--restart_load part') == full
    print(exe, 'space-time table matches spatial and temporal limits, replay passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    for dim in BACKGROUNDS:
        with tempfile.TemporaryDirectory() as folder:
            test = advance if args.advance else check
            test(Path(folder), f'odw{dim}d_{args.backend}', dim)
