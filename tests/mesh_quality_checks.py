"""Grid diagnostics on actual host/device binaries. No time integration."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

from restart_checks import BACKGROUNDS, ROOT, run

sys.path.insert(0, str(ROOT))
from gen_plot3d_sample import write_plot3d


def near(x, y):
    assert math.isclose(x, y, rel_tol=1.e-10, abs_tol=1.e-15), (x, y)


def quality(tmp, exe, grid, opts='--mesh_quality 1'):
    output = run(tmp, exe, f'--chem 0 --out_fmt none --dry_run 1 {grid} {opts} --perf_json dry.json')
    assert not (tmp / 'dry.json').exists()
    return [json.loads(s.partition('=')[2]) for s in output.splitlines() if s.startswith('mesh_quality=')]


def two_d(tmp, exe):
    q, = quality(tmp, exe, '--dx 1e-4')
    assert (q['cells'], q['interior_faces'], q['boundary_faces']) == (1800, 3510, 180)
    assert q['dimension'] == 2 and q['max_nonorth_deg'] == 0 and q['max_cell_ratio'] == 1
    near(q['total_measure'], .006*.003)
    near(q['min_h_m'], 1e-4)
    # x = xi + eta, y = +/- eta. The first column is half as wide as the rest.
    for sign in (1, -1):
        x = [(i+j)*.001 for j in range(5) for i in (0, 1, 3, 5, 7, 9)]
        y = [sign*j*.001 for j in range(5) for _ in range(6)]
        write_plot3d(tmp / 'skew.xyz', 6, 5, x, y)
        grid = '--grid skew.xyz'
        q, = quality(tmp, exe, grid, '--max_nonorth_deg 45 --max_cell_ratio 2 --min_cell_h .0007')
        assert (q['cells'], q['interior_faces'], q['boundary_faces']) == (20, 31, 18)
        near(q['total_measure'], 36e-6)
        near(q['min_h_m'], .001 / math.sqrt(2))
        assert q['min_h_cell'] % 5 == 0
        near(q['max_nonorth_deg'], 45)
        near(q['max_cell_ratio'], 2)
        assert q['max_ratio_owner'] % 5 == 0 and q['max_ratio_neighbour'] == q['max_ratio_owner']+1
        assert q['max_closure_rel'] < 1e-14
        for args, msg in (('--max_nonorth_deg 44', 'owner='), ('--max_cell_ratio 1.99', 'neighbour='),
                          ('--min_cell_h 0.00071', 'cell=')):
            run(tmp, exe, f'{grid} --init_only 1 --chem 0 {args} --mesh_quality 0 '
                '--out_fmt none --history_csv blocked.csv --perf_json blocked.json', msg)
            assert not any(tmp.glob('blocked.*'))


def three_d(tmp, exe):
    grid = '--nx 10 --ny 5 --nz 2'
    q, = quality(tmp, exe, grid, '--max_nonorth_deg 0 --max_cell_ratio 1')
    assert (q['cells'], q['interior_faces'], q['boundary_faces']) == (100, 220, 160)
    assert q['dimension'] == 3
    near(q['total_measure'], .006*.003*.0004)
    near(q['min_h_m'], .0002)
    tet, = quality(tmp, exe, grid + ' --mesh_type tet')
    near(tet['total_measure'], q['total_measure'])
    # Alternating five-tet decomposition with a double-volume centre tetrahedron.
    assert tet['cells'] == 500 and tet['max_nonorth_deg'] > 0 and tet['max_closure_rel'] < 1e-14
    near(tet['max_cell_ratio'], 2)
    single, = quality(tmp, exe, '--nx 1 --ny 1 --nz 1')
    assert single['interior_faces'] == 0 and single['max_nonorth_owner'] == single['max_ratio_owner'] == -1
    (tmp / 'mixed.msh').write_bytes((ROOT / 'tests/odw3d_mixed.msh').read_bytes())
    mixed, = quality(tmp, exe, '--msh mixed.msh')
    assert (mixed['cells'], mixed['interior_faces'], mixed['boundary_faces']) == (4, 3, 14)
    near(mixed['total_measure'], 2)
    near(mixed['min_measure'], 1/6)
    near(mixed['max_measure'], 1)
    near(mixed['max_cell_ratio'], 3)
    near(mixed['max_nonorth_deg'], math.degrees(math.atan(1/5)))
    run(tmp, exe, '--msh mixed.msh --dry_run 1 --max_cell_ratio 2.5', 'owner=')


def common(tmp, exe, dim):
    base = BACKGROUNDS[dim]
    assert not quality(tmp, exe, base, '')
    for option in ('--mesh_quality 2', '--max_nonorth_deg nan', '--max_nonorth_deg 181',
                   '--max_cell_ratio .5', '--min_cell_h 0', '--min_cell_h 1mm'):
        run(tmp, exe, f'{base} --dry_run 1 {option}', option.split()[0])
    grid = ('--dx 1e-4' if dim == 2 else '--nx 30 --ny 15 --nz 2') + ' --overset 1 --ov_dx 8e-5 --ov_alpha 15'
    data = quality(tmp, exe, grid)
    assert [q['grid'] for q in data] == ['bg', 'fg']
    assert data[1]['cells'] > 0 and data[1]['min_h_m'] < data[0]['min_h_m']
    run(tmp, exe, grid + ' --chem 0 --out_fmt none --init_only 1 --mesh_quality 1 --perf_json stats.json')
    perf = json.loads((tmp / 'stats.json').read_text())
    assert perf['mesh_quality'] == data and perf['steps'] == 0
    assert sum(q['cells'] for q in data) == perf['n_cells']
    run(tmp, exe, grid + ' --dry_run 1 --min_cell_h 9e-5', 'grid=fg')
    print(exe, 'mesh quality passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    backend = parser.parse_args().backend
    for dimension, check in ((2, two_d), (3, three_d)):
        binary = f'odw{dimension}d_{backend}'
        with tempfile.TemporaryDirectory() as temp:
            check(Path(temp), binary)
            common(Path(temp), binary, dimension)
