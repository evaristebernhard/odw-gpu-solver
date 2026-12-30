"""CUDA field packing and transfer accounting. Initialization only."""
import json
import math
from pathlib import Path
import re
import tempfile

from initial_checks import read_fields
from mesh_quality_checks import write_plot3d
from restart_checks import run


BASE = ('--init_only 1 --Ma1 0.4 --theta 0 --T1 1250 --Tv1 700 --mode neq --turb 2 --pasr 1 '
        '--chem 1 --init_box x=0.003:0.0061,T=1650,Tv=680,p=90000,Mach=0,phi=0.5 '
        '--perf_json p.json --restart_save state ')


def snapshot(folder, exe, args, name):
    run(folder, exe, args+' --out '+name)
    info = json.loads((folder/'p.json').read_text())
    assert info['steps'] == info['final_time'] == 0
    if '--out_fmt none' in args:
        assert 'snapshot_transfers' not in info
        return
    s = info['snapshot_transfers']
    assert s['cells'] == info['n_cells']
    assert s['d2h_bytes'] == sum(s[k+'_bytes'] for k in ('fields', 'mask', 'heat', 'status'))
    return s


def fields(folder, exe, dim):
    # Both have more cells than a full 2 MiB double-precision tile.
    nx, ny = 160, 80
    grid = '--dx 3.75e-5 ' if dim == 2 else f'--nx {nx} --ny {ny} --nz 1 '
    n = nx*ny
    base = BASE+grid
    sizes = []
    for opt in ('--out_fmt none', '--out_fmt tecplot --full_out 0', '--out_fmt tecplot'):
        log = run(folder, exe, base+opt+' --dry_run 1')
        sizes.append(int(re.search(r'est_mem_bytes=(\d+)', log)[1]))
    assert sizes == sorted(set(sizes)) and not list(folder.iterdir())
    snapshot(folder, exe, base+' --out_fmt none', 'none')
    state = (folder/'state').read_bytes()
    data = []
    tail = '_neq_init.dat' if dim == 2 else '_init.dat'
    for full in (0, 1):
        name = f'frame{full}'
        stats = snapshot(folder, exe, base+f'--out_fmt tecplot --full_out {full}', name)
        assert stats['zones'] == 1 and stats['cells'] == n
        columns = (23 if dim == 2 else 24) if full else (6 if dim == 2 else 7)
        assert stats['fields_bytes'] == stats['d2h_bytes'] == n*columns*8
        assert stats['field_tiles'] == 1+full
        assert (folder/'state').read_bytes() == state
        data.append(read_fields(folder/(name+tail), dim))
    compact, all_fields = data
    assert len(compact) == len(all_fields) == n
    dx = .006/nx
    for i, q in enumerate(all_fields):
        for k, v in compact[i].items():
            assert math.isclose(q[k], v, abs_tol=1.e-12, rel_tol=1.e-12), (k, v, q[k])
        assert q['mu_t'] == q['pasr_kappa'] == 0
        assert q['k'] > 0 and q['omega'] > 0
        assert math.isclose(q['T'], 1250 if i%nx < nx//2 else 1650, rel_tol=1.e-7)
        assert math.isclose(q['T_minus_Tv'], q['T']-q['Tv'], abs_tol=1.e-7)
        # Compare the density jump with an independent centered difference.
        expected = 0.
        if 0 < i%nx < nx-1:
            expected = abs(all_fields[i+1]['rho']-all_fields[i-1]['rho'])/(2*dx)
        assert math.isclose(q['schlieren'], expected, abs_tol=1.e-10, rel_tol=1.e-8), (i, expected, q)
    print(exe, 'compact columns, multi-tile fields, density gradient and unchanged checkpoint OK', flush=True)


def binary(folder, exe):
    x = [(i+j)*.001 for j in range(5) for i in (0, 1, 3, 5, 7, 9)]
    y = [j*.001 for j in range(5) for _ in range(6)]
    write_plot3d(folder/'skew.xyz', 6, 5, x, y)
    for case, grid in enumerate(('--dx 2.5e-5 ', '--grid skew.xyz ',
                                 '--dx 1e-4 --overset 1 --ov_dx 8e-5 --ov_alpha 15 ')):
        for full in (0, 1):
            base = BASE + grid + f'--heat_field 1 --full_out {full} '
            a = snapshot(folder, exe, base+'--out_fmt vtk', 'only')
            b = snapshot(folder, exe, base+'--out_fmt both', 'both')
            assert a['zones'] == b['zones'] == (2 if case == 2 else 1)
            assert 2*a['fields_bytes'] == b['fields_bytes']
            assert a['mask_bytes'] == b['mask_bytes'] == (4*a['cells'] if case == 2 else 0)
            assert a['status_bytes'] == 4*a['zones'] and not b['status_bytes']
            assert a['heat_bytes'] == b['heat_bytes'] == 8*a['cells']
            if not case and full:
                assert a['field_tiles'] > 1
            for tag in (('', '_fg') if case == 2 else ('',)):
                suffix = '_neq'+tag+'_init.vtk'
                assert (folder/('only'+suffix)).read_bytes() == (folder/('both'+suffix)).read_bytes(), (case, full)
    print(exe, 'VTK-only payload matches VTK+Tecplot on regular, skew and rotated grids', flush=True)


if __name__ == '__main__':
    for dim in (2, 3):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            solver = f'odw{dim}d_gpu'
            fields(directory, solver, dim)
            if dim == 2:
                binary(directory, solver)
