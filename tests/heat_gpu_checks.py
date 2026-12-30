"""Static checks of CUDA chemistry power and optional short sampler regressions."""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import tempfile

from chem_budget_gpu_checks import GRID
from initial_checks import read_fields
from mesh_quality_checks import write_plot3d
from reactor_gpu_checks import BIN, read
from restart_checks import run

BASE = '--Ma1 0 --theta 0 --chem 1 --T1 1800 --snap 0 --mode neq --Tv1 1200 '
HEAT = '--heat_csv heat.csv --heat_reactions 1 '
FIELD = 'heat_release_W_m3'


def near(value, expected, tol=5.e-10):
    assert math.isclose(float(value), float(expected), rel_tol=tol, abs_tol=1.e-24), (value, expected)


def check_power(row):
    terms = [float(row[f'heat_release_{r}_W']) for r in range(1, 20)]
    power = float(row['heat_release_W'])
    assert abs(power-math.fsum(terms)) <= 2.e-12*math.fsum(map(abs, terms)), (power, terms)
    pos, neg = float(row['heat_positive_W']), float(row['heat_negative_W'])
    assert pos >= 0 >= neg and abs(power-pos-neg) <= 2.e-12*(pos-neg)
    assert int(row['heating_cells']) + int(row['cooling_cells']) <= int(row['active_cells'])


def preflight(tmp, exe, dim):
    base = BASE+GRID[dim]+'--init_only 1 --dry_run 1 --out scan '
    stem = 'scan_neq' if dim == 2 else 'scan'
    for flags, text in [
            ('--heat_every 1', 'requires --heat_csv'),
            ('--heat_reactions 1', 'requires --heat_csv'),
            (HEAT+'--heat_every 0', 'positive integer'),
            (HEAT+'--heat_reactions true', 'expects 0 or 1'),
            ('--heat_field 2', 'expects 0 or 1'),
            (HEAT+'--chem 0', 'requires enabled reactions'),
            ('--heat_field 1 --vt_only 1', 'requires enabled reactions'),
            ('--heat_field 1 --out_fmt none', 'requires VTK or Tecplot output'),
            (HEAT+'--history_csv heat.csv', 'conflicting file paths'),
            (HEAT+'--restart_save heat.csv', 'conflicting file paths'),
            (f'--heat_csv {stem}_init.vtk', 'conflicting file paths')]:
        run(tmp, exe, base+flags, text)
    sizes = []
    for opt in ('', '--heat_csv heat.csv', HEAT, HEAT+'--heat_field 1'):
        log = run(tmp, exe, base+opt)
        sizes.append(int(re.search(r'est_mem_bytes=(\d+)', log)[1]))
    assert sizes == sorted(set(sizes)) and not list(tmp.iterdir()), sizes
    cells = 200 if dim == 2 else 33
    assert sizes[2]-sizes[1] == ((cells+127)//128+1)*19*8, sizes
    assert sizes[3]-sizes[2] == cells*8, sizes


def vtk(path, n, dim):
    marker = f'SCALARS {FIELD} double 1\nLOOKUP_TABLE default\n'.encode()
    raw = path.read_bytes()
    assert raw.count(marker) == 1
    data = raw.split(marker)[1]
    if dim == 2:
        return struct.unpack_from(f'>{n}d', data)
    return list(map(float, data.splitlines()[:n]))


def overset(tmp, exe, dim):
    grid = '--dx 1e-4 ' if dim == 2 else '--nx 30 --ny 15 --nz 2 --ov_nz 2 '
    args = (BASE+grid+'--overset 1 --ov_dx 8e-5 --ov_alpha 0 --init_only 1 --out scan '
            '--init_box x=0.0018:0.0022,T=2300,Tv=700,Mach=0,p=88000,phi=0.5 '
            '--init_box x=0.0048:0.006,T=300,Tv=300 --out_fmt both --full_out 0 ')
    stem = 'scan_neq' if dim == 2 else 'scan'
    dat = tmp/f'{stem}_init.dat'
    run(tmp, exe, args+'--restart_save plain')
    assert FIELD not in dat.read_text().splitlines()[1]
    run(tmp, exe, args+HEAT+'--heat_field 1 --restart_save saved --perf_json perf.json')
    perf = json.loads((tmp/'perf.json').read_text())
    cells = perf['n_cells']
    stats = perf['snapshot_transfers']
    assert stats['zones'] == stats['field_tiles'] == 2 and stats['cells'] == cells
    assert stats['fields_bytes'] == cells*8*(6 if dim == 2 else 7)
    assert stats['mask_bytes'] == (cells*4 if dim == 2 else 0)
    assert stats['heat_bytes'] == cells*8
    assert stats['d2h_bytes'] == stats['fields_bytes'] + stats['mask_bytes'] + stats['heat_bytes']
    assert (tmp/'plain').read_bytes() == (tmp/'saved').read_bytes()
    rows = read(tmp/'heat.csv')
    assert [r['grid'] for r in rows] == ['bg', 'fg']
    counts = (1570, 297) if dim == 2 else (756, 754)
    volumes = (1e-8, (8.e-5)**2) if dim == 2 else (2.e-4**3, (.0025/31)*(.0012/15)*.0002)
    probes = '--point_csv points.csv --point_rates 1 --point_max_dist 1e-12 '
    for zone, (row, count, volume) in enumerate(zip(rows, counts, volumes)):
        check_power(row)
        cells = read_fields(dat, dim, zone)
        values = vtk(tmp/(stem+('_fg' if zone else '')+'_init.vtk'), len(cells), dim)
        assert list(values) == [cell[FIELD] for cell in cells]
        active = [i for i, cell in enumerate(cells) if cell['iblank'] == 1]
        assert all(values[i] == 0 for i, cell in enumerate(cells) if cell['iblank'] != 1)
        assert len(active) == int(row['active_cells']) == count
        near(row['volume_m3'], volume*count)
        near(row['heat_release_W'], math.fsum(values)*volume)
        for key, find in [('max', max), ('min', min)]:
            index = find(active, key=values.__getitem__)
            assert int(row[key+'_cell']) == index
            near(row[f'heat_release_{key}_W_m3'], values[index])
            near(row[f'{key}_T_K'], cells[index]['T'])
            coord = ','.join(row[f'{key}_{k}_m'] for k in 'xyz'[:dim])
            probes += f'--point_probe {key}{zone}:{coord} '
    run(tmp, exe, args+'--out_fmt none --restart_load plain --heat_csv aggregate.csv '+probes)
    points = read(tmp/'points.csv')
    assert len(points) == 4
    for i, point in enumerate(points):
        row = rows[i//2]
        key = 'min' if i%2 else 'max'
        assert point['grid'] == row['grid'] and point['cell'] == row[key+'_cell']
        near(point[FIELD], row[f'heat_release_{key}_W_m3'], 1.e-5)
    plain = read(tmp/'aggregate.csv')
    assert len(plain) == 2
    for row, aggregate in zip(rows, plain):
        assert 'heat_release_1_W' not in aggregate
        for k in aggregate:
            assert aggregate[k] == row[k], (k, aggregate[k], row[k])
    print(exe, 'overset masks, power, extrema, reaction terms, VTK, Tecplot and restart OK', flush=True)


def geometry(tmp, exe, dim):
    if dim == 2:
        x = [(i+j)*.001 for j in range(5) for i in (0, 1, 3, 5, 7, 9)]
        y = [j*.001 for j in range(5) for _ in range(6)]
        write_plot3d(tmp/'skew.xyz', 6, 5, x, y)
        grid, volume = '--grid skew.xyz ', 36e-6
    else:
        grid, volume = '--mesh_type tet --nx 10 --ny 5 --nz 2 ', .006*.003*.0004
    run(tmp, BIN, '--mode eq --T1 2100 --init_only 1 --out rates.csv --rates 1')
    ref, = read(tmp/'rates.csv')
    run(tmp, exe, grid+HEAT+'--mode eq --T1 2100 --Ma1 0 --init_only 1 --out_fmt none')
    row, = read(tmp/'heat.csv')
    check_power(row)
    assert row['min_cell'] == row['max_cell'] == '0'
    near(row['volume_m3'], volume)
    near(row['heat_release_W'], volume*float(ref[FIELD]), 2.e-5)
    for r in range(1, 20):
        near(row[f'heat_release_{r}_W'], volume*float(ref[f'heat_release_{r}_W_m3']), 2.e-5)
    print(exe, 'volume weighting, ties and static EQ reactor comparison OK', flush=True)


def tile_boundary(tmp, exe):
    # A partial tile follows the first 65,536 cells. Match the final row
    # and sum the binary snapshot independently of the CUDA reduction.
    dx = 1.65e-5
    nx, ny = round(.006/dx), round(.003/dx)
    assert nx*ny > 65536 and nx*ny % 128
    opt = (BASE+f'--dx {dx} --out tiled --out_fmt vtk --full_out 0 --heat_field 1 '
           '--init_only 1 --init_box x=0.0058:0.0061,T=300,Tv=300 ')
    run(tmp, exe, opt)
    first = vtk(tmp/'tiled_neq_init.vtk', nx*ny, 2)
    assert first[-1] == 0 and first[-nx] == first[0] < 0
    run(tmp, exe, opt+HEAT)
    row, = read(tmp/'heat.csv')
    check_power(row)
    near(row['heat_release_W'], math.fsum(first)*dx**2)
    assert first == vtk(tmp/'tiled_neq_init.vtk', nx*ny, 2)
    print(exe, 'multi-tile output, grid-stride reduction and field-only option OK', flush=True)


def advance(tmp, exe, dim):
    # One stationary source update. No extra output is allowed to change conserved state.
    base = BASE+GRID[dim]+'--max_steps 1 --dt_max 1e-10 --tend 1e-10 --out_fmt none '
    logs = (HEAT+'--history_csv history.csv --history_species 1 --surface_csv surfaces.csv '
            '--point_rates 1 --point_csv points.csv --point_probe probe:0.001,0.001'
            + (',0.0001 ' if dim == 3 else ' '))
    def at(time):
        return [[row for row in read(tmp/name) if float(row['time_s']) == time]
                for name in ('points.csv', 'history.csv', 'surfaces.csv', 'heat.csv')]
    run(tmp, exe, base+'--restart_save plain')
    run(tmp, exe, base+logs+'--restart_save measured')
    assert (tmp/'plain').read_bytes() == (tmp/'measured').read_bytes()
    direct = at(1.e-10)
    assert all(direct)
    start, end = read(tmp/'heat.csv')
    assert start['step'] == '0' and end['step'] == '1'
    check_power(end)
    run(tmp, exe, base+HEAT+'--restart_load plain --init_only 1')
    assert read(tmp/'heat.csv') == [end]
    # Replaying the clipped final step can reach a later time at the same step number.
    run(tmp, exe, base+logs+'--tend 5e-11 --restart_save clip')
    clipped = at(5.e-11)
    run(tmp, exe, base+logs+'--restart_load clip --max_steps 2 --restart_save replay')
    assert (tmp/'replay').read_bytes() == (tmp/'plain').read_bytes()
    for name, loaded, final, partial in zip(('points.csv', 'history.csv', 'surfaces.csv', 'heat.csv'),
                                             at(5.e-11), at(1.e-10), clipped):
        assert loaded and len(final) == len(loaded) == len(partial), (name, loaded, final)
        assert read(tmp/name) == loaded + final, name
        assert all(row['step'] == '1' for row in loaded+final)
    # Norms use the previous accepted sample, which changes on continuation.
    def physical(group):
        return [{k: v for k, v in row.items() if not k.endswith('_rel_l2')}
                for rows in group for row in rows]
    assert physical(at(5.e-11)) == physical(clipped)
    assert physical(at(1.e-10)) == physical(direct)
    run(tmp, exe, base+logs+'--restart_load clip')
    assert len(read(tmp/'history.csv')) == len(read(tmp/'heat.csv')) == len(read(tmp/'points.csv')) == 1
    assert len(read(tmp/'surfaces.csv')) == len(clipped[2])
    print(exe, 'single update and checkpoint equivalence OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--advance', action='store_true')
    options = parser.parse_args()
    for dim in (2, 3):
        with tempfile.TemporaryDirectory() as work:
            tmp, exe = Path(work), f'odw{dim}d_gpu'
            if options.advance:
                advance(tmp, exe, dim)
            else:
                preflight(tmp, exe, dim)
                overset(tmp, exe, dim)
                geometry(tmp, exe, dim)
                if dim == 2:
                    tile_boundary(tmp, exe)
