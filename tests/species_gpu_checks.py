"""Check CUDA history against ideal gas inventories and raw accepted states."""
import argparse
import math
from pathlib import Path
import re
import struct
import sys
import tempfile

from inspect_checks import HEADER, CLOCK
from point_checks import rows
from restart_checks import BACKGROUNDS, ROOT, run

sys.path.insert(0, str(ROOT))
from gen_plot3d_sample import write_plot3d

NAMES = 'H2 H O2 O OH H2O HO2 H2O2 N2'.split()
BASE = (' --out_fmt none --chem 0 --mode neq --Ma1 0 --theta 0 --T1 600 '
        '--p1 101325 --phi 0.5 --snap 0 ')
RICH = ' --init_box x=0:0.003,phi=1.5 '
LOG = ' --history_csv h.csv --history_species 1 '


def close(a, b):
    assert math.isclose(float(a), b, rel_tol=2e-12, abs_tol=1e-30), (a, b)


def density(phi):
    concentration = 101325/(8314.462618*600*(2*phi+4.76))
    return dict(H2=2*phi*2.01588*concentration, O2=31.9988*concentration,
                N2=3.76*28.0134*concentration)


def inventory(row, rich, lean):
    left, right = density(1.5), density(.5)
    for atom, species in zip('HON', ('H2', 'O2', 'N2')):
        mass = rich*left[species] + lean*right[species]
        close(row['mass_'+species+'_kg'], mass)
        close(row['element_'+atom+'_kg'], mass)
    close(row['mass_kg'], rich*sum(left.values()) + lean*sum(right.values()))
    assert abs(float(row['species_mass_rel_error'])) < 2e-14


def initial(tmp, exe, dim):
    args = BACKGROUNDS[dim] + BASE + RICH + '--init_only 1 '
    run(tmp, exe, args + '--history_species 1', 'requires --history_csv')
    run(tmp, exe, args + '--history_species 2', 'expects 0 or 1')
    memory = []
    for enabled in (0, 1):
        log = run(tmp, exe, args + LOG + f'--history_species {enabled} --dry_run 1')
        memory.append(int(re.search(r'est_mem_bytes=(\d+)', log).group(1)))
    assert not (tmp/'h.csv').exists()
    assert 0 < memory[1]-memory[0] <= 129*32*len(NAMES), memory
    run(tmp, exe, args + LOG)
    first, = rows(tmp/'h.csv')
    half = .006*.003*(1 if dim == 2 else .0004)/2
    inventory(first, half, half)
    for phi, tag, cell in [(1.5, 'max', 0), (.5, 'min', 30 if dim == 2 else 5)]:
        state = density(phi)
        close(first['Y_H2_'+tag], state['H2']/sum(state.values()))
        assert int(first['Y_H2_'+tag+'_cell']) == cell, first
        assert int(first['Y_OH_'+tag+'_cell']) == 0
    # Unequal cell measures. A cell-count average would fail both of these.
    if dim == 2:
        x = [0, .001, .002, .003, .0035, .0037, .004]
        y = [0, .0001, .0003, .0008, .001]
        write_plot3d(tmp/'grid.xyz', len(x), len(y), x*len(y), [v for v in y for _ in x])
        grid, rich, lean = '--grid grid.xyz' + RICH, .003*.001, .001*.001
    else:
        (tmp/'mix.msh').write_bytes((ROOT/'tests/odw3d_mixed.msh').read_bytes())
        grid, rich, lean = '--msh mix.msh --init_box x=0:1,phi=1.5', 1.5, .5
    run(tmp, exe, grid + BASE + LOG + '--init_only 1')
    inventory(rows(tmp/'h.csv')[0], rich, lean)
    print(exe, 'species mass, extrema, element inventory, nonuniform cell weights OK', flush=True)


def compare_checkpoint(row, path):
    data = path.read_bytes()
    _, version, dim, ns, nx, ny, *_ = HEADER.unpack_from(data)
    n = nx*ny
    assert ns == len(NAMES) and version == 2
    width = ns+dim+2
    values = struct.unpack_from(f'={width*n}d', data, HEADER.size+CLOCK.size)
    species = [values[s*n:(s+1)*n] if dim == 2 else values[s::width] for s in range(ns)]
    rho = [sum(max(x, 0.) for x in cell) for cell in zip(*species)]
    vol = .006*.003*(1 if dim == 2 else .0004)/n
    for name, partial in zip(NAMES, species):
        close(row[f'mass_{name}_kg'], math.fsum(partial)*vol)
        y = [x/r for x, r in zip(partial, rho)]
        for tag, extreme in [('min', min(y)), ('max', max(y))]:
            close(row[f'Y_{name}_{tag}'], extreme)
            index = int(row[f'Y_{name}_{tag}_cell'])
            assert 0 <= index < n
            close(y[index], extreme)


def advance(tmp, exe, dim):
    grid = '--dx 1e-4' if dim == 2 else '--nx 30 --ny 15 --nz 2'
    args = (grid + BASE + RICH + '--overset 1 --ov_alpha 15 --ov_dx 8e-5 --dt_max 3e-9 '
            '--max_steps 11 --Ma1 0.3 --tend 1e-6 ')
    if dim == 2:
        args += '--diff 1 '
    run(tmp, exe, args + '--restart_save plain')
    run(tmp, exe, args + LOG + '--history_every 3 --restart_save full')
    records = rows(tmp/'h.csv')
    assert [int(r['step']) for r in records] == [0, 3, 6, 9, 11]
    compare_checkpoint(records[-1], tmp/'full')
    run(tmp, exe, args + '--restart_save part --max_steps 5')
    run(tmp, exe, args + LOG + '--history_every 3 --restart_load part --restart_save resumed')
    tail = rows(tmp/'h.csv')
    assert [int(r['step']) for r in tail] == [5, 6, 9, 11]
    compare_checkpoint(tail[0], tmp/'part')
    assert tail[-1] == records[-1]
    assert (tmp/'plain').read_bytes() == (tmp/'full').read_bytes() == (tmp/'resumed').read_bytes()
    print(exe, 'overset species vs checkpoint, sampling and restart OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true')
    check = advance if parser.parse_args().advance else initial
    for dimension in (2, 3):
        with tempfile.TemporaryDirectory() as directory:
            check(Path(directory), f'odw{dimension}d_gpu', dimension)
