"""Device volume reductions and checkpoint validation on CUDA grids."""
import argparse
import math
from pathlib import Path
import struct
import sys
import tempfile

from inspect_checks import CLOCK, HEADER
from point_checks import rows
from restart_checks import BACKGROUNDS, ROOT, run

sys.path.insert(0, str(ROOT))
from gen_plot3d_sample import make_channel, write_plot3d

BASE = (' --chem 0 --mode neq --theta 10 --T1 720 --Ma1 0.7 --snap 0 --dt_max 2e-9 '
        '--turb 2 --noslip 1 --out_fmt none ')


def totals(tmp, exe, grid, advance):
    opts = grid + BASE + ('--max_steps 5 ' if advance else '--init_only 1 ')
    log = run(tmp, exe, opts+'--check_conservation 1 --history_csv h.csv --restart_save monitored')
    h = rows(tmp/'h.csv')
    assert len(h) == (2 if advance else 1)
    for name, row in [('initial', h[0]), ('final', h[-1])]:
        line, = [x for x in log.splitlines() if x.startswith('conservation='+name)]
        data = dict(kv.split('=') for kv in line.split())
        for tag, column in [('mass', 'mass_kg'), ('E_tot', 'E_tot_J'),
                            ('Px', 'Px_kg_m_s'), ('Py', 'Py_kg_m_s'), ('Pz', 'Pz_kg_m_s')]:
            assert math.isclose(float(row[column]), float(data[tag]),
                                rel_tol=3e-12, abs_tol=1e-22), (tag, row[column], data[tag])
    run(tmp, exe, opts+'--restart_save plain')
    assert (tmp/'monitored').read_bytes() == (tmp/'plain').read_bytes()
    print(exe, 'device integrals vs history and checkpoint OK', grid, flush=True)


def invalid_state(path, out, previous, foreground, field):
    # A structurally valid v2 fixture with an impossible but finite state
    # exercises the physical checks independently of file I/O failures.
    data = bytearray(path.read_bytes())
    _, version, dim, ns, nx, ny, fx, fy, _, turb, *_ = HEADER.unpack_from(data)
    assert version == 2 and turb == 2
    width = ns+dim+6
    bg, fg = nx*ny, fx*fy
    cells = fg if foreground else bg
    frame = CLOCK.size+8*width*(bg+fg)
    offset = HEADER.size + frame*int(previous) + CLOCK.size + 8*width*bg*int(foreground)
    assert cells > 1
    if field == 'energy':
        index = (ns+dim)*cells+1 if dim == 2 else (ns+dim+2)+(ns+dim)
    else:
        assert dim == 3
        index = (ns+dim+4)*cells+2  # rho*k of cell 1
    struct.pack_into('=d', data, offset+8*index, -1e12)
    checksum = 14695981039346656037
    for b in data[:-8]:
        checksum = ((checksum ^ b)*1099511628211) & ((1 << 64)-1)
    struct.pack_into('=Q', data, len(data)-8, checksum)
    out.write_bytes(data)


def reject(tmp, exe, dim, advance):
    grid = '--dx 1e-4' if dim == 2 else '--nx 30 --ny 15 --nz 2'
    opts = grid + BASE + '--overset 1 --ov_dx 8e-5 --ov_alpha 15 '
    run(tmp, exe, opts+'--restart_save ok '+('--max_steps 3' if advance else '--init_only 1'))
    for foreground in (False, True):
        for field in (['energy', 'sst'] if dim == 3 else ['energy']):
            invalid_state(tmp/'ok', tmp/'invalid', advance, foreground, field)
            run(tmp, exe, opts+'--restart_load invalid --restart_save wrong ' +
                ('--max_steps 4' if advance else '--init_only 1'), 'cell=1 step=')
            assert not (tmp/'wrong').exists()
    print(exe, 'rejected invalid', 'replay' if advance else 'current',
          'states on both grids', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    for dim in (2, 3):
        exe = f'odw{dim}d_gpu'
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            grid = BACKGROUNDS[dim]
            if dim == 2:
                write_plot3d(tmp/'curved.xyz', 44, 22, *make_channel(43, 21))
                grid = '--grid curved.xyz'
            else:
                grid += ' --mesh_type tet'
            totals(tmp, exe, grid, args.advance)
            reject(tmp, exe, dim, args.advance)
