"""Check stored pressure peaks against every accepted cold-flow point sample."""
import argparse
import math
from pathlib import Path
import struct
import tempfile

from initial_checks import read_fields
from inspect_checks import HEADER, CLOCK
from point_checks import rows
from restart_checks import BACKGROUNDS, run


def stored_pressure(path, sample):
    data = path.read_bytes()
    _, version, dim, ns, nx, ny, fx, fy, _, turb, *_ = HEADER.unpack_from(data)
    assert version == 2
    width = ns + dim + 4 + 2*(turb == 2)
    offset = HEADER.size + CLOCK.size
    cells = nx*ny
    if sample['grid'] == 'fg':
        offset += width*cells*8
        cells = fx*fy
    idx = int(sample['cell'])
    assert 0 <= idx < cells
    return struct.unpack_from('=d', data, offset + 8*((ns+dim+3)*cells + idx))[0]


def check(tmp, exe, dim, pulse):
    z = ',0.0001' if dim == 3 else ''
    case = ('--mode eq --theta 0 --Ma1 1.5 --max_steps 11 --inflow_unsteady sin '
            '--inflow_freq 2e7 --inflow_p_amp .2 --point_probe inlet:0.00005,0.0015'
            if pulse else '--mode neq --theta 30 --Ma1 1 --max_steps 7 --point_probe wall:0.00205,0.00005')
    name = 'pulse' if pulse else 'impact'
    args = (BACKGROUNDS[dim] + ' --chem 0 --snap 0 --T1 600 --dt_max 5e-9 --tend 1e-6 '
            '--point_csv points.csv --point_every 1 --out ' + name + ' ' + case + z)
    run(tmp, exe, args + ' --out_fmt tecplot --restart_save first')
    series = rows(tmp / 'points.csv')
    pressure = [float(x['p_Pa']) for x in series]
    peak = max(pressure)
    assert peak > pressure[0] + 100
    assert (peak > pressure[-1] + 10 if pulse else peak == pressure[-1]), pressure
    stored = stored_pressure(tmp / 'first', series[0])
    assert math.isclose(stored, peak, rel_tol=1e-9), (stored, pressure)
    fields = read_fields(next(tmp.glob(name+'*.dat')), dim)
    point = fields[int(series[0]['cell'])]
    assert math.isclose(point['p_max_smokefoil'], peak, rel_tol=5e-6), (point, peak)
    assert all(f['p_max_smokefoil'] >= f['p'] for f in fields)
    # With only endpoint point output, the graph may now cover ten steps.
    quiet = args + ' --point_every 20 --out_fmt none '
    run(tmp, exe, quiet + '--restart_save quiet')
    assert (tmp / 'first').read_bytes() == (tmp / 'quiet').read_bytes()
    run(tmp, exe, quiet + '--max_steps 4 --restart_save part')
    run(tmp, exe, quiet + '--restart_load part --restart_save resumed')
    assert (tmp / 'first').read_bytes() == (tmp / 'resumed').read_bytes()
    print(exe, name, f'peak={peak:.6f} Pa at step {pressure.index(peak)}, endpoint={pressure[-1]:.6f} Pa',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    for dim in BACKGROUNDS:
        with tempfile.TemporaryDirectory() as folder:
            for pulse in (False, True):
                check(Path(folder), f'odw{dim}d_{args.backend}', dim, pulse)
