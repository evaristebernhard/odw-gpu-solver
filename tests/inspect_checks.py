"""Check the standalone reader against independent v2 fixtures and real zero-step states."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from restart_checks import BIN_DIR, run

INSPECT = Path(os.environ.get('ODW_INSPECT', BIN_DIR / 'odw_inspect')).resolve()
HEADER = struct.Struct('=Q9I5Q')
CLOCK = struct.Struct('=did')


def invoke(*args, status=0, error=''):
    p = subprocess.run([INSPECT, *map(str, args)], text=True, capture_output=True, timeout=30)
    assert p.returncode == status and error in p.stderr, (args, p)
    if status == 1:
        assert not p.stdout, p
        return None
    return json.loads(p.stdout) if '--json' in args else p.stdout


def fixture(dim, *, n=5, fg=3, sst=True, species=3, step=15, time=.25, wall=0.,
            mechanism=111, update=None):
    size = species + dim + 2
    header = HEADER.pack(0x54535257444f, 2, dim, species, n, 1, fg, int(bool(fg) or dim == 3),
                         1, 2 if sst else 0, 11, mechanism, 22, 33, 44)
    raw = bytearray(header)
    for prev in (0, 1):
        raw += CLOCK.pack(time if not prev else .125, step if not prev else 10, wall)
        for grid, cells in enumerate((n, fg)):
            def value(i, j):
                key = (prev, grid, i, j)
                if update and key in update:
                    return update[key]
                return prev*1e6 + grid*1e5 + i*1000 + j + 1

            if dim == 2:
                data = [value(i, j) for i in range(size+2+2*sst) for j in range(cells)]
            else:
                data = [value(i, j) for j in range(cells) for i in range(size)]
                data += [value(i, j) for i in (size, size+1) for j in range(cells)]
                if sst:
                    data += [value(i, j) for j in range(cells) for i in (size+2, size+3)]
            raw += struct.pack(f'={len(data)}d', *data)
    h = 14695981039346656037
    for octet in raw:
        h = (h ^ octet)*1099511628211 & ((1 << 64)-1)
    return raw + struct.pack('=Q', h)


def synthetic(tmp):
    left, right = tmp / 'first.odwrst', tmp / 'second file.odwrst'
    for dim in (2, 3):
        raw = fixture(dim)
        left.write_bytes(raw)
        obj = invoke(left, '--json')
        assert obj['bytes'] == len(raw) and obj['verified'] is True
        assert obj['current']['step'] == 15 and obj['previous']['time_s'] == .125
        assert obj['mechanism'] == '000000000000006f'
        width = 3+dim+6
        assert len(obj['fields']) == 2*width
        for idx, f in enumerate(obj['fields']):
            grid, field = divmod(idx, width)
            assert f['grid'] == ('fg' if grid else 'bg')
            assert f['min'] == grid*1.e5+field*1000+1
            assert f['max'] == f['min'] + (2 if grid else 4)
        assert 'checksum=' in invoke(left)
        assert 'unchecked' in invoke(left, '--header-only')
        right.write_bytes(fixture(dim, update={(0, 1, width-1, 2): obj['fields'][-1]['max'] + .5}))
        args = (left, '--compare', right, '--json')
        report = invoke(*args, status=2)
        assert not report['matched'] and report['outside'] == 1
        field = report['fields'][-1]
        prefix = 'rho_' if dim == 3 else ''
        assert field['name'] == prefix+'omega' and field['max_abs_cell'] == 2 and field['max_abs'] == .5
        assert invoke(*args, '--atol', '.5')['matched']
        assert invoke(*args, '--rtol', '1e-5')['matched']
        right.write_bytes(fixture(dim, time=.25001, wall=.001))
        report = invoke(*args, status=2)
        assert not report['time_ok'] and report['wall_ok'] == (dim == 3) and report['outside'] == 0
        assert ('wall_m' in report['current']) == (dim == 2)
        assert invoke(*args, '--time-atol', '1e-4', '--atol', '0.001')['matched']
        right.write_bytes(fixture(dim, step=16))
        assert not invoke(*args, '--rtol', '1', status=2)['step_ok']
        right.write_bytes(fixture(dim, mechanism=112))
        invoke(*args, status=1, error='mechanism')
        # Replay can differ while the accepted state agrees. Both records
        # must still pass integrity and finite-value checks.
        right.write_bytes(fixture(dim, update={(1, 0, 2, 1): 999.}))
        assert invoke(*args)['matched']
        right.write_bytes(fixture(dim, update={(1, 1, width-2, 1): math.nan}))
        invoke(*args, status=1, error='non-finite previous fg '+prefix+'k cell=1')
        right.write_bytes(fixture(dim, update={(0, 0, 2, 4): math.inf}))
        invoke(right, status=1, error='non-finite current bg rhoY[2] cell=4')
        for invalid, error in [(raw[:10], 'truncated'), (raw[:-1], 'truncated'),
                               (raw+b'X', 'trailing'), (fixture(dim, step=9), 'history'),
                               (fixture(dim, time=math.nan), 'clock')]:
            right.write_bytes(invalid)
            invoke(right, status=1, error=error)
        raw[-9] ^= 1
        right.write_bytes(raw)
        invoke(right, status=1, error='checksum')
        meta = invoke(right, '--header-only', '--json')
        assert not meta['verified'] and meta['fields'] == []
        for offset, value, error in [(0, 8, 'magic'), (8, 1, 'version'), (12, 9, 'layout'),
                                     (16, 0, 'layout'), (36, 8, 'layout')]:
            invalid = raw.copy()
            struct.pack_into('=I', invalid, offset, value)
            right.write_bytes(invalid)
            invoke(right, status=1, error=error)
    raw = fixture(2)
    struct.pack_into('=II', raw, 20, 2**32-1, 2**32-1)
    right.write_bytes(raw)
    invoke(right, status=1, error='overflow')
    for flags in (['--atol', '-1'], ['--rtol', 'NaN'], ['--time-atol', 'inf'],
                  ['--rtol', '1'], ['--compare'], ['--compare', left, '--header-only']):
        invoke(left, *flags, status=1)
    # Cross a 32768-value block boundary in the middle of an interleaved state.
    left.write_bytes(fixture(3, n=5001, fg=0, sst=False, species=2))
    obj = invoke(left, '--compare', left, '--json')
    assert obj['matched'] and len(obj['fields']) == 9
    assert obj['fields'][0]['max'] == 5001 and obj['fields'][-1]['max'] == 13001
    print('checkpoint layout, streaming, validation and tolerance checks passed', flush=True)


def real(tmp, backend):
    for dim, grid in ((2, '--dx 1e-4'), (3, '--nx 30 --ny 15 --nz 2 --ov_nz 2')):
        exe = f'odw{dim}d_{backend}'
        args = (grid + ' --mode neq --chem 0 --T1 600 --Tv1 500 --turb 2 --overset 1 --ov_dx 8e-5 '
                '--init_only 1 --out_fmt none --restart_save initial.odwrst')
        run(tmp, exe, args)
        path = tmp / 'initial.odwrst'
        obj = invoke(path, '--json')
        assert obj['verified'] and obj['dimension'] == dim and obj['species'] == 9
        assert obj['background_cells'] > 0 and obj['foreground_cells'] > 0
        assert obj['turb'] == 2 and obj['mode'] == 'neq'
        for grid_name in ('bg', 'fg'):
            fields = {r['name']: r for r in obj['fields'] if r['grid'] == grid_name}
            for name, target in [('temperature_hint_K', 500.), ('peak_pressure_Pa', 101325.)]:
                for bound in ('min', 'max'):
                    assert math.isclose(fields[name][bound], target, rel_tol=1.e-6), (exe, name, fields[name])
            prefix = 'rho_' if dim == 3 else ''
            assert fields[prefix+'omega']['min'] > 0 and fields[prefix+'k']['min'] > 0
        run(tmp, exe, args + ' --restart_load initial.odwrst --restart_save replay.odwrst')
        assert invoke(path, '--compare', tmp / 'replay.odwrst', '--json')['matched']
        print(exe, 'inspected actual initial, foreground and reloaded state', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if args.backend:
            real(Path(folder), args.backend)
        else:
            synthetic(Path(folder))
