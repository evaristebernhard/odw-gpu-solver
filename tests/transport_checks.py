"""One-step checks of 2D turbulent heat, species and vibrational transport."""
import argparse
import math
from pathlib import Path
import struct
import tempfile

from point_checks import rows
from restart_checks import run


def fields(path, foreground=False):
    """Read one 2D SoA block from a small v2 fixture produced by the solver."""
    raw = path.read_bytes()
    header = struct.Struct('=Q9I5Q')
    magic, version, dim, ns, nx, ny, fx, fy, neq, turb, *_ = header.unpack_from(raw)
    assert (magic, version, dim, ns) == (0x54535257444f, 2, 2, 9)
    offset = header.size + struct.calcsize('=did')
    width = ns + 6 + (2 if turb == 2 else 0)
    n = nx * ny
    if foreground:
        offset += 8*n*width
        n = fx*fy
    assert n
    return [struct.unpack_from(f'={n}d', raw, offset + 8*n*i) for i in range(width)]


BASE = ('--dx 1e-4 --chem 0 --out_fmt none --snap 0 --mode neq --T1 700 --Tv1 500 '
        '--theta 0 --Ma1 0 --dt_max 5e-9 --max_steps 1 --point_csv p.csv --point_every 1 '
        '--point_probe test:0.00205,0.00105 ')
SST = '--turb 2 --sst_kin 100 --sst_win 1e5 '
FG = '--overset 1 --ov_dx 1e-4 --ov_alpha 0 '


def initial(tmp, exe):
    args = BASE + FG + SST + '--init_only 1 --restart_save init '
    run(tmp, exe, args)
    for fg in (False, True):
        *_, k, w = fields(tmp / 'init', fg)
        # The GPU interpolates the initial foreground from the background.
        for values, target in ((k, 100.), (w, 1.e5)):
            assert max(abs(x-target) for x in values) <= 4*math.ulp(target)
    for wrong in ('--sst_kin 0', '--sst_win 1e50', '--sst_kin -1'):
        run(tmp, exe, args + wrong, 'Invalid simulation parameters')
    run(tmp, exe, BASE + FG + SST + '--dry_run 1 --sst_kin 200 --restart_load init', 'model')
    print(exe, 'SST inlet and checkpoint consistency passed', flush=True)


def vibration(tmp, exe, fg):
    # Changing only Sc_t redistributes the initial vibrational energy. With
    # identical species throughout, it cannot heat or cool the translational gas.
    args = BASE + SST + (FG if fg else '') + '--init_box x=0:0.002,Tv=1800 '
    states, values = [], []
    for sc in (0.2, 2.0):
        run(tmp, exe, args + f'--sct {sc} --restart_save state')
        states.append(fields(tmp / 'state', fg))
        values.append(rows(tmp / 'p.csv')[-1])
    a, b = values
    assert a['grid'] == b['grid'] == ('fg' if fg else 'bg')
    dTv = float(a['Tv_K']) - float(b['Tv_K'])
    dT = float(a['T_K']) - float(b['T_K'])
    assert dTv > 1. and abs(dT) < 2e-5, (a, b)
    for e1, e2, v1, v2 in zip(states[0][11], states[1][11], states[0][12], states[1][12]):
        assert abs((e1-e2) - (v1-v2)) < 2e-3, (e1, e2, v1, v2)
    print(exe, a['grid'], 'vibrational transport', f'dT={dT:.6g} dTv={dTv:.6g}', flush=True)


def conservative(tmp, exe, mode):
    # The two runs share the same convection step and wall flux. Differencing
    # removes their common boundary contribution. Local steps differ across the
    # interface, so separate per-cell diffusion factors would lose energy.
    args = ('--dx 1e-4 --chem 0 --out_fmt none --snap 0 --theta 0 --Ma1 0 --lts 1 '
            '--T1 450 --phi 0.4 --max_steps 1 --tend 1e-6 --init_box x=0.001:0.003,T=1500,phi=1.6 '
            '--restart_save state --mode ' + mode + ' ')
    states = []
    for model in ('--turb 0', SST):
        run(tmp, exe, args + model)
        states.append(fields(tmp / 'state'))
    for i in (0, 5, 8, 11, 12):
        change = [a-b for a, b in zip(states[1][i], states[0][i])]
        magnitude = math.fsum(map(abs, change))
        if i in (0, 11) or (i == 12 and mode == 'neq'):
            assert magnitude > 1e-6, (i, magnitude)
        assert abs(math.fsum(change)) < 1.e-10 + 2e-5*magnitude, (i, math.fsum(change), magnitude)
    print(exe, mode, 'internal face balance with local stepping passed', flush=True)


def foreground(tmp, exe):
    args = BASE + FG + '--init_box x=0:0.002,T=900 '
    temp = []
    for flags in ('--turb 0', '--turb 1', '--turb 0 --noslip 1'):
        run(tmp, exe, args + flags)
        result = rows(tmp / 'p.csv')[-1]
        assert result['grid'] == 'fg'
        temp.append(float(result['T_K']))
    assert min(temp[1:]) > temp[0] + 1.e-3, temp
    print(exe, 'foreground algebraic and laminar transport passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--init-only', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp, exe = Path(folder), 'odw2d_' + args.backend
        initial(tmp, exe)
        if not args.init_only:
            for fg in (False, True):
                vibration(tmp, exe, fg)
            for mode in ('eq', 'neq'):
                conservative(tmp, exe, mode)
            foreground(tmp, exe)
