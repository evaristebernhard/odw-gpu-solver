"""Small inert ALE cases. Check displacements, relative wall stress and replay."""
import argparse
import math
from pathlib import Path
import sys
import tempfile

from point_checks import rows
from restart_checks import ROOT, run

sys.path.insert(0, str(ROOT))
from gen_plot3d_sample import make_channel, write_plot3d


def harmonic(tmp, exe, dim):
    if dim == 2:
        grid = '--dx 1e-4 --overset 1 --ov_dx 8e-5 --ov_alpha 15 --turb 2 --noslip 1'
        probes = '--point_probe core:0.002,0.0008 --point_probe edge:0.005,0.001'
    else:
        grid = '--nx 10 --ny 5 --nz 2'
        probes = '--point_probe edge:0.005,0.001,0.0001'
    args = (grid + ' --chem 0 --out_fmt none --snap 0 --tend 1.05e-8 --mode eq '
            '--T1 450 --theta 0 --Ma1 0.4 --move_vy 2 --dt_max 1e-9 --max_steps 12 '
            '--point_csv p.csv --point_every 1 ' + probes)
    run(tmp, exe, args + ' --move_freq -1 --dry_run 1', '--move_freq')
    run(tmp, exe, args + ' --move_freq 1e308 --dry_run 1', '--move_freq')
    motion = ' --move_amp 10 --move_freq 1e8'
    run(tmp, exe, args + motion + ' --restart_save full --restart_every 4')
    data = rows(tmp / 'p.csv')
    assert [int(r['step']) for r in data if r['name'] == 'edge'] == list(range(12))
    assert {r['grid'] for r in data} == ({'bg', 'fg'} if dim == 2 else {'bg'})
    assert math.isclose(float(data[-1]['time_s']), 1.05e-8, rel_tol=1e-12)
    initial = {r['name']: float(r['y_m']) for r in data if r['step'] == '0'}
    for r in data:
        t = float(r['time_s'])
        dy = 2*t + 10 * (1 - math.cos(2*math.pi*1e8*t)) / (2*math.pi*1e8)
        assert abs(float(r['y_m']) - initial[r['name']] - dy) < 1e-14, (r, dy)
    run(tmp, exe, args + motion + ' --max_steps 5 --restart_save part')
    run(tmp, exe, args + motion + ' --restart_load part --restart_save resumed')
    assert (tmp / 'full').read_bytes() == (tmp / 'resumed').read_bytes()
    assert rows(tmp / 'p.csv') == [r for r in data if int(r['step']) >= 5]
    if dim == 2:
        # Identical mean speed during the first step must give identical fluxes,
        # including the translated foreground. The dt cap binds in both runs.
        ref = [r for r in data if r['step'] == '1']
        t = float(ref[0]['time_s'])
        phase = 2*math.pi*1e8*t
        mean = 2 + 10 * (1 - math.cos(phase)) / phase
        run(tmp, exe, args + f' --move_vy {mean:.17g} --max_steps 1')
        other = [r for r in rows(tmp / 'p.csv') if r['step'] == '1']
        assert len(ref) == len(other) == 2
        for a, b in zip(ref, other):
            for key in ('rho_kg_m3', 'p_Pa', 'T_K', 'v_m_s'):
                assert math.isclose(float(a[key]), float(b[key]), rel_tol=1e-8, abs_tol=1e-10), (a, b)
    print(exe, 'harmonic motion, clipped last step and exact replay passed', flush=True)


def moving_wall(tmp, exe):
    # Gas in uniform translation with the no-slip wall has zero shear,
    # zero pressure disturbance and zero viscous heating in its own frame.
    nx, ny = 40, 20
    write_plot3d(tmp / 'skew.xyz', nx+1, ny+1, *make_channel(nx, ny))
    base = (' --chem 0 --out_fmt none --snap 0 --mode neq --theta -90 --Ma1 0.4 '
            '--T1 450 --p1 101325 --noslip 1 --dt_max 5e-9 --max_steps 2 '
            '--point_csv p.csv --point_every 1 --point_probe wall:0.001,0.0 ')
    run(tmp, exe, '--dx 1e-4' + base + '--init_only 1')
    speed = float(rows(tmp / 'p.csv')[0]['v_m_s'])
    assert speed > 100
    for mesh in ('--dx 1e-4', '--grid skew.xyz'):
        run(tmp, exe, mesh + base + f'--move_vy {speed:.17g}')
        states = rows(tmp / 'p.csv')
        assert len(states) == 3
        for r in states:
            assert abs(float(r['v_m_s']) - speed) < 1e-4, (mesh, r)
            assert abs(float(r['T_K']) - 450.) < 1e-4, (mesh, r)
            assert abs(float(r['p_Pa']) - 101325.) < .05, (mesh, r)
    print(exe, 'co-moving no-slip wall on Cartesian and skew grids passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        for dim in (2, 3):
            harmonic(tmp, f'odw{dim}d_{args.backend}', dim)
        moving_wall(tmp, f'odw2d_{args.backend}')
