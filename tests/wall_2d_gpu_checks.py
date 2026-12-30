"""Implicit 2D CUDA wall exchange and wall-only reductions on accepted states."""
import argparse
import math
from pathlib import Path
import tempfile

from point_checks import rows
from restart_checks import run
from species_gpu_checks import write_plot3d
from surface_checks import near, records
from transport_checks import fields

EXE = 'odw2d_gpu'
BASE = ('--chem 0 --T1 800 --p1 101325 --Ma1 0 --theta 0 --phi 1 '
        '--snap 0 --out_fmt none --noslip 1 ')
LOG = '--surface_csv sections.csv --history_csv h.csv --surface_every 1 --history_every 1 '
NEQ = '--mode neq --Tv1 1500 '
GRID = '--dx 1e-4 --wedge_x 0.002 '
DT = 1.e-9


def kappa(T, eq=False):
    gas = 8314.462618
    mixture = [(2., 2.01588, 6332.), (1., 31.9988, 2273.), (3.76, 28.0134, 3395.)]
    heat = 0.
    for n, w, theta in mixture:
        x = theta/T
        vibration = x*x*math.exp(-x)/math.expm1(-x)**2 if eq else 0.
        heat += n*gas*(3.5+vibration)
    cp = heat/sum(n*w for n, w, _ in mixture)
    return 1.458e-6*T**1.5/(T+110.4)*cp/.72


def inclined(tmp):
    # Sloping straight bottom, vertical side faces. Normal distance is
    # smaller than the vertical offset, and the true length is larger.
    x = [i*.0001 for j in range(5) for i in range(61)]
    y = [j*.0002+i*.00005 for j in range(5) for i in range(61)]
    write_plot3d(tmp/'ramp.xyz', 61, 5, x, y)
    return '--grid ramp.xyz --wedge_x .002 '


def setup(tmp):
    opt = BASE+GRID+NEQ
    for bad, msg in [('--wall_T 900 --noslip 0', 'requires --noslip'),
                     ('--wall_T 0', '--wall_T'), ('--wall_T 30001', '--wall_T'),
                     ('--wall_T nan', '--wall_T'), ('--surface_every 1', 'requires --surface_csv'),
                     ('--wall_T 500 --wedge_x .007', 'no bottom wall faces'),
                     ('--surface_csv shared --restart_save shared', 'conflicting file paths'),
                     ('--wall_T 600 --overset 1 --ov_alpha 0 --ov_dx 1e-4 --ov_y0 0', 'overlaps')]:
        run(tmp, EXE, opt+'--dry_run 1 '+bad, msg)
    assert 'surface_cells=40' in run(tmp, EXE, opt+LOG+'--dry_run 1')
    assert not (tmp/'sections.csv').exists()
    run(tmp, EXE, opt+LOG+'--init_only 1 --restart_save start --wall_T 400')
    read = opt+'--dry_run 1 --restart_load start '
    run(tmp, EXE, read+'--wall_T 4e2')
    for change in ('', '--wall_T 401'):
        run(tmp, EXE, read+change, 'boundary conditions')
    run(tmp, EXE, opt+LOG+'--init_only 1 --noslip 0 --Ma1 .3')
    slip, = records(tmp)
    assert 'wall_heat_W' not in slip and float(slip['Fvx_N']) == 0.
    near(slip['Fy_N'], -101325.*.004)
    # A 200-face bottom row uses two partial reductions. Keep both extrema.
    run(tmp, EXE, BASE+NEQ+LOG+'--init_only 1 --dx 3e-5 --init_box x=0:0.003,T=600 --wall_T 400')
    s, = records(tmp)
    cold, hot = (kappa(t)*(t-400.)/1.5e-5 for t in (600., 800.))
    near(s['wall_q_min_W_m2'], cold, 2.e-12)
    near(s['wall_q_max_W_m2'], hot, 2.e-12)
    near(s['wall_heat_W'], .003*(cold+hot), 2.e-12)
    run(tmp, EXE, BASE+inclined(tmp)+LOG+'--init_only 1 --mode eq --wall_T 1200')
    ramp, = records(tmp)
    near(ramp['Fx_N'], .002*101325., 2.e-12)
    near(ramp['Fy_N'], -.004*101325., 2.e-12)
    near(ramp['area_m2'], .004*math.sqrt(1.25), 2.e-12)
    near(ramp['wall_heat_W'], -.004*1.25*kappa(800., True)*400./.0001, 2.e-11)
    print(EXE, 'thermal CLI, two-block extrema, wedge and inclined geometry passed', flush=True)


def update(tmp):
    for grid, mode, tw, low in [(GRID, NEQ, 400, False), (inclined(tmp), '--mode eq ', 1200, False),
                                (GRID, NEQ, 1200, True), (GRID, '--mode eq ', 400, True)]:
        opt = BASE+grid+mode+LOG+f'--max_steps 1 --dt_max {DT} --restart_save state '
        if low:
            opt += '--p1 .01 '  # exercise stiff limit, not a physical validation case
        run(tmp, EXE, opt)
        ref = fields(tmp/'state')
        initial = rows(tmp/'h.csv')[-1]
        run(tmp, EXE, opt+f'--wall_T {tw}')
        field = fields(tmp/'state')
        # The operator changes total energy only on the physical wedge.
        assert field[:11] == ref[:11] and field[12] == ref[12]
        for i, (a, b) in enumerate(zip(field[11], ref[11])):
            if 20 <= i < 60:
                assert (a-b)*(tw-800.) > 0
            else:
                assert a == b, (grid, i, a, b)
        a, b = records(tmp)
        if mode == NEQ:
            near(b['Tv_K'], 1500., 2.e-10)
        T = float(b['T_K'])
        assert min(tw, 800) < T < max(tw, 800)
        if low:
            assert abs(T-tw) < 3., T
        expected = float(a['wall_heat_W'])*DT*(T-tw)/(800.-tw)
        measured = float(initial['E_tot_J'])-float(rows(tmp/'h.csv')[-1]['E_tot_J'])
        near(measured, expected, 3.e-6)
        print(EXE, mode.strip(), 'Tw', tw, 'low p', low, 'T', T, 'energy discrepancy',
              abs(measured/expected-1.), flush=True)


def replay(tmp):
    case = BASE+GRID+NEQ+'--wall_T 500 --turb 2 --diff 1 --dt_max 2e-9 --restart_save state '
    run(tmp, EXE, case+'--max_steps 11')
    ref = (tmp/'state').read_bytes()
    run(tmp, EXE, case+LOG+'--max_steps 11 --surface_every 3 --nograph 1')
    assert ref == (tmp/'state').read_bytes()
    ref_rows = records(tmp)
    assert [int(s['step']) for s in ref_rows] == [0, 3, 6, 9, 11]
    run(tmp, EXE, case+'--max_steps 6 --restart_save part')
    run(tmp, EXE, case+LOG+'--max_steps 11 --surface_every 3 --restart_load part')
    assert ref == (tmp/'state').read_bytes() and records(tmp) == ref_rows[2:]
    for extra in ('--lts 1', '--overset 1 --ov_alpha 15 --ov_dx 8e-5', '--move_amp 4 --move_freq 5000'):
        run(tmp, EXE, case+LOG+'--max_steps 2 '+extra)
        sample = records(tmp)
        assert len(sample) == 3 and float(sample[-1]['wall_heat_W']) > 0
    print(EXE, 'thermal graph, cadence, restart, LTS, overset and ALE passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true')
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        if parser.parse_args().advance:
            update(folder)
            replay(folder)
        else:
            setup(folder)
