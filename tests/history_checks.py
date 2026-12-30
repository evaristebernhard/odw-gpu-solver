"""Check diagnostic sampling against uniform flow and binary restart state."""
import argparse
import csv
import math
from pathlib import Path
import re
import tempfile

from restart_checks import BACKGROUNDS, run


def rows(tmp, file, steps):
    with (tmp / file).open(newline='') as f:
        data = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert [r['step'] for r in data] == steps, data
    assert all(math.isfinite(v) for row in data for v in row.values())
    assert all(b['time_s'] > a['time_s'] for a, b in zip(data, data[1:]))
    assert data[0]['rho_rel_l2'] == data[0]['p_rel_l2'] == 0
    return data


def uniform(tmp, exe, dim):
    base = (BACKGROUNDS[dim] + ' --chem 0 --snap 0 --theta 0 --phi 0.7 --T1 340'
            ' --p1 135000 --Ma1 0.45 --max_steps 23 --tend 1e-5')
    opts = ' --history_csv uniform.csv --history_every 7'
    for bad, error in [('--history_every 2', 'requires --history_csv'),
                       ('--history_csv data --history_every 0', 'positive integer'),
                       ('--history_csv data --history_every 2.5', 'positive integer'),
                       ('--history_csv data --perf_json ./data', 'conflicting'),
                       ('--history_csv data --restart_save ./data', 'conflicting'),
                       ('--Ma1 -1', '--Ma1'), ('--p1 0', '--p1')]:
        run(tmp, exe, base + ' --dry_run 1 ' + bad, error)
    if dim == 2:
        run(tmp, exe, base + ' --dry_run 1 --out trial --history_csv trial_neq_probes.csv', 'conflicting')
    sizes = []
    for extra in ('', opts):
        out = run(tmp, exe, base + ' --dry_run 1' + extra)
        sizes.append(int(re.search(r'est_mem_bytes=(\d+)', out)[1]))
    assert sizes[1] > sizes[0] and not (tmp / 'uniform.csv').exists()
    run(tmp, exe, base + opts)
    data = rows(tmp, 'uniform.csv', [0, 7, 14, 21, 23])
    # The specified equivalence ratio gives 1.4 H2 + O2 + 3.76 N2 by mole.
    mw = (1.4 * 2.01588 + 31.9988 + 3.76 * 28.0134) / (1.4 + 1 + 3.76)
    rho = 135000 * mw / (8314.462618 * 340)
    mass = rho * 0.006 * 0.003 * (0.0004 if dim == 3 else 1)
    assert math.isclose(data[0]['mass_kg'], mass, rel_tol=1e-11), data[0]
    for row in data:
        for field, value in [('mass_kg', mass), ('p_min_Pa', 135000), ('p_max_Pa', 135000),
                             ('Ma_max', 0.45), ('T_min_K', 340), ('T_max_K', 340)]:
            assert math.isclose(row[field], value, rel_tol=2e-5), (exe, field, row)
        assert max(row['rho_rel_l2'], row['p_rel_l2']) < 2e-5, row
    print(exe, 'uniform flow, SI units, CLI and storage passed', flush=True)


def transient(tmp, exe, dim):
    base = (BACKGROUNDS[dim] + ' --snap 0 --tend 1e-5 --mode eq --max_steps 33'
            ' --turb 2 --pasr 1 --noslip 1 --inflow_unsteady sin --inflow_T_amp 0.025')
    run(tmp, exe, base + ' --restart_save baseline')
    opts = ' --history_every 6 --restart_every 7'
    log = run(tmp, exe, base + opts + ' --history_csv log.csv --restart_save monitored --check_conservation 1')
    data = rows(tmp, 'log.csv', [0, 6, 12, 18, 24, 30, 33])
    assert data[-1]['rho_rel_l2'] > 0 and data[-1]['p_rel_l2'] > 0
    assert all(r['max_abs_T_Tv_K'] == 0 for r in data)
    for idx, phase in [(0, 'initial'), (-1, 'final')]:
        line, = [x for x in log.splitlines() if x.startswith('conservation=' + phase)]
        values = dict(s.split('=') for s in line.split())
        for col, name in [('mass_kg', 'mass'), ('E_tot_J', 'E_tot'), ('Px_kg_m_s', 'Px')]:
            assert math.isclose(data[idx][col], float(values[name]), rel_tol=5e-11), (data[idx], line)
    assert (tmp / 'baseline').read_bytes() == (tmp / 'monitored').read_bytes()
    run(tmp, exe, base + ' --max_steps 17 --restart_save mid')
    run(tmp, exe, base + opts + ' --restart_load mid --restart_save resumed --history_csv resumed.csv')
    resumed = rows(tmp, 'resumed.csv', [17, 18, 24, 30, 33])
    assert resumed[-1] == data[-1]
    assert (tmp / 'baseline').read_bytes() == (tmp / 'resumed').read_bytes()
    # A continuation whose step limit was already met emits only its loaded state.
    run(tmp, exe, base + ' --restart_load baseline --history_csv noop.csv')
    rows(tmp, 'noop.csv', [33])
    print(exe, 'sampling, conservation, replay and bitwise invariance passed', flush=True)


def capped(tmp, exe, dim):
    args = (BACKGROUNDS[dim] + ' --chem 0 --tend 1.05e-8 --dt_max 1e-9 --snap 0'
            ' --out silent --out_fmt none --history_csv capped.csv --history_every 1'
            ' --restart_save capped --check_conservation 1')
    if dim == 2:
        args += ' --lts 1'
    log = run(tmp, exe, args)
    data = rows(tmp, 'capped.csv', list(range(12)))
    for i, row in enumerate(data):
        assert math.isclose(row['time_s'], min(i * 1e-9, 1.05e-8), rel_tol=1e-13), row
    assert not list(tmp.glob('silent*.vtk')) and not list(tmp.glob('silent*.dat'))
    assert 'conservation=final' in log
    if dim == 3:
        assert 'boundary_mass_imbalance_pct=' in log
    run(tmp, exe, args + ' --dt_max 0', '--dt_max')
    run(tmp, exe, args + ' --restart_load capped --dt_max 2e-9 --dry_run 1', 'time stepping')
    print(exe, 'step cap, clipped tail and disabled snapshots passed', flush=True)


def hot_start(tmp, exe, dim, reactor='odw0d_cpu'):
    # There is no time for transport to change the initially uniform stationary
    # field. All four solvers must apply exactly one source update.
    common = '--mode eq --T1 2600 --tend 1e-8'
    run(tmp, reactor, common + ' --dt 1e-8 --out cell.csv')
    with (tmp / 'cell.csv').open() as f:
        expected = list(csv.DictReader(f))[-1]
    grid = '--dx 2e-4' if dim == 2 else '--nx 4 --ny 2 --nz 1'
    base = grid + ' --Ma1 0 --theta 0 --max_steps 1 --out_fmt none --history_csv hot.csv '
    run(tmp, exe, base + common)
    last = rows(tmp, 'hot.csv', [0, 1])[-1]
    assert last['time_s'] == 1e-8
    for k in ('T_min_K', 'T_max_K'):
        assert math.isclose(last[k], float(expected['T_K']), abs_tol=0.005), (exe, expected, last)

    table = tmp / 'tv.csv'
    table.write_text('t_s,p_Pa,T_K,Mach,phi,Tv_K\n0,101325,1200,0,1,800\n1,101325,1200,0,1,900\n')
    thermal = base + '--mode neq --T1 1200 --Tv1 800 --chem 0 --inflow_csv tv.csv'
    run(tmp, exe, thermal + ' --restart_save thermal')
    for row in rows(tmp, 'hot.csv', [0, 1]):
        assert math.isclose(row['T_max_K'], 1200, abs_tol=0.005)
        assert math.isclose(row['max_abs_T_Tv_K'], 400, abs_tol=0.005)
    run(tmp, exe, thermal + ' --Tv1 900 --restart_load thermal --dry_run 1', 'checkpoint inflow')
    run(tmp, exe, thermal + ' --mode eq --dry_run 1', '--mode neq')
    run(tmp, exe, base + '--inflow_Tv_y0 750 --dry_run 1', 'inflow_Tv')
    run(tmp, exe, base + '--Tv1 0 --dry_run 1', '--Tv1')
    table.write_text('t_s,p_Pa,T_K,Mach,phi,Tv_K\n0,101325,1200,0,1\n')
    run(tmp, exe, thermal + ' --dry_run 1', 'CSV row')
    print(exe, 'one chemical update and independent Tv passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--gpu', action='store_true')
    mode.add_argument('--gpu-only', action='store_true')
    args = parser.parse_args()
    for backend in (['cpu', 'gpu'] if args.gpu else ['gpu'] if args.gpu_only else ['cpu']):
        for dim in BACKGROUNDS:
            with tempfile.TemporaryDirectory() as tmp:
                binary = f'odw{dim}d_{backend}'
                uniform(Path(tmp), binary, dim)
                transient(Path(tmp), binary, dim)
                capped(Path(tmp), binary, dim)
                hot_start(Path(tmp), binary, dim, 'odw0d_gpu' if args.gpu_only else 'odw0d_cpu')
