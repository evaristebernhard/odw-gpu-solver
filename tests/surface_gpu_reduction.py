"""CUDA patch/cut reductions, including multiple geometry batches."""
import argparse
from pathlib import Path
import tempfile

from restart_checks import run
from surface_checks import BASE, H, L, W, near, records

EXE = 'odw3d_gpu'
OUTPUT = ' --surface_csv sections.csv --surface_every 1 --plane_probe mid:x=0.003 '


def lookup(tmp, name):
    sample, = [s for s in records(tmp) if s['name'] == name]
    return sample


def reduction(tmp):
    run(tmp, EXE, BASE + OUTPUT + '--init_only 1')
    uniform = lookup(tmp, 'mid')
    assert float(uniform['U_unif']) == 1.
    # The front/back patch alone has 16,800 faces. It straddles the
    # device batch boundary at 16,384 and must retain both partials.
    args = (BASE + '--init_only 1 --nx 100 --ny 84 --nz 1 '
            '--init_box y=0:0.0015,Mach=0.9 --patch_stats 1 ')
    log = run(tmp, EXE, args+OUTPUT)
    assert log.count('Patch summary') == log.count('plane_probe=mid ') == 1
    sym, cut = lookup(tmp, 'sym'), lookup(tmp, 'mid')
    near(sym['area_m2'], 2*L*H, 1.e-12)
    near(sym['Mach'], .6, 1.e-12)
    near(cut['area_m2'], H*W, 1.e-12)
    near(cut['U_unif'], .75, 1.e-12)
    near(cut['mdot_kg_s'], 2*float(uniform['mdot_kg_s']))
    console = run(tmp, EXE, args+'--plane_probe mid:x=0.003')
    for prefix in ['plane_probe=mid ', 'patch=sym ']:
        summary, = [line for line in log.splitlines() if line.startswith(prefix)]
        assert summary in console
    print(EXE, 'uniform reference, merged variance and multi-page integration passed', flush=True)


def prescribed(tmp):
    args = (BASE + OUTPUT + '--init_only 1 --nx 3 --ny 65 --nz 3 --T1 600 '
            '--bc outlet:pressure_outlet:p=101325 --bc inlet:')
    for inlet in ('massflow_inlet:mdot=6e-5,tt=650,tv=450',
                  'total_inlet:pt=110000,tt=650,tv=450'):
        run(tmp, EXE, args+inlet)
        entry = lookup(tmp, 'inlet')
        near(entry['area_m2'], H*W, 1.e-12)
        near(lookup(tmp, 'outlet')['p_Pa'], 101325)
        assert float(entry['mdot_kg_s']) < 0
        if inlet.startswith('massflow'):
            near(entry['mdot_kg_s'], -6.e-5, 1.e-10)
        else:
            near(entry['pt_Pa'], 110000)
    print(EXE, 'mass-flow pressure reduction and prescribed face states passed', flush=True)


def moving(tmp):
    # The laboratory plane is just above a composition interface at t=0.
    # Upward translation carries the lower layer through it in one step.
    args = (BASE + '--phi 0 --init_box y=0:0.0015,phi=1.2 --move_vy 10 --max_steps 2 '
            '--dt_max 1e-9 --plane_probe fixed:y=0.001500005 --surface_every 1 --surface_csv sections.csv')
    run(tmp, EXE, args)
    a, b, c = [s for s in records(tmp) if s['name'] == 'fixed']
    assert float(a['Y_H2']) == 0 and min(float(b['Y_H2']), float(c['Y_H2'])) > .02
    for sample in (a, b, c):
        near(sample['area_m2'], L*W, 1.e-12)
    print(EXE, 'moving cut selected new cells across a material interface', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true')
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        if parser.parse_args().advance:
            moving(folder)
        else:
            reduction(folder)
            prescribed(folder)
