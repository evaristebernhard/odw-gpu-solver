"""3D CUDA isothermal walls. All setups and short advances are chemistry-free."""
import argparse
import math
from pathlib import Path
import tempfile

from point_checks import rows
from restart_checks import run
from surface_checks import H, L, W, near, records

EXE = 'odw3d_gpu'
CLOSED = ('--nx 10 --ny 6 --nz 2 --theta 0 --Ma1 0 --chem 0 --phi 1 --p1 101325 '
          '--T1 800 --snap 0 --out_fmt none --bc inlet:slip_wall --bc outlet:slip_wall ')
NEQ = '--mode neq --Tv1 1500 '
TOP = '--bc top:slip_wall '
LOG = '--surface_csv sections.csv --surface_every 1 --history_csv h.csv --history_every 1 --history_species 1 '
DT = 1.e-9
WALL_KEYS = ('wall_T_K', 'wall_heat_W', 'wall_q_W_m2')


def wall(tw):
    return '--bc wall:noslip_wall' + (f':tw={tw} ' if tw else ' ')


def conductivity(eq):
    # Independent mixture value for 2 H2 + O2 + 3.76 N2 at 800 K.
    x = (2., 1., 3.76)
    mass = sum(n*w for n, w in zip(x, (2.01588, 31.9988, 28.0134)))
    heat = 3.5 * sum(x)
    if eq:
        for n, theta in zip(x, (6332., 2273., 3395.)):
            v = theta/800.
            heat += n*v*v*math.exp(-v)/math.expm1(-v)**2
    mu = 1.716e-5*(800./273.15)**1.5*383.55/(800.+110.4)
    return mu*8314.462618*heat/(mass*.72)


def setup(tmp):
    base = CLOSED+TOP+NEQ
    for bad in ('noslip_wall:tw=0', 'noslip_wall:tw=nan', 'noslip_wall:tw=99',
                'noslip_wall:tw=30001', 'symmetry:tw=300', 'slip_wall:tw=800',
                'noslip_wall:tw=400,tw=500', 'noslip_wall:tv=600'):
        run(tmp, EXE, base+'--dry_run 1 --bc wall:'+bad, 'invalid --bc')
    assert 'isothermal_wall=wall' in run(tmp, EXE, base+wall(400)+'--dry_run 1')
    run(tmp, EXE, base+LOG+wall(None)+'--init_only 1')
    assert not set(WALL_KEYS).intersection(records(tmp)[0])
    # Boundary file and CLI definitions with the same values must agree.
    (tmp/'bc.txt').write_text('wall:noslip_wall:tw=4.0e2 # gas-side wall\n')
    run(tmp, EXE, base+'--bc_file bc.txt --init_only 1 --restart_save initial')
    read = base+'--dry_run 1 --restart_load initial '
    run(tmp, EXE, read+wall(400))
    for tw in (None, 401):
        run(tmp, EXE, read+wall(tw), 'boundary conditions')
    for mode, eq in [(NEQ, False), ('--mode eq ', True)]:
        opt = (CLOSED+mode+wall(400)+'--bc top:noslip_wall:tw=1000 --init_only 1 '
               '--plane_probe wall:x=0.003 --turb 2 --diff 1 ')
        log = run(tmp, EXE, opt+LOG)
        assert log.count('wall_heat patch=') == 2
        summaries = [line for line in log.splitlines() if line.startswith('wall_heat patch=')]
        console = run(tmp, EXE, opt)
        assert all(line in console for line in summaries)
        for s in records(tmp):
            if s['kind'] != 'patch' or s['name'] not in ('wall', 'top'):
                assert all(not s[key] for key in WALL_KEYS)
                continue
            tw = 400 if s['name'] == 'wall' else 1000
            q = conductivity(eq)*(800.-tw)/(H/12.)
            near(s['T_K'], 800., 1.e-12)
            near(s['wall_T_K'], tw)
            near(s['wall_q_W_m2'], q, 1.e-10)
            near(s['wall_heat_W'], q*L*W, 1.e-10)
            assert float(s['mdot_kg_s']) == 0 and not s['Fy_N']
    print(EXE, 'thermal inputs, restart guards and analytical EQ/NEQ wall rates passed', flush=True)


def balance(tmp):
    for mesh, mode, tw in [('hex', NEQ, 400), ('hex', '--mode eq ', 1200),
                            ('tet', NEQ, 400), ('hex', NEQ, 800)]:
        args = CLOSED+TOP+mode+wall(tw)+LOG+f'--max_steps 1 --dt_max {DT} --mesh_type {mesh}'
        run(tmp, EXE, args)
        a, b = rows(tmp/'h.csv')
        for key in ('mass_kg', 'mass_H2_kg', 'mass_O2_kg', 'mass_N2_kg'):
            assert math.isclose(float(a[key]), float(b[key]), rel_tol=2.e-12)
        heat = [float(s['wall_heat_W']) for s in records(tmp) if s['name'] == 'wall']
        assert len(heat) == 2
        measured = (float(a['E_tot_J'])-float(b['E_tot_J']))/DT
        if tw == 800:
            assert abs(measured) < 1.e-9 and max(map(abs, heat)) < 1.e-12
            continue
        assert measured*(800.-tw) > 0
        # Surface samples use the accepted endpoints. Heun uses a predictor
        # at the second evaluation, so this comparison uses a small dt.
        error = abs(measured/(sum(heat)/2.)-1.)
        assert error < 4.e-6, (args, heat, measured)
        print(EXE, mesh, 'Tw', tw, 'one-step energy/heat discrepancy', error, flush=True)


def timestep_and_resume(tmp):
    # Compare two otherwise identical uniform states. No initial flux
    # when Tw=T, yet the Jacobian still contributes to the stability rate.
    rates = []
    for tw in (None, 800):
        run(tmp, EXE, CLOSED+TOP+NEQ+wall(tw)+LOG+'--max_steps 1 --cfl 0.4 --tend 0.001')
        a, b = rows(tmp/'h.csv')
        rates.append(.4/float(b['time_s']))
    density = float(a['mass_kg'])/(L*H*W)
    cv = 2.5*101325./(density*800.)
    near(rates[1]-rates[0], conductivity(False)/(density*cv*(H/6.)*(H/12.)), 1.e-5)
    args = (CLOSED+NEQ+wall(400)+'--bc top:noslip_wall:tw=1200 --turb 2 --diff 1 '
            '--dt_max 2e-9 --wall_forces 1 --surface_csv sections.csv --surface_every 1 ')
    run(tmp, EXE, args+'--max_steps 5 --sync_batch 9 --restart_save whole')
    expected = [s for s in records(tmp) if int(s['step']) >= 2]
    run(tmp, EXE, args+'--max_steps 2 --sync_batch 1 --restart_save part')
    run(tmp, EXE, args+'--max_steps 5 --sync_batch 3 --restart_load part --restart_save resumed')
    assert (tmp/'whole').read_bytes() == (tmp/'resumed').read_bytes()
    assert expected == records(tmp)
    print(EXE, 'thermal timestep and two-wall SST restart passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true')
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        if parser.parse_args().advance:
            balance(folder)
            timestep_and_resume(folder)
        else:
            setup(folder)
