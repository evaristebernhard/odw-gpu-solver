"""Named CUDA inlet mixtures shared by the reactor and flow backends."""
import argparse
import math
from pathlib import Path
import re
import tempfile

from heat_gpu_checks import near
from mesh_quality_checks import write_plot3d
from point_rates_gpu_checks import compare
from reactor_gpu_checks import BIN, read
from restart_checks import BACKGROUNDS, ROOT, run

MIX = 'X_O2=1,X_N2=3.76,X_H2=2,X_H2O=0.1'
NAMED = '--inflow_mix '+MIX+' '
BASE = '--mode neq --chem 1 --T1 1500 --Tv1 870 --p1 125000 --init_only 1 '
RATES = '--rates 1 --rate_pairs 1 --out reactor.csv '
TABLE = ROOT/'examples/species_inlet_gpu.csv'
INLET = (' --mode neq --chem 0 --T1 700 --Tv1 600 --Ma1 2 --theta 0 --diff 0 --out_fmt none --snap 0 '
         '--inflow_mix X_N2=4,X_O2=1 --inflow_csv profile.csv --dt_max 1e-9 --max_steps 3 ')


def expected(y, t, basis):
    # Independent analytic interpolant for the example. The row sums
    # alternate between 10 and 100, with different height grids at t=0,2 ns.
    early = min(max(100*y, 0.), .2)
    late = (.1 if y < .0005 else .1+200*(y-.0005) if y < .0015 else
            .3-(y-.0015)/.006 if y < .003 else .05)
    f = min(max(t/2.e-9, 0.), 1.)
    h = early*(1-f)+late*f
    parts = {'H2': h, 'O2': .2, 'N2': .8-h}
    if basis == 'X':
        for name, mass in (('H2', 2.01588), ('O2', 31.9988), ('N2', 28.0134)):
            parts[name] *= mass
    return {'Y_'+k: v/sum(parts.values()) for k, v in parts.items()}


def surface(rows, basis):
    for row in rows:
        parts = [expected((j+.5)*.003/5, float(row['time_s']), basis) for j in range(5)]
        for key in parts[0]:
            near(row[key], sum(p[key] for p in parts)/5)
        near(row['T_K'], 700.)
        near(row['Mach'], 2., 1.e-6)
        flows = [float(v) for k, v in row.items() if k.startswith('mdot_') and k != 'mdot_kg_s']
        near(row['mdot_kg_s'], math.fsum(flows))


def table(tmp, dim):
    exe = f'odw{dim}d_gpu'
    path = tmp/'profile.csv'
    args = BACKGROUNDS[dim]+INLET
    if dim == 3:
        args += '--periodic_z 1 --surface_csv sections.csv --surface_every 1 '
    coords = [(-1., 0.), (.001, 1.e-9), (.002, 2.e-9), (.003, 3.e-9), (1., 1.), (.0015, 2.e-9)]
    flags = '--dry_run 1 '+''.join(f'--inflow_at {y},{t} ' for y, t in coords)
    for basis in ('X', 'Y'):
        data = TABLE.read_text().replace('X_', basis+'_')
        path.write_text(data)
        log = run(tmp, exe, args+flags)
        probes = [dict(pair.split('=') for pair in line.split()) for line in log.splitlines()
                  if line.startswith('inflow_at=')]
        assert len(probes) == len(coords)
        for row, (y, t) in zip(probes, coords):
            assert 'phi' not in row
            near(row['Tv_K'], 600.)
            near(sum(float(v) for k, v in row.items() if k.startswith('Y_')), 1.)
            for key, val in expected(y, t, basis).items():
                near(row[key], val)
        with_mix = int(re.search(r'est_mem_bytes=(\d+)', log)[1])
        run(tmp, exe, args+'--init_only 1 --restart_save table')
        if dim == 3:
            entry, = [r for r in read(tmp/'sections.csv') if r['name'] == 'inlet']
            surface([entry], basis)
        # The interpolation basis and every normalized row affect restarts.
        for changed in (data.replace(basis+'_', ('X' if basis == 'Y' else 'Y')+'_'),
                        data.replace('7,1,2', '6,2,2')):
            path.write_text(changed)
            run(tmp, exe, args+flags+' --restart_load table', 'checkpoint inflow')
        def swap(line):
            elements = line.split(',')
            return ','.join(elements[:-3]+elements[-3:][::-1])
        path.write_text('\n'.join(swap(line) for line in data.splitlines()))
        run(tmp, exe, args+'--restart_load table --init_only 1 --restart_save reordered')
        assert (tmp/'table').read_bytes() == (tmp/'reordered').read_bytes()
    # A scalar-only table inherits the common mixture with no extra allocation.
    path.write_text('\n'.join(line.rsplit(',', 3)[0] for line in data.splitlines()))
    plain = run(tmp, exe, args+flags)
    assert with_mix-int(re.search(r'est_mem_bytes=(\d+)', plain)[1]) == 5*9*8
    assert 'Y_H2=0 ' in plain
    run(tmp, exe, args.replace('--inflow_mix X_N2=4,X_O2=1 ', '')+flags, 'header needs phi or species')
    head = 'y_m,p_Pa,T_K,Mach,'
    for text, err in [('phi,X_N2', 'CSV header'), ('X_O2,Y_H2', 'cannot mix'),
                      ('X_N2,X_N2', 'duplicate species'), ('Y_AIR', 'unknown species'),
                      ('X_H2,X_N2\n0,100000,600,2,0,0', 'sum of mole'),
                      ('Y_O2\n0,100000,600,2,-1', 'negative mass'),
                      ('X_N2\n0,100000,600,2,', 'CSV row'),
                      ('Y_N2\n0,100000,600,2,1,4', 'CSV row')]:
        path.write_text(head+text+'\n')
        run(tmp, exe, args+flags, err)
    path.write_text(TABLE.read_text())
    run(tmp, exe, args+flags+' --inflow_phi_amp 0.1', 'cannot combine')
    print(exe, 'X/Y inlet interpolation, holds, surface values, device bytes and fingerprints OK', flush=True)


def check_inputs(tmp, exe, base):
    for extra, err in [
        ('X_H2=1,Y_N2=3', 'cannot mix'), ('Y_H2=-1', 'invalid fraction'),
        ('X_FOO=1', 'unknown species'), ('Y_O2=2,Y_O2=7', 'duplicate species'),
        ('X_H2=1,', 'expects X_name'), ('Y_OH=nan', 'invalid fraction'),
        ('Y_N2=0', 'positive finite sum'), ('Y_O2=1e308,Y_N2=1e308', 'positive finite sum'),
        ('T=300', 'expected X_'), ('Y_N2=1 --inflow_mix X_N2=1', 'duplicate --inflow_mix'),
        (MIX+' --phi 1', 'cannot combine')]:
        run(tmp, exe, base+' --dry_run 1 --inflow_mix '+extra, err)
    run(tmp, exe, base+' --dry_run 1 --phi 0 '+NAMED, 'cannot combine')


def single(tmp):
    check_inputs(tmp, BIN, BASE)
    run(tmp, BIN, BASE+RATES+NAMED)
    reference, = read(tmp/'reactor.csv')
    assert 'phi' not in reference
    for key in (k for k in reference if k.startswith('Y_')):
        near(reference['Y0_'+key[2:]], float(reference[key]))
    args = '--mode neq --conditions_csv common.csv --init_only 1 '+RATES
    path = tmp/'common.csv'
    path.write_text('id,p_Pa,T_K,Tv_K\nfirst,125000,1500,870\nsecond,101325,770,690\n')
    run(tmp, BIN, args+NAMED)
    first, second = read(tmp/'reactor.csv')
    assert all(first[key] == value for key, value in reference.items() if key != 'id')
    for key in (k for k in first if k.startswith('Y0_')):
        assert first[key] == second[key]
    for header in ('phi,Tv_K', 'Tv_K,X_H2,X_N2'):
        path.write_text('id,p_Pa,T_K,'+header+'\n')
        run(tmp, BIN, args+NAMED, 'replaces CSV')
    path.write_text('id,p_Pa,T_K,Tv_K,X_O2,X_N2,X_H2,X_H2O\nsame,125000,1500,870,1,3.76,2,.1\n')
    run(tmp, BIN, args+'--species_columns named')
    per_row, = read(tmp/'reactor.csv')
    for k, v in reference.items():
        if k not in ('id', 'ignition_s'):
            near(per_row[k], float(v), 2.e-6)
    print(BIN, 'single, common and per-row mixtures agree', flush=True)
    return reference


def uniform(tmp, dim, reference):
    exe = f'odw{dim}d_gpu'
    base = BACKGROUNDS[dim]+' '+BASE+'--out_fmt none --Ma1 0 --theta 0 '
    check_inputs(tmp, exe, base)
    for extra in ('--inflow_phi_y0 0 --inflow_phi_y1 1', '--inflow_phi_amp 0.1'):
        run(tmp, exe, base+NAMED+'--dry_run 1 '+extra, 'cannot combine')
    z = ',0.0001' if dim == 3 else ''
    args = (base+'--inflow_at 0.001,0 --point_csv probe.csv --point_rates 1 --rate_pairs 1 '
            f'--point_probe base:0.001,0.001{z} --point_probe inherit:0.003,0.001{z} '
            f'--point_probe local:0.005,0.001{z} --init_box x=0.002:0.004,T=900 '
            '--init_box x=0.004:0.006,phi=0 ')
    log = run(tmp, exe, args+NAMED+'--restart_save state')
    preview, = [line for line in log.splitlines() if line.startswith('inflow_at=')]
    preview = dict(item.split('=') for item in preview.split())
    assert 'phi' not in preview
    point, inherited, local = read(tmp/'probe.csv')
    compare(point, reference)
    for key in (k for k in reference if k.startswith('Y_')):
        for row in (point, inherited, preview):
            near(row[key], float(reference[key]))
    assert float(local['Y_H2']) == float(local['Y_H2O']) == 0.
    near(inherited['T_K'], 900., 1.e-6)
    # Reordering keys keeps the same normalized inlet fingerprint.
    reverse = '--inflow_mix '+','.join(reversed(MIX.split(',')))+' '
    run(tmp, exe, args+reverse+'--restart_load state --restart_save reread')
    assert (tmp/'state').read_bytes() == (tmp/'reread').read_bytes()
    run(tmp, exe, args+NAMED.replace('X_H2=2', 'X_H2=1')+'--restart_load state --dry_run 1', 'checkpoint inflow')
    run(tmp, exe, args+'--restart_load state --dry_run 1', 'checkpoint inflow')
    print(exe, 'fixed mixture, initial overrides, reactor rates and checkpoint inputs OK', flush=True)


def rk_times(tmp):
    # Uniform N2 and supersonic inflow at t=0 give a zero predictor
    # residual. The first column receives exactly half the H2 inflow
    # evaluated at the end of a linear ramp during Heun correction.
    exe, h = 'odw2d_gpu', 1.e-4
    base = ('--mode neq --T1 300 --Ma1 2 --theta 0 --top_outflow 1 --inflow_mix Y_N2=1 '
            '--inflow_csv ramp.csv --chem 0 --diff 0 --dt_max 1e-9 --out_fmt none --snap 0 ')
    (tmp/'ramp.csv').write_text('t_s,p_Pa,T_K,Mach,Y_N2,Y_H2\n'
                                '0,101325,300,2,1,0\n1e-9,101325,300,2,.995,.005\n')
    write_plot3d(tmp/'ramp.xyz', 13, 9, [i*h for j in range(9) for i in range(13)],
                 [j*h for j in range(9) for i in range(13)])
    for grid in ('--dx 1e-4 ', '--grid ramp.xyz '):
        options = grid+base+'--point_probe first:0.00005,0.00035 --point_csv point.csv --max_steps 1 '
        for dt in (1.e-9, 4.e-10):
            run(tmp, exe, options+f'--tend {dt}')
            before, after = read(tmp/'point.csv')
            assert float(before['Y_H2']) == 0. and float(after['time_s']) == dt
            fraction = .005*dt/1.e-9
            gas = 8314.462618*(fraction/2.01588+(1-fraction)/28.0134)
            flux = 101325./(300*gas)*2*math.sqrt(1.4*300*gas)*fraction
            near(float(after['rho_kg_m3'])*float(after['Y_H2']), .5*dt/h*flux, 3.e-6)
        run(tmp, exe, options+'--inflow_stages 1 --restart_save previous')
        assert float(read(tmp/'point.csv')[-1]['Y_H2']) == 0.
        run(tmp, exe, options+'--restart_load previous --dry_run 1', 'checkpoint boundary')
        run(tmp, exe, options+'--inflow_stages 3 --dry_run 1', 'expects 1 or 2')
        replay = grid+base+'--max_steps 11 --tend 1.05e-8 --restart_save replay '
        for stage in (1, 2):
            opt = replay+f'--inflow_stages {stage} '
            run(tmp, exe, opt)
            graph = (tmp/'replay').read_bytes()
            run(tmp, exe, opt+'--nograph 1')
            assert (tmp/'replay').read_bytes() == graph
            run(tmp, exe, opt+'--max_steps 4 --restart_save part')
            run(tmp, exe, opt+'--restart_load part')
            assert (tmp/'replay').read_bytes() == graph
    print(exe, 'RK inlet flux at clipped predictor time, legacy mode, graph and restart OK', flush=True)


def advance(tmp, dim):
    exe = f'odw{dim}d_gpu'
    z = ',0.0001' if dim == 3 else ''
    args = (BACKGROUNDS[dim]+INLET+'--point_csv inlet.csv --point_every 1 '
            f'--point_probe first:0.00005,0.0015{z} --restart_save full ')
    if dim == 3:
        args += '--periodic_z 1 --surface_csv sections.csv --surface_every 1 '
    path = tmp/'profile.csv'
    for basis in ('X', 'Y'):
        path.write_text(TABLE.read_text().replace('X_', basis+'_'))
        run(tmp, exe, args)
        initial, *points = read(tmp/'inlet.csv')
        assert float(initial['Y_H2']) == 0 and len(points) == 3
        assert all(float(p['Y_H2']) > 0 for p in points)
        if dim == 3:
            inlet = [r for r in read(tmp/'sections.csv') if r['name'] == 'inlet']
            assert len(inlet) == 4
            surface(inlet, basis)
        full = (tmp/'full').read_bytes()
        run(tmp, exe, args+'--max_steps 1 --restart_save partial')
        run(tmp, exe, args+'--restart_load partial')
        assert (tmp/'full').read_bytes() == full
    print(exe, 'three inert steps with variable species, accepted boundaries and byte-exact replay OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--advance', action='store_true')
    moving = parser.parse_args().advance
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        if not moving:
            row = single(folder)
        else:
            rk_times(folder)
        for dimension in (2, 3):
            if moving:
                advance(folder, dimension)
            else:
                uniform(folder, dimension, row)
                table(folder, dimension)
