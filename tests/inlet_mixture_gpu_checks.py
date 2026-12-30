"""Named CUDA inlet mixtures shared by the reactor and flow backends."""
from pathlib import Path
import tempfile

from heat_gpu_checks import near
from point_rates_gpu_checks import compare
from reactor_gpu_checks import BIN, read
from restart_checks import BACKGROUNDS, run

MIX = 'X_O2=1,X_N2=3.76,X_H2=2,X_H2O=0.1'
NAMED = '--inflow_mix '+MIX+' '
BASE = '--mode neq --chem 1 --T1 1500 --Tv1 870 --p1 125000 --init_only 1 '
RATES = '--rates 1 --rate_pairs 1 --out reactor.csv '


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


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        row = single(folder)
        for dimension in (2, 3):
            uniform(folder, dimension, row)
