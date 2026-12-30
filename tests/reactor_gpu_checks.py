"""Preflight and optional CUDA-only tests of the batched 0D source integrator."""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile

from reactor_checks import elements
from restart_checks import ROOT, run

BIN = 'odw0d_gpu'
BATCH = '--conditions_csv conditions.csv --mode neq --chem 1 --vt_only 1 --out states.csv --perf_json perf.json '
HEADER = 'id,p_Pa,T_K,phi,Tv_K\n'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def preflight(tmp):
    run(tmp, BIN, '--export_yaml eq.yaml')
    gas = (tmp/'eq.yaml').read_text()
    assert gas.count('- equation: ') == 19 and gas.count('model: NASA7') == 9
    assert 'species: [H2, H, O2, O, OH, H2O, HO2, H2O2, N2]' in gas
    run(tmp, BIN, '--export_yaml eq.yaml --mode eq', 'use --export_yaml FILE alone')
    run(tmp, BIN, '--export_yaml no_such_dir/eq.yaml', 'cannot stage output')
    assert not list(tmp.glob('*.tmp.*')) and (tmp/'eq.yaml').read_text() == gas
    conditions = tmp / 'conditions.csv'
    conditions.write_bytes((ROOT/'examples/reactors_gpu.csv').read_bytes())
    log = run(tmp, BIN, BATCH + '--dry_run 1')
    assert 'reactors=5 ' in log and 'dry_run binary=odw0d_gpu' in log
    assert not (tmp/'states.csv').exists() and not (tmp/'perf.json').exists()
    for args, error in [('--dt 0', '--dt'), ('--max_steps -1', 'positive integer'),
                        ('--batch_steps 2.5', 'positive integer'), ('--sample_every 0', 'positive integer'),
                        ('--summary_only yes', '0 or 1'), ('--mode eq', '--mode neq'),
                        ('--p1 101325', '--conditions_csv'), ('--chem 0', 'needs --chem 1'),
                        ('--out conditions.csv', 'conflicting file paths'),
                        ('--perf_json conditions.csv', 'conflicting file paths'),
                        ('--out perf.json', 'conflicting file paths')]:
        run(tmp, BIN, BATCH + '--dry_run 1 ' + args, error)
    run(tmp, BIN, BATCH + '--init_only 1')
    data = read(tmp/'states.csv')
    assert [s['id'] for s in data] == ['cold', 'warm', 'relax', 'reverse', 'rich']
    assert all(s['step'] == '0' and not s['ignition_s'] for s in data)
    perf = json.loads((tmp/'perf.json').read_text())
    assert perf['steps'] == 0 and perf['stop_reason'] == 'init_only' and perf['n_cells'] == 5
    for s in data:
        p, T, phi = (float(s[k]) for k in ('p0_Pa', 'T0_K', 'phi'))
        W = (2*phi*2.01588 + 31.9988 + 3.76*28.0134) / (2*phi + 1 + 3.76)
        assert math.isclose(float(s['rho_kg_m3']), p * W / (8314.462618*T), rel_tol=1e-11)
        assert math.isclose(float(s['Tv_K']), float(s['Tv0_K']), abs_tol=1e-6)
        assert math.isclose(float(s['T_K']), T, abs_tol=1e-6)
        assert math.isclose(float(s['p_Pa']), p, rel_tol=1e-11)
    previous = (tmp/'states.csv').read_bytes()
    for body, error in [
        ('id,T_K,p_Pa,phi\nbad,300,100000,1\n', 'expected id'),
        (HEADER, 'empty conditions'),
        (HEADER + 'x,100000,300,1,300\nx,100000,300,1,300', 'duplicate id'),
        (HEADER + 'x,100000,300,1,', 'empty field'),
        (HEADER + 'x,100000,300,1', 'column count'),
        (HEADER + 'x,100000,300,nan,300', 'finite number'),
        (HEADER + 'x,100000,300,-1,300', 'invalid pressure'),
        (HEADER + 'x,100000,300,1,99', 'temperature'),
        (HEADER + '=bad,100000,300,1,300', 'invalid or duplicate'),
        (HEADER + 'first,100000,300,1,300\nbad,1e-30,300,1,300', 'id=bad cell=1 step=0')]:
        conditions.write_text(body)
        run(tmp, BIN, BATCH + '--init_only 1', error)
        assert (tmp/'states.csv').read_bytes() == previous
        assert not list(tmp.glob('*.tmp.*'))
    print(BIN, 'zero-step batch, SI state, malformed inputs and protected outputs passed', flush=True)


def batch(tmp):
    # Partial blocks, several CTA boundaries, clipped last step, and both
    # directions of relaxation. Compare exact bytes across launch granularities.
    conditions = tmp / 'conditions.csv'
    text = (ROOT/'examples/reactors_gpu.csv').read_text()
    conditions.write_text(text + ''.join(f'r{i},101325,{1200+i},1,600\n' for i in range(254)))
    size = 259
    args = BATCH + '--tend 1.05e-7 --dt 1e-8 --sample_every 4 --ignition_dT 0.1 '
    run(tmp, BIN, args + '--batch_steps 1')
    path = tmp/'states.csv'
    saved = path.read_bytes()
    run(tmp, BIN, args + '--batch_steps 32')
    assert path.read_bytes() == saved
    series = read(path)
    assert len(series) == size*4
    assert [int(s['step']) for s in series[::size]] == [0, 4, 8, 11]
    assert float(series[-1]['time_s']) == 1.05e-7
    for a, b in zip(series[:size], series[-size:]):
        assert a['id'] == b['id'] and not b['ignition_s']
        assert a['rhoE_J_m3'] == b['rhoE_J_m3'] and float(b['mass_rel_change']) == 0
        assert all(a[k] == b[k] for k in b if k.startswith('Y_'))
        if a['id'] == 'cold':
            assert float(b['T_K']) == float(b['Tv_K']) == 300
        else:
            assert abs(float(a['T_K'])-float(a['Tv_K'])) > abs(float(b['T_K'])-float(b['Tv_K']))
    run(tmp, BIN, args + '--summary_only 1 --batch_steps 3')
    assert read(path) == series[-size:]
    run(tmp, BIN, '--mode neq --vt_only 1 --T1 2200 --Tv1 500 --dt 1e-8 --tend 1.05e-7 '
        '--summary_only 1 --out single.csv')
    single, = read(tmp/'single.csv')
    assert {**single, 'id': 'relax'} == series[-size+2]
    run(tmp, BIN, args + '--vt_only 0 --chem 0 --max_steps 2')
    frozen = read(path)
    assert len(frozen) == 2*size and json.loads((tmp/'perf.json').read_text())['stop_reason'] == 'max_steps'
    assert all(a['T_K'] == b['T_K'] and a['Tv_K'] == b['Tv_K'] for a, b in zip(frozen, frozen[size:]))
    print(BIN, '259 independent states, launch parity, summary, clipping and frozen chemistry passed', flush=True)


def reactive(tmp):
    args = '--mode eq --T1 2600 --dt 1e-8 --tend 3e-8 --ignition_dT 1e-7 --out hot.csv '
    run(tmp, BIN, args + '--sample_every 1')
    full = read(tmp/'hot.csv')
    assert len(full) == 4 and float(full[-1]['Y_OH']) > 0
    assert all(abs(float(r['mass_rel_change'])) < 1e-10 for r in full)
    assert all(r['rhoE_J_m3'] == full[0]['rhoE_J_m3'] for r in full)
    def inventory(row):
        return elements({k: float(v) for k, v in row.items() if k.startswith('Y_') or k == 'rho_kg_m3'})
    for row in full:
        for first, current in zip(inventory(full[0]), inventory(row)):
            assert math.isclose(first, current, rel_tol=1e-11)
    run(tmp, BIN, args + '--summary_only 1')
    assert read(tmp/'hot.csv') == full[-1:]
    # The temperature-rise indicator includes V-T exchange. Verify every
    # sub-sampling crossing by comparing dense output with a summary-only run.
    args = '--mode neq --T1 1100 --Tv1 2600 --dt 1e-8 --tend 3e-8 --ignition_dT 0.1 --out rise.csv '
    run(tmp, BIN, args + '--sample_every 1')
    heated = read(tmp/'rise.csv')
    t = 1.e-8 * .1 / (float(heated[1]['T_K'])-1100)
    assert 0 < t < 1.e-8 and math.isclose(float(heated[1]['ignition_s']), t, rel_tol=1.e-9)
    run(tmp, BIN, args + '--summary_only 1')
    assert read(tmp/'rise.csv') == heated[-1:]
    print(BIN, 'GPU source integration, H/O/N balance and threshold interpolation passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--advance', action='store_true')
    parser.add_argument('--reactive', action='store_true')
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if options.reactive:
            reactive(root)
        elif options.advance:
            batch(root)
        else:
            preflight(root)
