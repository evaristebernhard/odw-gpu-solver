"""Short zero-dimensional consistency checks, with no external packages."""
import csv
import math
from pathlib import Path
import tempfile

from restart_checks import run


ATOMS = {
    'H2': (2, 0, 0), 'H': (1, 0, 0), 'O2': (0, 2, 0), 'O': (0, 1, 0),
    'OH': (1, 1, 0), 'H2O': (2, 1, 0), 'HO2': (1, 2, 0),
    'H2O2': (2, 2, 0), 'N2': (0, 0, 2),
}


def elements(row):
    total = [0., 0., 0.]
    for name, formula in ATOMS.items():
        weight = sum(n * m for n, m in zip(formula, (1.00794, 15.9994, 14.0067)))
        concentration = row['rho_kg_m3'] * row['Y_' + name] / weight
        for i, n in enumerate(formula):
            total[i] += n * concentration
    return total


def check(tmp, extra):
    log = run(tmp, 'odw0d_cpu', '--out r.csv --tend 1.175e-7 --dt 1e-9 --sample_every 9 ' + extra)
    with (tmp / 'r.csv').open(newline='') as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert rows[0]['time_s'] == 0 and rows[-1]['time_s'] == 1.175e-7 and rows[-1]['step'] == 118
    for row in rows:
        assert all(math.isfinite(x) for x in row.values())
        assert row['rhoE_J_m3'] == rows[0]['rhoE_J_m3']
        fractions = [row['Y_' + k] for k in ATOMS]
        assert min(fractions) >= 0 and abs(sum(fractions) - 1) < 1e-12
        for old, new in zip(elements(rows[0]), elements(row)):
            assert math.isclose(old, new, rel_tol=1e-11)
    return rows, log


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for args, error in [('--dt 0', '--dt'), ('--Tv1 300', '--mode neq'),
                            ('--vt_only 1 --mode neq --chem 0', '--chem 1'),
                            ('--sample_every 0', 'positive integer')]:
            run(tmp, 'odw0d_cpu', args, error)
        rows, log = check(tmp, '--mode eq --T1 2300')
        assert all(r['T_K'] == r['Tv_K'] for r in rows)
        assert rows[-1]['Y_OH'] > rows[0]['Y_OH']
        rows, log = check(tmp, '--mode neq --T1 2000 --Tv1 700 --vt_only 1')
        assert math.isclose(rows[0]['Tv_K'], 700, abs_tol=1e-6)
        assert rows[0]['Tv_K'] < rows[-1]['Tv_K'] < rows[-1]['T_K'] < rows[0]['T_K']
        assert all(rows[-1]['Y_' + k] == rows[0]['Y_' + k] for k in ATOMS)
        rows, log = check(tmp, '--mode neq --chem 0 --T1 2000 --Tv1 700')
        assert 'ignition_s=none' in log and rows[0]['rhoEv_J_m3'] == rows[-1]['rhoEv_J_m3']
    print('0D chemistry, V-T, energy and elemental conservation passed')
