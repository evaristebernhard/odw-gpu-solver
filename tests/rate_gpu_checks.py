"""Check CUDA production and reaction progress rates without integrating a flow."""
import argparse
import math
from pathlib import Path
import tempfile

from reactor_gpu_checks import BIN, read
from restart_checks import ROOT, run

NAMES = 'H2 H O2 O OH H2O HO2 H2O2 N2'.split()
H = (2, 1, 0, 0, 1, 2, 1, 2, 0)
O = (0, 0, 2, 1, 1, 1, 2, 2, 0)
ARGS = '--rates 1 --mode eq --conditions_csv samples.csv --out rates.csv '


def sample(tmp):
    (tmp/'samples.csv').write_bytes((ROOT/'examples/rates_gpu.csv').read_bytes())
    run(tmp, BIN, ARGS+'--init_only 1')
    return read(tmp/'rates.csv')


def omega(row):
    return [float(row[f'omega_{name}_kmol_m3_s']) for name in NAMES]


def progress(row):
    return [float(row[f'rop_{i+1}_kmol_m3_s']) for i in range(19)]


def heat(row):
    q = [float(row[f'heat_release_{i+1}_W_m3']) for i in range(19)]
    assert all(map(math.isfinite, q))
    assert abs(float(row['heat_release_W_m3']) - math.fsum(q)) <= 1.e-14*math.fsum(map(abs, q))
    return q


def setup(tmp):
    data = sample(tmp)
    assert len(data) == 4
    for q, initial in zip(data, read(tmp/'samples.csv')):
        assert q['id'] == initial['id'] and q['step'] == '0' and 'phi' not in q
        assert float(q['time_s']) == 0 and math.isclose(float(q['T_K']), float(initial['T_K']))
        for name in NAMES:
            y = float(q['Y_'+name])
            assert math.isclose(y, float(q['Y0_'+name]), rel_tol=1.e-13)
            assert math.isclose(y, float(initial['Y_'+name]), rel_tol=1.e-13)
        w, r = omega(q), progress(q)
        contributions = heat(q)
        assert min(contributions) < 0 < max(contributions)
        assert all(math.isfinite(x) for x in w+r)
        assert not w[-1] and max(abs(x) for x in r) > 0
        for atoms in H, O:
            source = [n*a for n, a in zip(atoms, w)]
            assert abs(math.fsum(source)) < 4.e-6*math.fsum(map(abs, source)), (q['id'], source)
    assert all(any(progress(q)[i] != 0 for q in data) for i in range(19))
    saved = (tmp/'rates.csv').read_bytes()
    for option, message in [('--rates 2', 'expects 0 or 1'), ('--chem 0', 'requires enabled reactions'),
                            ('--mode neq --vt_only 1', 'requires enabled reactions')]:
        run(tmp, BIN, ARGS+'--init_only 1 '+option, message)
    header = 'id,p_Pa,T_K,'+','.join('Y_'+name for name in NAMES)+'\n'
    for text, message in [(header.replace('Y_H2,Y_H,', 'Y_H,Y_H2,'), 'mechanism order'),
                          (header+'bad,101325,850,0,0,0,0,0,0,0,0,0', 'sum of mass fractions'),
                          (header+'bad,101325,850,0,0,0,0,-.2,0,0,0,1', 'negative mass fraction')]:
        (tmp/'samples.csv').write_text(text)
        run(tmp, BIN, ARGS+'--init_only 1', message)
    assert (tmp/'rates.csv').read_bytes() == saved
    # A different vibration temperature drives the NEQ correction. A cold
    # condition exercises the built-in solver's 450 K cut-off.
    header = header.replace('T_K,', 'T_K,Tv_K,')
    (tmp/'samples.csv').write_text(header+''.join(
        f'case{i},101325,{t},{tv},3,1,10,1,1,1,1,1,81\n'
        for i, (t, tv) in enumerate([(1500, 1500), (1500, 900), (300, 300)])))
    run(tmp, BIN, ARGS+'--mode neq --init_only 1')
    a, b, cold = read(tmp/'rates.csv')
    assert math.isclose(float(a['Y_H2']), .03, rel_tol=1.e-13)
    assert math.isclose(float(b['Tv_K']), 900., abs_tol=1.e-6)
    assert progress(a) != progress(b)
    assert heat(a) != heat(b)
    assert not any(omega(cold)+progress(cold)+heat(cold))
    print(BIN, 'per-condition mixture, atom balances and EQ/NEQ rate diagnostics passed', flush=True)


def compare(tmp):
    # Cantera evaluates a static state only. No reference ODE or flow
    # integration is needed. Normalize by gross rates to handle cancellation.
    import cantera as ct
    import numpy as np

    run(tmp, BIN, '--export_yaml eq.yaml')
    gas = ct.Solution(str(tmp/'eq.yaml'))
    assert gas.species_names == NAMES and gas.n_reactions == 19
    nu = gas.product_stoich_coeffs - gas.reactant_stoich_coeffs
    # Reconstruct the solver's molar enthalpies from the reference state.
    # NASA7 thermochemistry supplies the anchor, not the high-T heat capacity.
    ref = 298.15
    gas.TP = ref, ct.one_atm
    anchor = gas.partial_molar_enthalpies
    atoms = np.array([sum(s.composition.values()) for s in gas.species()])
    cp = ct.gas_constant*np.where(atoms == 1, 2.5, np.where(atoms == 2, 3.5, 4.))

    def vibration(tv):
        return ct.gas_constant*np.array([
            sum(g*t/math.expm1(t/tv) for t, g in zip(s.input_data['vibrational-temperatures'],
                                                      s.input_data['vibrational-degeneracies']))
            for s in gas.species()])

    def components(row):
        h = anchor + cp*(float(row['T_K'])-ref) + vibration(float(row['Tv_K'])) - vibration(ref)
        delta = h @ nu
        terms = np.array(heat(row))
        p = np.array(progress(row))
        # Compare the per-reaction split before introducing kinetic errors.
        err = abs(terms + delta*p)/np.maximum((abs(h) @ abs(nu))*abs(p), 1.e-30)
        assert err.max() < 5.e-9, (row['id'], err)
        return delta, terms

    errors = []
    for row in sample(tmp):
        gas.TPY = float(row['T_K']), float(row['p_Pa']), [float(row['Y_'+k]) for k in NAMES]
        w, r = np.array(omega(row)), np.array(progress(row))
        scale = gas.forward_rates_of_progress + gas.reverse_rates_of_progress
        reaction_error = abs(r-gas.net_rates_of_progress)/np.maximum(scale, 1.e-30)
        species_error = abs(w-gas.net_production_rates)/np.maximum(abs(nu)@scale, 1.e-30)
        reconstruction = abs(w-nu@r)/np.maximum(abs(nu)@abs(r), 1.e-30)
        delta, terms = components(row)
        heat_error = abs(terms + delta*gas.net_rates_of_progress)/np.maximum(abs(delta)*scale, 1.e-30)
        error = [float(x.max()) for x in (reaction_error, species_error, reconstruction, heat_error)]
        errors.append(error)
        assert error[0] < 5.e-5, (row['id'], gas.reaction(int(reaction_error.argmax())).equation, error)
        assert error[1] < 5.e-5, (row['id'], NAMES[species_error.argmax()], error)
        assert error[2] < 2.e-6, (row['id'], error)
        assert error[3] < 5.e-5, (row['id'], error)
    # At split temperatures test only enthalpy bookkeeping with the measured
    # local rates. The exported Cantera mechanism has no NEQ correction.
    split = []
    for i, line in enumerate((tmp/'samples.csv').read_text().splitlines()):
        fields = line.split(',')
        fields.insert(3, 'Tv_K' if i == 0 else '510')
        split.append(','.join(fields))
    (tmp/'samples.csv').write_text('\n'.join(split)+'\n')
    run(tmp, BIN, ARGS+'--mode neq --init_only 1')
    neq_rows = read(tmp/'rates.csv')
    assert len(neq_rows) == 4
    for row in neq_rows:
        assert math.isclose(float(row['Tv_K']), 510., abs_tol=1.e-5)
        components(row)
    print(BIN, 'Cantera', ct.__version__, 'max scaled EQ errors (progress, species, reconstruction, heat)',
          np.max(errors, axis=0), flush=True)


def unchanged(tmp):
    (tmp/'samples.csv').write_bytes((ROOT/'examples/rates_gpu.csv').read_bytes())
    opt = ARGS+'--dt 1e-12 --max_steps 2 --sample_every 1 '
    run(tmp, BIN, opt)
    measured = read(tmp/'rates.csv')
    run(tmp, BIN, opt+'--rates 0')
    plain = read(tmp/'rates.csv')
    assert len(plain) == len(measured) == 12
    for a, b in zip(plain, measured):
        assert a == {k: v for k, v in b.items() if not k.startswith(('omega_', 'rop_', 'heat_release_'))}
    assert progress(measured[0]) != progress(measured[-4])
    print(BIN, 'sampling leaves all state and integration fields unchanged', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--cantera', action='store_true')
    group.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        (compare if args.cantera else unchanged if args.advance else setup)(Path(directory))
