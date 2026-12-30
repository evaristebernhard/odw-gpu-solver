"""Check CUDA production and reaction progress rates without integrating a flow."""
import argparse
import csv
import math
from pathlib import Path
import re
import tempfile

from reactor_gpu_checks import BIN, read
from restart_checks import ROOT, run

NAMES = 'H2 H O2 O OH H2O HO2 H2O2 N2'.split()
H = (2, 1, 0, 0, 1, 2, 1, 2, 0)
O = (0, 0, 2, 1, 1, 1, 2, 2, 0)
ARGS = '--rates 1 --mode eq --conditions_csv samples.csv --out rates.csv '


def sample(tmp, pairs=False):
    (tmp/'samples.csv').write_bytes((ROOT/'examples/rates_gpu.csv').read_bytes())
    run(tmp, BIN, ARGS+'--init_only 1'+(' --rate_pairs 1' if pairs else ''))
    return read(tmp/'rates.csv')


def split_samples(tmp):
    base = read(ROOT/'examples/rates_gpu.csv')
    columns = list(base[0])
    columns.insert(3, 'Tv_K')
    expected = []
    with (tmp/'samples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for row in base:
            t = float(row['T_K'])
            # Check both signs and the removable 1/Gamma = 0 singularity,
            # plus large temperature splits including the upper limiter.
            zero = 1/(1/t + 1/50000)
            temps = [t-1.1, t-.9, t, t+.9, t+1.1, zero-.01, zero, zero+.01,
                     510., 1200., 3000., 5000.]
            for i, tv in enumerate(temps):
                name = row['id']+'_'+str(i)
                writer.writerow(dict(row, id=name, Tv_K=tv))
                expected.append((name, t, tv))
    run(tmp, BIN, ARGS+'--mode neq --init_only 1 --rate_pairs 1')
    data = read(tmp/'rates.csv')
    assert len(data) == len(expected)
    for row, (name, t, tv) in zip(data, expected):
        assert row['id'] == name and row['step'] == '0'
        assert math.isclose(float(row['T_K']), t, abs_tol=1.e-5)
        assert math.isclose(float(row['Tv_K']), tv, abs_tol=1.e-5)
    return data


def omega(row):
    return [float(row[f'omega_{name}_kmol_m3_s']) for name in NAMES]


def progress(row):
    return [float(row[f'rop_{i+1}_kmol_m3_s']) for i in range(19)]


def directions(row):
    fwd = [float(row[f'rop_fwd_{i+1}_kmol_m3_s']) for i in range(19)]
    rev = [float(row[f'rop_rev_{i+1}_kmol_m3_s']) for i in range(19)]
    assert all(math.isfinite(x) and x >= 0 for x in fwd+rev)
    for r, f, b in zip(progress(row), fwd, rev):
        # The net update uses FP32 products and a possible fused subtraction.
        # The diagnostic stores the products of the same operands in FP64.
        assert abs(r-(f-b)) <= 2.e-7*(f+b), (r, f, b)
    return fwd, rev


def check_append(plain, paired):
    assert len(plain) == len(paired) > 0
    names = [f'rop_{d}_{i}_kmol_m3_s' for i in range(1, 20) for d in ('fwd', 'rev')]
    for a, b in zip(plain, paired):
        assert list(b) == list(a)+names
        assert all(b[k] == v for k, v in a.items())
        directions(b)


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
    check_append(data, sample(tmp, pairs=True))
    sizes = [int(re.search(r'est_mem_bytes=(\d+)', run(tmp, BIN, ARGS+f'--dry_run 1 --rate_pairs {i}'))[1])
             for i in (0, 1)]
    assert sizes[1]-sizes[0] == len(data)*2*19*8
    saved = (tmp/'rates.csv').read_bytes()
    for option, message in [('--rates 2', 'expects 0 or 1'), ('--chem 0', 'requires enabled reactions'),
                            ('--rate_pairs 2', 'expects 0 or 1'), ('--rates 0 --rate_pairs 1', 'requires --rates 1'),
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
    run(tmp, BIN, ARGS+'--mode neq --init_only 1 --rate_pairs 1')
    a, b, cold = read(tmp/'rates.csv')
    assert math.isclose(float(a['Y_H2']), .03, rel_tol=1.e-13)
    assert math.isclose(float(b['Tv_K']), 900., abs_tol=1.e-6)
    assert progress(a) != progress(b)
    assert heat(a) != heat(b)
    fwd, rev = directions(cold)
    assert not any(omega(cold)+progress(cold)+heat(cold)+fwd+rev)
    # R5, R10 and R18 have the same CVCV factor in both directions, so
    # the ratio to a same-T baseline needs no external chemistry library.
    # A former 1 K switch produced ratios [5, 1, 1, 1, 5] close to equilibrium.
    baselines = {row['id']: progress(row) for row in data}
    for row in split_samples(tmp):
        directions(row)
        baseline = baselines[row['id'].rsplit('_', 1)[0]]
        current = progress(row)
        t, tv = float(row['T_K']), float(row['Tv_K'])
        for i, theta, ta in [(5, 5370, 548.51), (10, 1580, 543.48), (18, 1250, 22896.49)]:
            ratio = current[i-1]/baseline[i-1]
            expected = cvcv(t, tv, theta, ta)
            assert math.isclose(ratio, expected, rel_tol=5.e-5), (row['id'], i, ratio, expected)
    print(BIN, 'per-condition mixture, atom balances and EQ/NEQ rate diagnostics passed', flush=True)


def cvcv(t, tv, theta, ta):
    # Direct double-precision evaluation of Shi et al. (2017), Eq. (5),
    # doi:10.1080/00102202.2016.1260561. Use the repository's parameters.
    u, ed, ea = 50000., 55000., min(.5*ta, 55000.)

    def q(b, energy):
        return math.expm1(-energy*b)/math.expm1(-theta*b) if b else energy/theta

    a = math.exp(-ea/t)
    gamma = 1/tv-1/t-1/u
    b0, star = 1/tv-1/u, 1/t-1/u
    num = math.fsum([a*q(gamma, ea), q(b0, ed), -q(b0, ea)])
    den = math.fsum([a*q(-1/u, ea), q(star, ed), -q(star, ea)])
    phi = q(1/t, ed)/q(1/tv, ed)*num/den
    return max(.05, min(phi, 5.))


def split_progress(gas, tv, gas_constant):
    # Cantera supplies equilibrium rates in both directions at T. Apply
    # the built-in model independently, using 1-based reaction numbers.
    t = gas.T
    fwd, rev = gas.forward_rates_of_progress, gas.reverse_rates_of_progress
    for i, xi in [(2, .31), (3, .25), (4, .29)]:
        rate = gas.reaction(i-1).rate
        te = t*(tv/t)**(xi/(1+xi))
        ta = rate.activation_energy/gas_constant
        fwd[i-1] *= (te/t)**rate.temperature_exponent*math.exp(ta*(1/t-1/te))
    # CVCV channels with nonpositive activation temperatures stay thermal.
    for i, name in [(1, 'H2'), (5, 'OH'), (10, 'HO2'), (11, 'HO2'), (12, 'HO2'),
                    (15, 'H2O2'), (16, 'H2O2'), (18, 'H2O2')]:
        theta = gas.species(name).input_data['vibrational-temperatures'][0]
        ta = gas.reaction(i-1).rate.activation_energy/gas_constant
        phi = cvcv(t, tv, theta, ta)
        if i != 1:
            fwd[i-1] *= phi
        if i in (1, 5, 10, 18):
            rev[i-1] *= phi
    return fwd, rev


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

    def check(row, neq):
        gas.TPY = float(row['T_K']), float(row['p_Pa']), [float(row['Y_'+k]) for k in NAMES]
        w, r = np.array(omega(row)), np.array(progress(row))
        if neq:
            fwd, rev = split_progress(gas, float(row['Tv_K']), ct.gas_constant)
            net = fwd-rev
            source = nu@net
        else:
            net = gas.net_rates_of_progress
            fwd, rev = gas.forward_rates_of_progress, gas.reverse_rates_of_progress
            source = gas.net_production_rates
        scale = fwd+rev
        measured_f, measured_r = directions(row)
        err_f = abs(measured_f-fwd)/np.maximum(fwd, 1.e-30)
        err_r = abs(measured_r-rev)/np.maximum(rev, 1.e-30)
        reaction_error = abs(r-net)/np.maximum(scale, 1.e-30)
        species_error = abs(w-source)/np.maximum(abs(nu)@scale, 1.e-30)
        reconstruction = abs(w-nu@r)/np.maximum(abs(nu)@abs(r), 1.e-30)
        delta, terms = components(row)
        heat_error = abs(terms + delta*net)/np.maximum(abs(delta)*scale, 1.e-30)
        error = [float(x.max()) for x in (reaction_error, species_error, reconstruction, heat_error, err_f, err_r)]
        assert error[0] < 5.e-5, (row['id'], gas.reaction(int(reaction_error.argmax())).equation, error)
        assert error[1] < 5.e-5, (row['id'], NAMES[species_error.argmax()], error)
        assert error[2] < 2.e-6, (row['id'], error)
        assert error[3] < 5.e-5, (row['id'], error)
        for label, err in [('forward', err_f), ('reverse', err_r)]:
            assert err.max() < 5.e-5, (row['id'], label, gas.reaction(int(err.argmax())).equation, err)
        return error

    for mode, data in [('EQ', sample(tmp, pairs=True)), ('NEQ', split_samples(tmp))]:
        errors = [check(row, mode == 'NEQ') for row in data]
        print(BIN, 'Cantera', ct.__version__, mode, len(data), 'states, max scaled errors',
              '(progress, species, reconstruction, heat, forward, reverse)', np.max(errors, axis=0), flush=True)


def unchanged(tmp):
    (tmp/'samples.csv').write_bytes((ROOT/'examples/rates_gpu.csv').read_bytes())
    opt = ARGS+'--dt 1e-12 --max_steps 2 --sample_every 1 '
    run(tmp, BIN, opt+'--rate_pairs 1')
    measured = read(tmp/'rates.csv')
    run(tmp, BIN, opt+'--rates 0')
    plain = read(tmp/'rates.csv')
    assert len(plain) == len(measured) == 12
    for a, b in zip(plain, measured):
        directions(b)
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
