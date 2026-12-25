"""Parser, rate and four-backend checks. All generated files stay in a temporary build."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import mech_gen as gen

# Constant-cp NASA7 test fits with distinct high-temperature coefficients.
FORMULA = {'CH4': {'C': 1, 'H': 4}, 'O2': {'O': 2}, 'CO2': {'C': 1, 'O': 2},
           'H2O': {'H': 2, 'O': 1}, 'CO': {'C': 1, 'O': 1}, 'N2': {'N': 2}}
HEAT = np.array([-74850., 0., -393520., -241826., -110530., 0.])  # kJ/kmol
MIX = 'CH4:1,O2:2,N2:7.52'


def species():
    for i, (name, comp) in enumerate(FORMULA.items()):
        mid = 1100 + i
        lo = [4, 0, 0, 0, 0, HEAT[i].item()/8.314462618 - 4*298.15, 1]
        hi = [5, 0, 0, 0, 0, lo[5]-mid, 1-math.log(mid)]
        yield dict(name=name, composition=comp, thermo={
            'model': 'NASA7', 'temperature-ranges': [200, mid, 5000], 'data': [lo, hi]})


def nasa_record(sp):
    elements = ''.join(f'{k:<2}{n:3}' for k, n in sp['composition'].items())
    t = sp['thermo']
    low, mid, high = t['temperature-ranges']
    head = f"{sp['name']:<24}{elements:<20}G{low:10.3f}{high:10.3f}{mid:8.3f}      1"
    lo, hi = t['data']
    a = hi + lo
    rows = [''.join(f'{x:15.8E}' for x in a[k:k+5]) for k in (0, 5, 10)]
    return head + '\n' + ''.join(f'{line:<79}{i}\n' for i, line in enumerate(rows, 2))


def check_chemkin(tmp):
    thermo = 'THERMO ALL\n 200 1000 5000\n' + ''.join(map(nasa_record, species())) + 'END\n'
    therm = tmp / 'therm.dat'
    therm.write_text(thermo)
    inp = tmp / 'gas.inp'
    prefix = 'ELEMENTS C H O N END\nSPECIES ' + ' '.join(FORMULA) + ' END\n'
    steps = '''CO + 0.5 O2 + M => CO2 + M  1.2D+12 0 2
H2O/6/ CO/1.5/
CH4+2O2(+M)=CO2+2H2O(+M) 1e17 1 4
LOW /2e23 -1 6/
TROE /0.5 100 1000 5000/
CH4 + 2 O2 <=> CO2 + 2 H2O 3e17 0 2
END
'''
    for unit, factor in [('CAL/MOLE', 4.184), ('KCAL/MOLE', 4184), ('JOULES/MOLE', 1),
                         ('KJOULES/MOLE', 1000), ('KELVINS', 8.314462618)]:
        for quantity, scale in [('MOLES', 1e-3), ('MOLECULES', 6.02214076e20)]:
            external = quantity == 'MOLES'
            inp.write_text(prefix + ('' if external else thermo)
                           + f'REACTIONS {unit} {quantity}\n' + steps)
            db = therm if external else None
            raw, reactions, units = gen.read_chemkin(inp, db)
            water = gen.species(raw[3])
            assert water['mid'] == 1103 and water['hi'][0] == 5 and water['lo'][0] == 4
            assert math.isclose(water['mass'], 18.01528)
            a, b, c = [gen.reaction(r, list(FORMULA), units) for r in reactions]
            assert a['third'] and not a['reversible'] and a['eff'][3:5] == [6, 1.5]
            assert b['falloff'] == 2 and b['troe'] == [0.5, 100, 1000, 5000]
            assert b['reversible'] and c['reversible']
            np.testing.assert_allclose([a['high'][0], b['high'][0], b['low'][0], b['low'][2]],
                                       [1.2e12*scale**1.5, 1e17*scale**2, 2e23*scale**3,
                                        6*factor/8.314462618])
    subprocess.run([sys.executable, '-S', ROOT/'tools/mech_gen.py', inp, '-o', tmp/'ck.cuh',
                    '--inflow-mass', '--inflow', 'CH4:1,N2:3'], check=True)
    assert 'DEFAULT_INFLOW_Y[NS] = {0.25,' in (tmp/'ck.cuh').read_text()


def build(tmp):
    # Two global oxidation steps exercise falloff, fractional stoichiometry
    # and third bodies. These synthetic rates are only for regression testing.
    mechanisms = [
        {'equation': 'CH4 + 2 O2 (+M) <=> CO2 + 2 H2O (+M)', 'type': 'falloff',
         'reversible': False, 'high-P-rate-constant': dict(A=1e17, b=0, Ea='1 kcal/mol'),
         'low-P-rate-constant': dict(A=1e23, b=0, Ea=1000),
         'Troe': dict(A=0.5, T3=100, T1=2000), 'efficiencies': {'H2O': 6}},
        {'equation': 'CH4 + 1.5 O2 + M => CO + 2 H2O + M', 'type': 'three-body',
         'rate-constant': dict(A=1e18, b=0, Ea=0)}]
    source = tmp / 'gas.yaml'
    source.write_text(yaml.safe_dump(dict(species=list(species()), reactions=mechanisms,
                                          units={'quantity': 'mol', 'length': 'cm',
                                                 'activation-energy': 'cal/mol'})))
    raw, steps, units = gen.read_yaml(source)
    rx = gen.reaction(steps[0], list(FORMULA), units)
    assert rx['falloff'] == 2 and not rx['reversible'] and rx['eff'][3] == 6
    np.testing.assert_allclose(rx['high'], [1e11, 0, 4184/8.314462618])
    np.testing.assert_allclose(rx['low'], [1e14, 0, 4184/8.314462618])
    assert gen.reaction({k: v for k, v in steps[0].items() if k != 'Troe'},
                        list(FORMULA), units)['falloff'] == 1
    assert gen.species(raw[2])['dof'] == 2.5
    assert gen.species(raw[0])['modes'][0][1] == 3
    unknown = dict(raw[0], name='fuel')
    assert gen.species(unknown)['modes'] == []
    unknown['vibrational-temperatures'] = [1234]
    assert gen.species(unknown)['modes'] == [(1234, 1)]
    assert gen.activation(8.314462618, {'quantity': 'mol'}) == 1
    assert gen.arrhenius(dict(A='1e9 cm^3/mol/s', Ea=8314.462618), 2, {}) == (1e6, 0, 1)
    for f in ROOT.iterdir():
        if f.suffix in ('.hpp', '.cuh', '.cpp', '.cu') or f.name in ('Makefile', 'tools'):
            (tmp/f.name).symlink_to(f)
    header = tmp / 'gas.cuh'
    subprocess.run(['make', 'mech', 'INPUT=gas.yaml', f'MECH={header}',
                    f'MECH_ARGS=--name methane --inflow {MIX}'], cwd=tmp, check=True)
    # Check the analytical concentration Jacobian independently of the time step.
    subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-I.', '-x', 'c++', '-',
                    '-o', 'rates'], cwd=tmp, check=True, text=True, input=r'''
#include "gas.cuh"
#include "chem_step_v4.cuh"
#include <cassert>
using namespace odw2d;
int main() {
    auto mp = build_custom_mech();
    assert(mp.sp[3].T_mid == 1103 && !mp.rx[0].reversible && mp.rx[0].troe[3] == 0);
    for (auto rx : mp.rx) {
        float c[NS], g[NS]{}, J[NS][NS]{}, d[NS]{};
        for (int i = 0; i < NS; ++i) c[i] = 0.001f;
        rx.reversible = true;
        g[2] = -2.f;
        accumulate_reaction(rx, 1600, c, g, -5, d, J);
        for (int i = 0; i < NS; ++i) {
            float a[NS]{}, b[NS]{}, scratch[NS][NS]{};
            const float h = 1.e-5f;
            c[i] += h;
            accumulate_reaction(rx, 1600, c, g, -5, a, scratch);
            c[i] -= 2*h;
            accumulate_reaction(rx, 1600, c, g, -5, b, scratch);
            c[i] += h;
            for (int j = 0; j < NS; ++j)
                assert(fabs((a[j]-b[j])/(2*h) - J[j][i]) < 0.002*(1+fabs(J[j][i])));
        }
    }
}''')
    subprocess.run([tmp/'rates'], cwd=tmp, check=True)
    subprocess.run(['make', '-j2', 'all', f'MECH={header}'], cwd=tmp, check=True)
    return np.array([gen.species(s)['mass'] for s in raw])


def check_run(tmp, binary, mass):
    dim = int(binary[3])
    grid = ['--dx', '0.0001'] if dim == 2 else '--nx 32 --ny 12 --nz 2'.split()
    args = [tmp/binary, *grid, '--max_steps', '6', '--T1', '1600', '--theta', '0',
            '--out', binary, '--out_fmt', 'both']
    y = mass * [1, 2, 0, 0, 0, 7.52]
    if binary.endswith('cpu'):
        y[-1] *= 0.8
        args += ['--inflow_Y', ','.join(map(str, y))]
    y /= y.sum()
    subprocess.run(args, cwd=tmp, check=True, env=dict(os.environ, OMP_NUM_THREADS='2'))
    path, = tmp.glob(binary+'*.vtk')
    reader = vtk.vtkDataSetReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    mesh = reader.GetOutput()
    data = mesh.GetPointData() if dim == 2 else mesh.GetCellData()
    fields = {data.GetArrayName(i): vtk_to_numpy(data.GetArray(i))
              for i in range(data.GetNumberOfArrays())}
    assert all(np.isfinite(a).all() for a in fields.values())
    Y = np.array([fields['Y_'+s] for s in FORMULA])
    assert Y.min() >= 0 and fields['rho'].min() > 0
    np.testing.assert_allclose(Y.sum(axis=0), 1, atol=2e-6)
    # Uniform slip flow has an undisturbed interior after six steps. Check
    # absolute mass density and elemental inventories, independently of sum(Y).
    rho = 101325 / (gen.RU * 1600 * sum(y/mass))
    np.testing.assert_allclose(np.median(fields['rho']), rho, rtol=2e-5)
    for element in 'CHON':
        atoms = np.array([c.get(element, 0) for c in FORMULA.values()])
        np.testing.assert_allclose((atoms/mass) @ Y, (atoms/mass) @ y, rtol=2e-5)
    released = (HEAT/mass) @ (y[:, None] - Y)
    assert np.median(released) > 1 and np.median(fields['T']) > 1601
    with path.with_suffix('.dat').open() as dat:
        next(dat)
        columns = next(dat)
        assert all(f'"Y_{s}"' in columns for s in FORMULA)
    if dim == 2:
        with next(tmp.glob(binary+'*.csv')).open() as probes:
            row = next(csv.DictReader(probes))
            assert all(math.isfinite(float(row['Y_'+s+'_1'])) for s in FORMULA)
    print(f'{binary} mass and heat release verified ({np.median(released):.2f} kJ/kg)')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        check_chemkin(tmp)
        mass = build(tmp)
        for binary in ('odw2d_gpu', 'odw2d_cpu', 'odw3d_gpu', 'odw3d_cpu'):
            check_run(tmp, binary, mass)
    print('Mechanism checks passed')
