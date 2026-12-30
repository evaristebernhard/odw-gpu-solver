"""Static progress pairs for a generated mechanism with non-elementary reactions."""
from pathlib import Path
import subprocess
import sys
import tempfile

import cantera as ct
import numpy as np
import yaml

from reactor_gpu_checks import BIN, read
from chem_preview_gpu_checks import proposed, preview
from restart_checks import ROOT, run


def check(tmp):
    # Reuse the local thermochemistry and input states. These four reactions
    # only exercise the generated CUDA path and are not a physical mechanism.
    run(tmp, BIN, '--export_yaml builtin.yaml')
    mech = yaml.safe_load((tmp/'builtin.yaml').read_text())
    reactions = mech['reactions']
    mech['reactions'] = [
        reactions[1], reactions[5],
        {'equation': 'H2 + 0.5 O2 => H2O', 'rate-constant': dict(A=1.e7, b=.5, Ea=1400)},
        {'equation': 'H2O2 (+M) <=> 2 OH (+M)', 'type': 'falloff',
         'high-P-rate-constant': dict(A=1.e8, b=.1, Ea=1100),
         'low-P-rate-constant': dict(A=1.e11, b=-.1, Ea=1100),
         'Troe': dict(A=.45, T3=200, T1=1500, T2=5000), 'efficiencies': {'H2O': 6, 'H2': 2}}]
    path = tmp/'synthetic.yaml'
    path.write_text(yaml.safe_dump(mech, sort_keys=False))
    gas = ct.Solution(str(path))
    assert gas.n_reactions == 4 and not gas.reaction(2).reversible
    dest = tmp/'custom'
    subprocess.run(['make', '-j1', f'PYTHON={sys.executable}', f'BUILD_DIR={dest}',
                    f'MECH={path}', 'MECH_ARGS=', BIN], cwd=ROOT, check=True)
    (tmp/'samples.csv').write_bytes((ROOT/'examples/rates_gpu.csv').read_bytes())
    args = '--conditions_csv samples.csv --mode eq --rates 1 --init_only 1 --out rates.csv'
    run(tmp, dest/BIN, args)
    plain = read(tmp/'rates.csv')
    run(tmp, dest/BIN, args+' --rate_pairs 1')
    paired = read(tmp/'rates.csv')
    assert len(plain) == len(paired) == 4
    result, = preview(tmp, dest/BIN, '--conditions_csv samples.csv --mode eq --out preview.csv --chem_preview_dt 1e-8')
    expected = [proposed(r, gas.species_names, gas.molecular_weights, gas.n_species) for r in plain]
    dt, name = min(expected)
    assert result['species'] == name and result['cell'] == expected.index((dt, name))
    np.testing.assert_allclose(result['min_substep_s'], dt, rtol=3.e-6)
    for old, row in zip(plain, paired):
        assert len(row) == len(old)+2*gas.n_reactions and all(row[k] == v for k, v in old.items())
        gas.TPY = float(row['T_K']), float(row['p_Pa']), [float(row['Y_'+s]) for s in gas.species_names]

        def rates(prefix):
            return np.array([float(row[f'{prefix}_{i+1}_kmol_m3_s']) for i in range(gas.n_reactions)])

        fwd, rev = rates('rop_fwd'), rates('rop_rev')
        assert rev[2] == 0 and min(fwd) > 0 and min(rev[[0, 1, 3]]) > 0
        np.testing.assert_allclose(fwd, gas.forward_rates_of_progress, rtol=5.e-5)
        np.testing.assert_allclose(rev, gas.reverse_rates_of_progress, rtol=5.e-5)
        assert np.all(abs(rates('rop')-(fwd-rev)) <= 2.e-14*(fwd+rev))
    (tmp/'samples.csv').write_text('id,p_Pa,T_K,X_O2,X_N2,X_H2\nblend,101325,1200,1,3.76,2\n')
    run(tmp, dest/BIN, args+' --species_columns named')
    blend, = read(tmp/'rates.csv')
    gas.TPX = 1200., 101325., {'H2': 2., 'O2': 1., 'N2': 3.76}
    np.testing.assert_allclose([float(blend['Y0_'+s]) for s in gas.species_names], gas.Y, rtol=2.e-8)
    np.testing.assert_allclose(float(blend['rho_kg_m3']), gas.density, rtol=2.e-8)
    run(tmp, dest/BIN, args+' --species_columns named --inflow_Y 1,0,0,0,0,0,0,0,0', 'replace --inflow_Y')
    fixed = '--inflow_mix X_N2=3.76,X_H2=2,X_O2=1 --T1 1200 --init_only 1 --out fixed.csv'
    run(tmp, dest/BIN, fixed)
    one, = read(tmp/'fixed.csv')
    np.testing.assert_allclose([float(one['Y0_'+s]) for s in gas.species_names], gas.Y, rtol=2.e-8)
    run(tmp, dest/BIN, fixed+' --inflow_Y 1,0,0,0,0,0,0,0,0', 'replaces --inflow_Y')
    print(BIN, 'generated reaction pairs and named mole conversion passed', flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))
