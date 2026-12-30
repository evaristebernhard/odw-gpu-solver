"""Independent constant-volume reference for the built-in single-temperature kinetics.

Cantera computes production rates from the exported NASA7 mechanism. For the
energy equation, use ODW's translation/rotation + harmonic oscillator model,
not Cantera's NASA7 heat capacities. This isolates the source term integrator.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cantera as ct
import numpy as np
from scipy.integrate import solve_ivp
import yaml

ROOT = Path(__file__).resolve().parents[1]
REACTOR = Path(os.environ.get('ODW_BIN_DIR', ROOT)).resolve() / 'odw0d_cpu'
RISE = 400.


def reference(mechanism, T0, P0, phi, end):
    gas = ct.Solution(str(mechanism))
    assert (gas.n_species, gas.n_reactions) == (9, 19)
    species = yaml.safe_load(mechanism.read_text())['species']
    assert gas.species_names == [s['name'] for s in species]
    mw = gas.molecular_weights
    r = ct.gas_constant / mw
    atoms = np.array([sum(s['composition'].values()) for s in species])
    cv_tr = r * np.where(atoms == 1, 1.5, np.where(atoms == 2, 2.5, 3.))
    modes = [(i, theta, g) for i, s in enumerate(species) for theta, g in
             zip(s['vibrational-temperatures'], s['vibrational-degeneracies'])]
    ids = np.array([i for i, _, _ in modes])
    theta = np.array([t for _, t, _ in modes])
    scale = np.array([g for _, _, g in modes]) * r[ids] * theta

    def caloric(T):
        x = theta / T
        f = 1. / np.expm1(x)
        ev = scale * f
        cv = ev * x * (1. + f) / T
        return (cv_tr * T + np.bincount(ids, ev, minlength=len(mw)),
                cv_tr + np.bincount(ids, cv, minlength=len(mw)))

    gas.TP = 298.15, ct.one_atm
    offset = gas.partial_molar_int_energies / mw - caloric(298.15)[0]
    gas.TPX = T0, P0, {'H2': 2 * phi, 'O2': 1., 'N2': 3.76}
    rho = gas.density
    initial = np.r_[gas.Y, gas.T]

    def rhs(_, state):
        y, T = state[:-1], state[-1]
        gas.TDY = T, rho, y
        dy = gas.net_production_rates * mw / rho
        sensible, cv = caloric(T)
        return np.r_[dy, -np.dot(offset + sensible, dy) / np.dot(cv, y)]

    def crossing(_, state):
        return state[-1] - T0 - RISE

    crossing.direction = 1
    result = solve_ivp(rhs, (0., end), initial, method='BDF', rtol=1e-9, atol=1e-15,
                       events=crossing, dense_output=True)
    assert result.success and len(result.t_events[0]), result.message
    return gas.species_names, result, float(result.t_events[0][0])


def simulate(tmp, T, P, phi, end, dt):
    cmd = [REACTOR, '--mode', 'eq', '--T1', str(T), '--p1', str(P), '--phi', str(phi),
           '--dt', str(dt), '--tend', str(end), '--ignition_dT', str(RISE), '--sample_every', '10',
           '--out', 'trace.csv']
    log = subprocess.check_output(cmd, cwd=tmp, text=True)
    delay = float(re.search(r'ignition_s=(\S+)', log)[1])
    with (tmp / 'trace.csv').open(newline='') as f:
        trace = list(csv.DictReader(f))
    return trace, delay


def compare(tmp, mech, T, P, phi, end, dt):
    names, ref, delay = reference(mech, T, P, phi, end)
    rows = []
    for h in (dt * 8, dt * 2, dt):
        trace, ignition = simulate(tmp, T, P, phi, end, h)
        times = np.array([float(r['time_s']) for r in trace])
        expected = ref.sol(times)
        observed = np.array([[float(r['Y_' + name]) for name in names] + [float(r['T_K'])]
                             for r in trace]).T
        diff = np.abs(observed - expected)
        rows.append(dict(dt_s=h, ignition_s=ignition, ignition_rel_err=abs(ignition / delay - 1),
                         max_T_err_K=float(diff[-1].max()), final_T_err_K=float(diff[-1, -1]),
                         max_Y_err=float(diff[:-1].max()), final_Y_err=float(diff[:-1, -1].max())))
        print(f"T0={T:g} P0={P:g} phi={phi:g} ref={delay:.9g} s", rows[-1], flush=True)
    fine = rows[-1]
    assert fine['ignition_rel_err'] < 5e-4 and fine['final_T_err_K'] < 1
    assert fine['max_T_err_K'] < 8 and fine['max_Y_err'] < 1e-3
    for k in ('ignition_rel_err', 'max_T_err_K', 'max_Y_err'):
        assert fine[k] < rows[0][k] / 3, (k, rows)
    return dict(T1_K=T, p1_Pa=P, phi=phi, tend_s=end, reference_ignition_s=delay,
                reference_final_T_K=float(ref.y[-1, -1]), runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='optional JSON results')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        mech = tmp / 'h2.yaml'
        subprocess.run([REACTOR, '--export_yaml', mech], check=True)
        cases = [compare(tmp, mech, *case) for case in
                 [(1500., 101325., 1., 25e-6, 2.5e-10), (1800., 202650., .7, 8e-6, 1e-10)]]
    if args.report:
        args.report.write_text(json.dumps(dict(cantera=ct.__version__, ignition_dT_K=RISE,
                                                cases=cases), indent=2, allow_nan=False) + '\n')
    print('Cantera rates + independent BDF integration passed')


if __name__ == '__main__':
    main()
