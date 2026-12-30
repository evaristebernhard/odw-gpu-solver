"""Run after make all. Compare full binary state, including the shortened-step history."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from v02_industrial_flow_checks import duct, ROOT, H, W, L


def run(tmp, exe, args, fail=False):
    cmd = [ROOT/exe, *args.split(), '--out', 'result']
    p = subprocess.run(cmd, cwd=tmp, env=dict(os.environ, OMP_NUM_THREADS='2'),
                       capture_output=True, text=True)
    if fail:
        assert p.returncode > 0 and p.stderr.strip(), (cmd, p)
        return p.stderr
    assert p.returncode == 0, (cmd, p)
    return p.stdout


def fields(line):
    return {k: float(v) for k, v in re.findall(r'(\w+)=([-+0-9.eE]+)(?=\s|$)', line)}


def row(log, prefix):
    line, = [ln for ln in log.splitlines() if ln.startswith(prefix)]
    values = fields(line)
    assert values and all(map(math.isfinite, values.values())), line
    return values


def restart(tmp, exe, grid, n):
    base = grid + ' --snap 0 --turb 2 --noslip 1 --pasr 1 --check_conservation 1'
    end = ' --tend 5.55e-7'
    report = run(tmp, exe, base + end + ' --dry_run 1 --restart_save full')
    assert not list(tmp.glob('result*')) and not (tmp/'full').exists()
    dry = row(report, 'dry_run ')
    assert dry['n_cells'] == n and dry['est_mem_mb'] > 0
    if exe.endswith('gpu'):
        assert dry['vram_total_mb'] >= dry['vram_free_mb'] > 0

    start = run(tmp, exe, base + ' --tend 2.31e-7 --restart_save mid')
    resume = run(tmp, exe, base + end + ' --restart_load mid --restart_save split')
    assert row(start, 'conservation=final') == row(resume, 'conservation=initial')
    full = run(tmp, exe, base + end + ' --restart_save full --perf_json perf.json')
    assert row(full, 'conservation=final') == row(resume, 'conservation=final')
    assert (tmp/'full').read_bytes() == (tmp/'split').read_bytes(), exe
    info = json.loads((tmp/'perf.json').read_text())
    assert info['binary'] == exe and info['n_cells'] == n and info['final_time'] == 5.55e-7
    for key in ('steps', 'ms_per_step', 'wall_s', 'mcups', 'est_mem_mb'):
        assert math.isfinite(info[key]) and info[key] > 0
    np.testing.assert_allclose(info['est_mem_mb'], dry['est_mem_mb'])
    np.testing.assert_allclose(info['mcups'], n * info['steps']/info['wall_s']/1e6)
    if exe.endswith('gpu'):
        assert info['gpu_name'] and info['vram_total_mb'] > 0

    data = (tmp/'mid').read_bytes()
    for broken in (data[:-1], data + b'x', b'!' + data[1:],
                   data[:100] + bytes([data[100] ^ 1]) + data[101:]):
        (tmp/'bad').write_bytes(broken)
        run(tmp, exe, base + end + ' --restart_load bad', True)
    run(tmp, exe, base + end + ' --restart_load missing', True)
    for mismatch in ('--mode eq', '--turb 0', '--dx 2e-4' if '2d' in exe else '--ny 11'):
        run(tmp, exe, base + end + ' --restart_load mid ' + mismatch, True)
    for flag in ('--dry_run', '--check_conservation'):
        run(tmp, exe, grid + ' ' + flag + ' 2', True)
    error = run(tmp, exe, grid + ' --T1 1e308 --max_steps 1', True)
    assert re.search(r'cell=\d+ step=0 time=0', error), error
    if '2d' in exe:
        # A local step is clipped just before the global CFL refresh.
        lts = grid + ' --turb 2 --lts 1'
        run(tmp, exe, lts + ' --tend 1.87966e-7 --restart_save mid')
        run(tmp, exe, lts + end + ' --restart_load mid --restart_save split')
        run(tmp, exe, lts + end + ' --restart_save full')
        assert (tmp/'full').read_bytes() == (tmp/'split').read_bytes()
    else:
        run(tmp, exe, base + end + ' --restart_load mid --nx 10 --ny 20', True)
    print(exe, 'restart rel_err=0, rejection, preflight, JSON passed', flush=True)


def probes(tmp, exe):
    base = ('--mesh_type gmsh --mesh_file duct.msh --chem 0 --snap 0 --theta 0 '
            '--Ma1 0.3 --bc inlet:total_inlet:pt=110000,tt=300 '
            '--bc outlet:pressure_outlet:p=101325 --check_conservation 1 --wall_forces 1 '
            '--tend 1e-5 --plane_probe throat:x=0.002 --plane_probe mid:y=0.00037 '
            '--plane_probe span:z=0.00025')
    log = run(tmp, exe, base + ' --bc wall:noslip_wall')
    forces = row(log, 'wall_forces patch=wall ')
    np.testing.assert_allclose(forces['area'], 2*L*W)
    assert forces['Fvx'] > 0
    np.testing.assert_allclose([forces['Fvy'], forces['Fvz']], 0, atol=1e-16)
    assert 'boundary_mass_imbalance_pct' in row(log, 'boundary_mass_imbalance_pct=')
    values = [forces['Fvx']]
    for name, area in [('throat', H*W), ('mid', L*W), ('span', L*H)]:
        p = row(log, 'plane_probe='+name+' ')
        np.testing.assert_allclose(p['area'], area)
        assert p['pt_avg'] > p['p_avg'] > 0 and 0 < p['Ma_avg'] < 1
        assert 0 < p['U_unif'] <= 1
        values.extend(p[k] for k in ('p_avg', 'pt_avg', 'Ma_avg', 'U_unif'))
        if name == 'throat':
            assert p['mdot'] > 0
            values.append(p['mdot'])
    slip = row(run(tmp, exe, base + ' --bc wall:slip_wall'), 'wall_forces patch=wall ')
    assert slip['Fvx'] == slip['Fvy'] == slip['Fvz'] == 0
    # An unpaired built-in wall has nonzero pressure load of known sign.
    box = run(tmp, exe, '--nx 4 --ny 3 --nz 2 --Ma1 0 --wall_forces 1 --max_steps 1')
    load = row(box, 'wall_forces patch=wall ')
    np.testing.assert_allclose(load['Fy'], -101325*load['area'], rtol=1e-6)
    for bad in ('x=1', ':x=1', 'a:q=1', 'a:xx=0', 'a:z=nan', 'a:y=1junk', 'a:y='):
        run(tmp, exe, '--plane_probe ' + bad + ' --dry_run 1', True)
    run(tmp, exe, base + ' --dry_run 1 --bc unknown:slip_wall', True)
    return values


if __name__ == '__main__':
    results = []
    for backend in ('cpu', 'gpu'):
        for dim, grid, count in ((2, '--dx 1e-4', 1800), (3, '--nx 20 --ny 10 --nz 2', 400)):
            with tempfile.TemporaryDirectory() as path:
                tmp = Path(path)
                exe = f'odw{dim}d_{backend}'
                restart(tmp, exe, grid, count)
                if dim == 3:
                    (tmp/'duct.msh').write_text(duct())
                    results.append(probes(tmp, exe))
                elif backend == 'gpu':
                    assert 'VRAM' in run(tmp, exe, '--dx 2e-7 --dry_run 1', True)
    np.testing.assert_allclose(*results, rtol=2e-4)
    print('v0.3 reliability, forces and plane probes passed')
