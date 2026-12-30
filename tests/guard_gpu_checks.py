"""Check CUDA allocation boundaries, ownership and sensitivity to initial contents."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from chem_budget_gpu_checks import GRID, STRESS
from restart_checks import BIN_DIR, ROOT

RESULT = re.compile(r'cuda_guards allocated=(\d+) checked=(\d+) live=(\d+) damaged=(\d+) fill=(\d+) '
                    r'streams=(-?\d+) graphs=(-?\d+) executables=(-?\d+)')
COMMON = '--mode neq --chem 1 --chem_preview_dt 5e-8 --perf_json perf.json '
FLOW = ('--T1 1800 --Tv1 1200 --Ma1 1.2 --theta 0 --out_fmt none --snap 0 --cfl_preview 1 '
        '--init_box x=0.0018:0.0022,T=2300,Tv=700,Mach=0,p=88000,phi=0.5 '
        '--init_box x=0.0048:0.006,T=300,Tv=300 '
        '--init_box x=0.0054:0.006,T=300,Tv=300,Y_O2=23,Y_N2=77 --diff 1 --mesh_quality 1 '
        '--point_csv points.csv --point_rates 1 --rate_pairs 1 --history_csv history.csv '
        '--history_species 1 --heat_csv heat.csv --heat_reactions 1 '
        '--check_conservation 1 --restart_save state.odwrst ')
OVERSET = '--overset 1 --ov_dx 8e-5 --ov_alpha 0 '


def exercise(tmp, dim, args, fill, *, self_test=False, fault='', error=None):
    exe = BIN_DIR/f'guard{dim}d_gpu'
    if '--inflow_csv inlet.csv' in args:
        (tmp/'inlet.csv').write_bytes((ROOT/'examples/species_inlet_gpu.csv').read_bytes())
    proc = subprocess.run([exe, *args.split()], cwd=tmp, capture_output=True, text=True,
                          env=dict(os.environ, ODW_TEST_FILL=str(fill), ODW_TEST_FAULT=str(fault)), timeout=120)
    diagnostic = (dim, args, fault, proc.returncode, proc.stdout[-600:], proc.stderr[-1200:])
    match = RESULT.search(proc.stderr)
    assert match, diagnostic
    count, checked, live, damaged, pattern, streams, graphs, executables = map(int, match.groups())
    assert count == checked and not live and pattern == fill, diagnostic
    assert streams == graphs == executables == 0, diagnostic
    if isinstance(fault, int):
        assert count == fault-1, diagnostic
    else:
        assert count > 0, diagnostic
    if self_test:
        assert proc.returncode == 91 and damaged == 2, diagnostic
        assert 'prefix changed' in proc.stderr and 'suffix changed' in proc.stderr, diagnostic
        return
    if error:
        assert proc.returncode == 1 and not damaged and error in proc.stderr, diagnostic
        assert not (tmp/'perf.json').exists() and not (tmp/'state.odwrst').exists(), diagnostic
        return
    assert not proc.returncode and not damaged, diagnostic
    perf = json.loads((tmp/'perf.json').read_text())
    assert perf['steps'] == (0 if '--init_only' in args else 1), diagnostic
    keys = ('n_cells', 'chem_forced', 'chem_preview', 'final_step', 'final_time', 'mesh_quality',
            'snapshot_transfers', 'cfl_preview')
    metrics = {k: perf.get(k) for k in keys}
    assert metrics['chem_preview'] and metrics['final_step'] == perf['steps']
    if '--cfl_preview 1' in args:
        assert len(metrics['cfl_preview']) == (2 if '--overset 1' in args else 1)
    names = ['rates.csv'] if not dim else ['points.csv', 'history.csv', 'heat.csv', 'state.odwrst']
    if '--heat_field 1' in args:
        vtk = sorted(tmp.glob('*.vtk'))
        dat = sorted(tmp.glob('*.dat'))
        assert len(vtk) == (2 if '--overset 1' in args else 1)
        assert len(dat) == int('--out_fmt both' in args)
        names.extend(path.name for path in vtk+dat)
    if '--surface_csv' in args:
        names.append('surface.csv')
    outputs = {name: (tmp/name).read_bytes() for name in names}
    assert all(outputs.values()), diagnostic
    return count, metrics, outputs


def compare(dim, label, args):
    results = []
    for fill in (0, 255):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            if not dim:
                (folder/'samples.csv').write_bytes((ROOT/'examples/rates_gpu.csv').read_bytes())
            results.append(exercise(folder, dim, COMMON+args, fill))
    before, after = results
    assert before[0] == after[0] and before[1] == after[1], (label, before[:2], after[:2])
    assert before[2].keys() == after[2].keys()
    for name in before[2]:
        assert before[2][name] == after[2][name], (dim, label, name, 'depends on initial buffer contents')
    print(f'guard{dim}d_gpu {label}: {before[0]} allocations per run, both fills agree', flush=True)
    return before[0]


def failure_paths(dim, advance):
    common = GRID[dim]+COMMON+('--out_fmt none --snap 0 ' if dim else '')
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        if advance:
            args = common+STRESS+'--mode eq --tend 5e-8 --max_steps 1 --chem_max_substeps 1 --chem_strict 1 '
            if dim:
                args += '--theta 0 --Ma1 0 --dt_max 5e-8 --restart_save state.odwrst '
            exercise(folder, dim, args, 0, error='exceeded --chem_max_substeps 1')
            return
        init = common+'--init_only 1 '
        output = '--restart_save missing/state' if dim else '--out missing/row.csv'
        exercise(folder, dim, init+output, 0, error='cannot create restart' if dim else 'cannot stage output')
        if dim:
            exercise(folder, dim, common+'--max_steps 1 --tend 1e-8 --dt_max 1e-10 ', 0,
                     fault='graph', error='injected graph instantiation failure')


def allocation_failures(dim, args, count, exhaustive):
    # Also exercise the first and last allocations, where partial ownership differs.
    indices = range(1, count+1) if exhaustive else sorted({1, (count+1)//2, count})
    for index in indices:
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            if not dim:
                (folder/'samples.csv').write_bytes((ROOT/'examples/rates_gpu.csv').read_bytes())
            exercise(folder, dim, COMMON+args, 0, fault=index, error='injected allocation failure')
    print(f'guard{dim}d_gpu tested {len(indices)} allocation failures', flush=True)


def check(advance, exhaustive):
    with tempfile.TemporaryDirectory() as work:
        exercise(Path(work), 0, '--test-guards', 0, self_test=True)
    for dim in (0, 2, 3):
        failure_paths(dim, advance)
        if not dim:
            args = '--mode eq --conditions_csv samples.csv --rates 1 --rate_pairs 1 --out rates.csv --dt 1e-12 '
        else:
            z = ',0.0001' if dim == 3 else ''
            grid = '--dx 1e-4 ' if dim == 2 else '--nx 30 --ny 15 --nz 2 --ov_nz 2 --periodic_z 1 '
            args = (FLOW + grid + OVERSET + '--turb 2 --inflow_csv inlet.csv '
                    f'--point_probe core:0.002,0.0008{z} --point_probe outer:0.0051,0.0015{z} ')
        if advance:
            step = '--max_steps 1 --tend 1e-8 '+('--dt_max 1e-10 ' if dim else '')
            if dim:
                step += '--out_fmt both --out frame --heat_field 1 '
            compare(dim, 'one update', args+step)
            continue
        init = args+'--init_only 1'
        count = compare(dim, 'initialization', init)
        allocation_failures(dim, init, count, exhaustive)
        if dim:
            grid = ('--dx 1e-4 --noslip 1 --wall_T 400 --wedge_x 0.002 ' if dim == 2 else
                    '--nx 10 --ny 5 --nz 2 --mesh_type tet --bc wall:noslip_wall:tw=400 '
                    '--plane_probe cut:x=0.0025 --wall_forces 1 ')
            args = (FLOW+grid+f'--point_probe edge:0.00205,0.00005{z} --surface_csv surface.csv '
                    '--heat_field 1 --out_fmt vtk --out preview ')
            init = args+'--init_only 1'
            count = compare(dim, 'wall sampling', init)
            if exhaustive:
                allocation_failures(dim, init, count, True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--advance', action='store_true', help='one tiny source/flow step per run')
    group.add_argument('--all-allocations', action='store_true', help='inject a failure at each allocation in turn')
    options = parser.parse_args()
    check(options.advance, options.all_allocations)
