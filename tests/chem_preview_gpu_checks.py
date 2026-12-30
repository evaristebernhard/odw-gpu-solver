"""Static CUDA substep previews. Never advance the reactor or flow state."""
import json
import math
from pathlib import Path
import re
import tempfile

from chem_budget_gpu_checks import GRID, STRESS
from mesh_quality_checks import write_plot3d
from reactor_gpu_checks import BIN, read
from restart_checks import ROOT, run

PREVIEW = '--chem_preview_dt 5e-8 '
INIT = '--init_only 1 --perf_json perf.json '
FLOW = '--out_fmt none --snap 0 --theta 0 --Ma1 0 '
SPECIES = ['H2', 'H', 'O2', 'O', 'OH', 'H2O', 'HO2', 'H2O2', 'N2']
WEIGHTS = [2.01588, 1.00794, 31.9988, 15.9994, 17.00734, 18.01528, 33.00674, 34.01468, 28.0134]


def proposed(row, names=SPECIES, weights=WEIGHTS, active=8):
    # Reconstruct the integrator's concentration limiter from the recorded
    # rates, independently of the preview kernel and its block reduction.
    c = [float(row['rho_kg_m3'])*float(row['Y_'+s])/w for s, w in zip(names, weights)]
    source = [float(row['omega_'+s+'_kmol_m3_s']) for s in names]
    total = sum(c)
    estimates = [-(y+1.e-15)/d if d < -1.e-15 else max(total-y, 1.e-5)/max(d, 1.e-15)
                 for y, d in zip(c[:active], source)]
    i = estimates.index(min(estimates))
    return .25*estimates[i], names[i]


def preview(tmp, exe, args):
    log = run(tmp, exe, INIT+args)
    result = json.loads((tmp/'perf.json').read_text())
    assert result['steps'] == result['chem_forced'] == 0
    rows = result['chem_preview']
    assert [json.loads(line.split('=', 1)[1]) for line in log.splitlines()
            if line.startswith('chem_preview=')] == rows
    return rows


def preflight(tmp, exe, dim):
    prefix = GRID[dim]+(FLOW if dim else '')+'--mode eq --chem 1 --dry_run 1 --perf_json dry.json '
    sizes = []
    for option in ('', PREVIEW):
        log = run(tmp, exe, prefix+option)
        assert 'chem_preview=' not in log and not (tmp/'dry.json').exists()
        sizes.append(int(re.search(r'est_mem_bytes=(\d+)', log)[1]))
    assert 0 < sizes[1]-sizes[0] <= 8192
    for extra in ('0', '-1', '1e-18', 'nan', 'inf', '5e-8junk', 'bad', '1e400'):
        run(tmp, exe, prefix+'--chem_preview_dt '+extra, '--chem_preview_dt')
    for extra in ('--chem 0', '--mode neq --vt_only 1'):
        run(tmp, exe, prefix+PREVIEW+extra, 'requires enabled reactions')
    cold, = preview(tmp, exe, GRID[dim]+(FLOW if dim else '')+PREVIEW+'--T1 300 --mode eq')
    assert cold['cold_cells'] == cold['active_cells'] > 0 and cold['split_cells'] == 0
    assert 'min_substep_s' not in cold and 'cell' not in cold and 'species' not in cold


def reactors(tmp):
    source = (ROOT/'examples/rates_gpu.csv').read_text().splitlines()
    # More rows than one warp and one block, identical minima in many blocks.
    rows = [s.replace('sample_', f'r{i}_') for i in range(129) for s in source[1:]]
    (tmp/'samples.csv').write_text('\n'.join([source[0], *rows])+'\n')
    args = '--mode eq --conditions_csv samples.csv --rates 1 --out rates.csv '
    run(tmp, BIN, INIT+args)
    original = (tmp/'rates.csv').read_bytes()
    assert 'chem_preview' not in json.loads((tmp/'perf.json').read_text())
    q, = preview(tmp, BIN, args+PREVIEW)
    assert (tmp/'rates.csv').read_bytes() == original
    estimates = [proposed(r) for r in read(tmp/'rates.csv')]
    dt, species = min(estimates)
    assert q['active_cells'] == len(rows) and q['grid'] == 'reactor'
    assert q['cell'] == estimates.index((dt, species)) == 3 and q['reactor_id'] == 'r0_4'
    assert q['species'] == species and math.isclose(q['min_substep_s'], dt, rel_tol=2.e-6)
    assert q['split_cells'] == sum(x < 5.e-8-1.e-18 for x, _ in estimates)
    assert q['cold_cells'] == q['zero_rate_cells'] == 0
    (tmp/'samples.csv').write_text(source[0]+'\ninert,101325,900,0,0,0,0,0,0,0,0,1\n')
    idle, = preview(tmp, BIN, args+PREVIEW)
    assert idle['cold_cells'] == 0 and idle['zero_rate_cells'] == 1
    assert not idle['split_cells'] and 'min_substep_s' not in idle
    print(BIN, 'limiter, stable ties across blocks, cold and zero-rate cells OK', flush=True)


def geometry(tmp, exe, dim):
    if dim == 2:
        x = [(i+j)*.001 for j in range(5) for i in range(6)]
        y = [j*.001 for j in range(5) for _ in range(6)]
        write_plot3d(tmp/'skew.xyz', 6, 5, x, y)
        grid = '--grid skew.xyz '
    else:
        grid = '--mesh_type tet --nx 10 --ny 5 --nz 2 '
    sample, = preview(tmp, exe, grid+FLOW+STRESS+PREVIEW+'--mode eq')
    assert sample['active_cells'] == sample['split_cells'] == (20 if dim == 2 else 500)
    assert sample['cell'] == 0
    if dim == 2:
        assert math.isclose(sample['x_m'], .001) and math.isclose(sample['y_m'], .0005)
    coord = ','.join(str(sample[k]) for k in ('x_m', 'y_m', 'z_m')[:dim])
    run(tmp, exe, grid+FLOW+INIT+STRESS+'--mode eq --point_csv location.csv '
        f'--point_max_dist 1e-12 --point_probe first:{coord}')
    assert read(tmp/'location.csv')[0]['cell'] == '0'


def overset(tmp, exe, dim):
    grid = '--dx 1e-4 ' if dim == 2 else '--nx 30 --ny 15 --nz 2 --ov_nz 2 '
    opt = grid+FLOW+'--overset 1 --ov_dx 8e-5 --ov_alpha 0 --chem 1 '
    uniform = opt+STRESS+'--mode eq '
    run(tmp, exe, INIT+uniform+'--restart_save plain')
    ref, = preview(tmp, BIN, STRESS+'--mode eq --out cell.csv '+PREVIEW)
    results = preview(tmp, exe, uniform+PREVIEW+'--restart_save saved')
    assert (tmp/'saved').read_bytes() == (tmp/'plain').read_bytes()
    assert results == preview(tmp, exe, uniform+PREVIEW+'--restart_load plain')
    counts = (1570, 297) if dim == 2 else (756, 754)
    assert [q['grid'] for q in results] == ['bg', 'fg']
    for q, n in zip(results, counts):
        assert q['active_cells'] == q['split_cells'] == n
        assert q['species'] == ref['species'] and q['min_substep_s'] == ref['min_substep_s']
    assert results[0]['cell'] == 0 and results[1]['cell'] > 0
    exact = preview(tmp, exe, uniform+f"--chem_preview_dt {ref['min_substep_s']}")
    assert all(not q['split_cells'] for q in exact)
    # A thin hot strip crosses both grids. Resolve each reported location
    # through the independent point probe search and check its chemistry.
    strip = (opt+'--mode neq --T1 300 --Tv1 300 '
             '--init_box x=0.0018:0.0022,T=2300,Tv=700,Mach=0,p=88000,phi=0.5 ')
    hot = preview(tmp, exe, strip+PREVIEW)
    probes = '--point_csv points.csv --point_max_dist 1e-12 --point_rates 1 '
    for q in hot:
        assert 0 < q['cold_cells'] < q['active_cells'] and not q['split_cells']
        assert .0018 <= q['x_m'] <= .0022 and (q['z_m'] > 0) == (dim == 3)
        coord = ','.join(str(q[k]) for k in ('x_m', 'y_m', 'z_m')[:dim])
        probes += f"--point_probe {q['grid']}:{coord} "
    run(tmp, exe, INIT+strip+probes)
    points = read(tmp/'points.csv')
    assert len(hot) == len(points) == 2
    for q, sample in zip(hot, points):
        assert q['grid'] == sample['grid'] and q['cell'] == int(sample['cell'])
        dt, species = proposed(sample)
        assert math.isclose(q['min_substep_s'], dt, rel_tol=3.e-6) and q['species'] == species
    print(exe, 'active grid masks, coordinates, trial threshold and unchanged checkpoint OK', flush=True)


if __name__ == '__main__':
    for dim in GRID:
        exe = f'odw{dim}d_gpu'
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            preflight(folder, exe, dim)
            if dim:
                geometry(folder, exe, dim)
                overset(folder, exe, dim)
            else:
                reactors(folder)
