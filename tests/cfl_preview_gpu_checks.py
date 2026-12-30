"""CFL diagnostics on CUDA. The default checks do not advance any grid."""
import argparse
import json
import math
from pathlib import Path
import re
import tempfile

from mesh_quality_checks import write_plot3d
from restart_checks import ROOT, run

FLOW = ('--mode neq --T1 300 --Ma1 0 --theta 0 --chem 0 --diff 0 '
        '--out_fmt none --inflow_mix Y_N2=1 --cfl 0.1 --snap 0 ')
GRID = {2: '--dx 1e-4 ', 3: '--nx 10 --ny 5 --nz 2 --Lz .0012 --periodic_z 1 '}
OVER = {2: GRID[2]+'--overset 1 --ov_dx 5e-5 --ov_alpha 0 '
                   '--init_box cx=.002025,cy=.000825,r=2e-6,T=1500 ',
        3: '--nx 30 --ny 15 --nz 2 --overset 1 --ov_dx 8e-5 --ov_alpha 15 --ov_nz 3 '
           '--Lz .0012 --periodic_z 1 '}
DIFF = '--p1 100 --diff 1 --le 0.18 '
OBSERVE = '--cfl_preview 1 --perf_json perf.json '
INIT = '--init_only 1 '


def inspect(tmp, dim, args, start=0):
    out = run(tmp, f'odw{dim}d_gpu', FLOW+args+OBSERVE)
    perf = json.loads((tmp/'perf.json').read_text())
    rows = perf['cfl_preview']
    assert [json.loads(line.split('=', 1)[1]) for line in out.splitlines()
            if line.startswith('cfl_preview=')] == rows
    assert [r['grid'] for r in rows] == (['bg', 'fg'] if '--overset 1' in args else ['bg'])
    assert all(r['step'] == start and r['cfl'] == .1 for r in rows)
    if INIT in args:
        assert perf['steps'] == 0 and perf['final_step'] == start
        assert all(r['time_s'] == perf['final_time'] for r in rows)
    return rows, perf


def static(tmp, dim):
    exe = f'odw{dim}d_gpu'
    dry = FLOW+GRID[dim]+'--dry_run 1 --perf_json dry.json '
    sizes = []
    for flag in ('', '--cfl_preview 0', '--cfl_preview 1'):
        out = run(tmp, exe, dry+flag)
        assert 'cfl_preview=' not in out and not (tmp/'dry.json').exists()
        sizes.append(int(re.search(r'est_mem_bytes=(\d+)', out)[1]))
    assert sizes[0] == sizes[1] and 0 < sizes[2]-sizes[0] < 16384
    for flag in ('-1', '2', 'nan', '1.0'):
        run(tmp, exe, dry+'--cfl_preview '+flag, '--cfl_preview')

    opt = OVER[dim]+INIT
    plain = run(tmp, exe, FLOW+opt+'--restart_save plain --perf_json perf.json')
    assert 'cfl_preview=' not in plain and 'cfl_preview' not in json.loads((tmp/'perf.json').read_text())
    (bg, fg), _ = inspect(tmp, dim, opt+'--restart_save saved ')
    assert (tmp/'saved').read_bytes() == (tmp/'plain').read_bytes()
    assert [bg, fg] == inspect(tmp, dim, opt+'--restart_load plain ')[0]
    assert bg['substeps'] == 1 and bg['dt_limit_s'] == bg['dt_cfl_s']
    assert bg['interval_steps'] == fg['interval_steps'] == (10 if dim == 2 else 1)
    assert [bg['checked_cells'], fg['checked_cells']] == ([1800, 920] if dim == 2 else [776, 1131])
    assert all(r['limiter'] == 'flow' and not r['dt_max_limited'] for r in (bg, fg))
    if dim == 2:
        assert bg['cell'] == 0 and fg['cell'] == 620
        assert fg['x_m'] == .002025 and fg['y_m'] == .000825 and fg['z_m'] == 0
        assert fg['substeps'] == 2 and fg['dt_limit_s'] == 2*fg['dt_cfl_s']
        for r, temp in [(bg, 300), (fg, 1500)]:
            speed = 2*math.sqrt(1.4*(8314.462618/28.0134)*temp)
            assert math.isclose(r['dt_limit_s'], .1*1.e-4/speed, rel_tol=2.e-6)
        for move, expect in [('', 3), ('--move_amp 10 --move_freq 5000 ', 1)]:
            rows, _ = inspect(tmp, dim, opt+move+'--cfl_every 3 ')
            assert all(r['interval_steps'] == expect for r in rows)
        # The last cell belongs to the partial tile after the first 512 blocks.
        big = '--dx 1e-5 --init_box cx=.005995,cy=.002995,r=2e-6,T=1500 '
        (last,), _ = inspect(tmp, dim, INIT+big)
        assert last['checked_cells'] == 180000 and last['cell'] == 179999
    else:
        assert 'substeps' not in fg and fg['dt_cfl_s'] == fg['dt_limit_s'] < bg['dt_limit_s']
        assert 0 < fg['z_m'] < .0012

    clipped, _ = inspect(tmp, dim, opt+'--dt_max 1e-10 ')
    for row, raw in zip(clipped, (bg, fg)):
        assert row['dt_max_limited'] and row['dt_limit_s'] == 1.e-10
        assert row['dt_cfl_s'] == raw['dt_cfl_s'] and row['cell'] == raw['cell']
    (fick,), _ = inspect(tmp, dim, INIT+GRID[dim]+DIFF)
    assert fick['limiter'] == 'fick' and fick['dt_limit_s'] < bg['dt_cfl_s']
    print(exe, 'CFL preflight, flow, Fick, overset, ties, dt_max and read-only restart OK', flush=True)


def advance(tmp, dim):
    exe = f'odw{dim}d_gpu'
    if dim == 2:
        x = [(i+j)*.001 for j in range(5) for i in range(6)]
        y = [j*.001 for j in range(5) for _ in range(6)]
        write_plot3d(tmp/'skew.xyz', 6, 5, x, y)
        alt = '--grid skew.xyz --mode eq --move_vy 3 --diff 1 '
    else:
        alt = (GRID[dim]+'--mesh_type tet --mode neq --turb 2 --diff 1 --move_vy 3 '
               '--bc wall:noslip_wall:tw=400 --inflow_csv inlet.csv ')
        (tmp/'inlet.csv').write_bytes((ROOT/'examples/species_inlet_gpu.csv').read_bytes())

    for grid in (GRID[dim], GRID[dim]+DIFF, OVER[dim], OVER[dim]+'--dt_max 1e-10 ', alt):
        rows, p = inspect(tmp, dim, grid+'--max_steps 1 ')
        assert p['final_step'] == 1
        # 3D subcycles its foreground independently up to the background time.
        predicted = min(r['dt_limit_s'] for r in rows if 'substeps' in r)
        assert math.isclose(predicted, p['final_time'], rel_tol=2.e-13), (grid, p)
        if grid == alt:
            assert rows[0]['checked_cells'] == (20 if dim == 2 else 500)

    # Inspect the actual loaded state, even when advancement must first
    # rewind to a different CFL interval. No mutation of saved hints or peaks.
    args = OVER[dim]+'--mode eq --diff 1 --turb 2 --move_vy 31 --dt_max 1e-10 '
    run(tmp, exe, FLOW+args+'--max_steps 3 --restart_save whole')
    run(tmp, exe, FLOW+args+'--max_steps 2 --restart_save mid')
    resume = args+'--restart_load mid '
    loaded, _ = inspect(tmp, dim, resume+INIT, 2)
    assert all(r['time_s'] == 2.e-10 for r in loaded)
    if dim == 2:
        assert math.isclose(loaded[0]['y_m']-2.e-10*31, (loaded[0]['cell']//60+.5)*1.e-4,
                            abs_tol=1.e-16)
    replay, _ = inspect(tmp, dim, resume+'--max_steps 3 --restart_save tail ', 2)
    assert loaded == replay and (tmp/'whole').read_bytes() == (tmp/'tail').read_bytes()
    print(exe, 'CFL prediction vs inert first step, ALE coordinates and restart replay OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true', help='tiny nonreacting first-step and restart checks')
    test = advance if parser.parse_args().advance else static
    with tempfile.TemporaryDirectory() as work:
        for dim in (2, 3):
            test(Path(work), dim)
