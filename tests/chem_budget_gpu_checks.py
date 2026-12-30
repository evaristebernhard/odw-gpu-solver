"""CUDA chemistry policy checks. Optional stress tests use one synthetic step."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from restart_checks import BIN_DIR, run

GRID = {0: '--dt 5e-8 --out reactor.csv ',
        2: '--dx 3e-4 ', 3: '--nx 11 --ny 3 --nz 1 '}
FLOW = '--theta 0 --Ma1 0 --snap 0 --out_fmt none --dt_max 5e-8 '
COMMON = '--mode eq --chem 1 --tend 5e-8 --max_steps 1 --perf_json perf.json '
# Deliberately stiff numerical fixture to exercise the final-call path.
# Its pressure is outside the intended application of this gas model.
STRESS = '--T1 3000 --p1 101325000 '


def stats(tmp, exe, args):
    p = subprocess.run([BIN_DIR/exe, *args.split()], cwd=tmp, capture_output=True,
                       text=True, timeout=90)
    assert p.returncode == 0, (args, p)
    info = json.loads((tmp/'perf.json').read_text())
    assert ('warning: chemistry forced' in p.stderr) == bool(info.get('chem_forced')), (args, p.stderr)
    return info


def options(tmp, exe, dim):
    base = GRID[dim]+(FLOW if dim else '')+COMMON
    for extra, error in [
            ('--chem_strict 2', 'expects 0 or 1'),
            ('--chem_max_substeps 0', 'positive integer'),
            ('--chem_max_substeps 2.5', 'positive integer'),
            ('--chem 0 --chem_max_substeps 2', 'require enabled reactions'),
            ('--mode neq --vt_only 1 --chem_strict 1', 'require enabled reactions')]:
        run(tmp, exe, base+'--dry_run 1 '+extra, error)
    assert not (tmp/'perf.json').exists()
    save = '--restart_save state ' if dim else ''
    init = base+save+'--init_only 1 '
    info = stats(tmp, exe, init+'--chem_max_substeps 2 --chem_strict 1')
    assert info['chem_max_substeps'] == 2 and info['chem_strict'] is True and info['chem_forced'] == 0
    assert not any(key.startswith('chem_first_') for key in info)
    if dim:
        replay = base+'--restart_load state --dry_run 1 --chem_max_substeps 2 '
        run(tmp, exe, replay+'--chem_strict 1')
        run(tmp, exe, replay, 'model or time stepping')
        run(tmp, exe, replay+'--chem_strict 1 --chem_max_substeps 3', 'model or time stepping')
        run(tmp, exe, init)
        original = (tmp/'state').read_bytes()
        run(tmp, exe, init+'--chem_max_substeps 16 --chem_strict 0')
        assert (tmp/'state').read_bytes() == original
    assert 'chem_forced' not in stats(tmp, exe, init+'--chem 0')
    print(exe, 'chemistry substep options and zero-step diagnostics OK', flush=True)


def advance(tmp, exe, dim):
    base = GRID[dim]+(FLOW if dim else '')+COMMON
    if dim:
        base += '--restart_save state '
    info = stats(tmp, exe, base+'--T1 1600 --chem_max_substeps 1 --chem_strict 1')
    assert info['steps'] == 1 and info['chem_forced'] == 0
    if not dim:
        with (tmp/'reactor.csv').open() as stream:
            # Reaching the final call alone must not trigger strict mode.
            assert list(csv.DictReader(stream))[-1]['substep_cap_hits'] == '1'
    natural = stats(tmp, exe, base+STRESS)
    assert natural['chem_max_substeps'] == 16 and not natural['chem_strict'] and not natural['chem_forced']
    for limit in (1, 2):
        args = base+STRESS+f'--chem_max_substeps {limit} --chem_preview_dt 5e-8 '
        info = stats(tmp, exe, args)
        assert info['steps'] == 1 and info['chem_forced'] == info['n_cells'], info
        if limit == 1:
            assert info['chem_preview'][0]['split_cells'] == info['chem_forced']
        assert info['chem_first_forced_step'] == 1 and info['chem_first_forced_cell'] == 0
        assert info['chem_first_forced_grid'] == ('bg' if dim else 'reactor')
        if dim:
            assert info['chem_forced_fg'] == 0
        files = [tmp/'perf.json', tmp/('state' if dim else 'reactor.csv')]
        saved = [p.read_bytes() for p in files]
        run(tmp, exe, args+'--chem_strict 1', f'exceeded --chem_max_substeps {limit}')
        assert [p.read_bytes() for p in files] == saved
        if dim and limit == 1:
            # Cut one step short, pause before replay, then extend the same step.
            # Count work in this invocation, without reusing the old counter.
            clipped = stats(tmp, exe, args+'--restart_save clip --tend 2.5e-8')
            assert clipped['chem_forced'] == info['n_cells'], clipped
            (tmp/'STOP').touch()
            resume = args+'--restart_load clip --max_steps 2 '
            held = stats(tmp, exe, resume+'--stop_file STOP --restart_save held')
            assert held['stop_reason'] == 'stop_file' and not held['steps'] and not held['chem_forced']
            assert (tmp/'held').read_bytes() == (tmp/'clip').read_bytes()
            resumed = stats(tmp, exe, resume+'--restart_save resumed')
            assert resumed['chem_preview'] == held['chem_preview']
            assert held['chem_preview'][0]['step'] == 1
            assert resumed['loaded_step'] == resumed['final_step'] == resumed['steps'] == 1
            assert resumed['chem_forced'] == info['chem_forced'] and resumed['chem_first_forced_step'] == 1
            assert (tmp/'resumed').read_bytes() == saved[1]
    print(exe, 'natural completion, forced update counts and strict failure OK', flush=True)


def overset(tmp, exe, dim):
    grid = '--dx 1e-4 ' if dim == 2 else '--nx 30 --ny 15 --nz 2 --ov_nz 2 '
    info = stats(tmp, exe, grid+FLOW+COMMON+'--overset 1 --ov_dx 8e-5 --ov_alpha 0 '
                 '--dt_max 1e-8 --tend 1e-8 --T1 3000 --p1 600000000 --chem_max_substeps 1')
    assert info['steps'] == 1 and info['chem_first_forced_step'] == 1
    assert info['chem_first_forced_grid'] == 'bg' and info['chem_first_forced_cell'] == 0
    # Active cells only. The 2D foreground takes two subcycles in this fixture.
    bg, fg = (1570, 2*297) if dim == 2 else (756, 754)
    assert info['chem_forced'] == bg+fg and info['chem_forced_fg'] == fg, info
    print(exe, 'forced updates on overset grids', bg, fg, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    for dim in GRID:
        exe = f'odw{dim}d_gpu'
        with tempfile.TemporaryDirectory() as work:
            if args.advance:
                advance(Path(work), exe, dim)
                if dim:
                    overset(Path(work), exe, dim)
            else:
                options(Path(work), exe, dim)
