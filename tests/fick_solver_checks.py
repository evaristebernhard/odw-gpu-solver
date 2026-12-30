"""Short, chemistry-free checks of the complete 2D diffusion step."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

from initial_checks import read_fields
from restart_checks import ROOT, run

sys.path.insert(0, str(ROOT))
from gen_plot3d_sample import make_channel, write_plot3d


def check(tmp, exe):
    nx, ny = 40, 20
    x, y = make_channel(nx, ny)
    write_plot3d(tmp / 'skew.xyz', nx+1, ny+1, x, y)
    base = ('--chem 0 --theta 0 --Ma1 0 --T1 700 --p1 101325 --phi 0.35 '
            '--init_box x=0:0.002,phi=1.8 --dt_max 1e-9 --snap 0 --max_steps 1 ')
    run(tmp, exe, base + '--dry_run 1 --grid skew.xyz --overset 1', 'requires a Cartesian background')
    for mode, mesh, fg in [
        ('eq', '--dx 1.5e-4', False),
        ('neq', '--grid skew.xyz --Tv1 500', False),
        ('eq', '--grid skew.xyz --lts 1', False),
        ('neq', '--dx 1e-4 --overset 1 --ov_dx 8e-5 --ov_alpha 15', True),
    ]:
        args = base + mesh + ' --mode ' + mode
        fields = []
        for enabled in (0, 1):
            cmd = args + f' --out_fmt tecplot --diff {enabled} --out f{enabled} --perf_json perf.json'
            log = run(tmp, exe, cmd)
            assert ('Fick-Diff' in log) == bool(enabled), log[-300:]
            info = json.loads((tmp / 'perf.json').read_text())
            assert info['final_step'] == 1 and math.isclose(info['final_time'], 1e-9), info
            path = tmp / f'f{enabled}_{mode}_snap1.dat'
            fields.append(read_fields(path, 2, int(fg)))
        off, on = fields
        assert len(off) == len(on) and len(on) > 10
        jump = max(abs(a['Y_H2'] - b['Y_H2']) for a, b in zip(off, on) if b.get('iblank', 1) == 1)
        assert jump > 1e-9, (mesh, jump)
        for row in on:
            species = [x for k, x in row.items() if k.startswith('Y_')]
            assert min(species) >= 0 and abs(sum(species) - 1.) < 1e-10
        print(exe, mode, mesh, 'peak change in Y_H2', jump)
    # A ten-step graph, a partial checkpoint and a one-step tail.
    args = base + '--mode eq --grid skew.xyz --out_fmt none --diff 1 --turb 2 '
    run(tmp, exe, args + '--max_steps 11 --restart_save full')
    run(tmp, exe, args + '--max_steps 5 --restart_save part')
    run(tmp, exe, args + '--max_steps 11 --restart_load part --restart_save resumed')
    assert (tmp / 'resumed').read_bytes() == (tmp / 'full').read_bytes()
    print(exe, 'curvilinear diffusion and SST continuation passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder), 'odw2d_' + args.backend)
