"""A 2D CUDA snapshot must not change the state used by the next step."""
from pathlib import Path
import tempfile

from restart_checks import run

EXE = 'odw2d_gpu'
BASE = ('--dx 1e-4 --overset 1 --ov_dx 8e-5 --ov_alpha 15 --chem 0 --Ma1 0.3 '
        '--theta 0 --T1 600 --dt_max 4e-9 --max_steps 11 --out_fmt none '
        '--init_box x=0.00155:0.0024,y=0.00065:0.00145,T=1100,p=150000,phi=0.1 ')


def check(tmp, extra):
    base = BASE + extra + ' '
    run(tmp, EXE, base + '--snap 0 --restart_save sparse --history_csv s.csv --history_every 2')
    run(tmp, EXE, base + '--snap 5e-9 --restart_save dense --history_csv d.csv --history_every 2')
    assert (tmp/'s.csv').read_bytes() == (tmp/'d.csv').read_bytes()
    run(tmp, EXE, base + '--snap 5e-9 --restart_save graph --out_fmt tecplot --out recorded')
    assert list(tmp.glob('recorded*_*snap1.dat'))
    run(tmp, EXE, base + '--snap 5e-9 --max_steps 6 --restart_save mid')
    run(tmp, EXE, base + '--snap 0 --restart_load mid --restart_save resumed --nograph 1')
    for path in ('dense', 'graph', 'resumed'):
        assert (tmp/path).read_bytes() == (tmp/'sparse').read_bytes(), (extra, path)
    print(EXE, 'overset history and both checkpoint frames independent of snapshots', extra, flush=True)


if __name__ == '__main__':
    for model in ('--mode neq', '--mode eq --turb 2 --diff 1 --noslip 1'):
        with tempfile.TemporaryDirectory() as directory:
            check(Path(directory), model)
