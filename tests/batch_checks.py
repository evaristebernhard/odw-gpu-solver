"""Check end-to-end pause and selective recovery on one-step inert cases."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from restart_checks import BIN_DIR, ROOT


def batch(tmp, exe):
    spec = tmp / 'cases.json'
    spec.write_text(json.dumps({
        'solver': exe,
        'options': {'dx': 1e-4, 'chem': False, 'out_fmt': 'none', 'max_steps': 1, 'snap': 0},
        'sweep': {'stop_file': ['flag1', 'flag2', 'flag3']},
    }))

    def run(action, *args, status=0):
        cmd = [sys.executable, ROOT / 'tools/odw_case.py', action, spec, '--bin-dir', BIN_DIR, *args]
        p = subprocess.run(cmd, text=True, cwd=tmp, capture_output=True, timeout=90)
        assert p.returncode == status, (cmd, p)
        return p.stdout

    def rows(folder):
        with (tmp / folder / 'summary.csv').open(newline='') as stream:
            return list(csv.DictReader(stream))

    (tmp / 'flag2').touch()
    run('run', '--out-dir', 'first', status=3)
    assert [r['status'] for r in rows('first')] == ['ok', 'paused']
    (tmp / 'flag2').rename(tmp / 'cleared')
    previous = {p: p.read_bytes() for p in (tmp / 'first').rglob('*') if p.is_file()}
    args = ['--recover-from', 'first', '--out-dir', 'second']
    jobs = json.loads(run('plan', *args))
    assert 'reuse_from' in jobs[0]
    assert '--restart_load' in jobs[1]['argv']
    assert '--restart_load' not in jobs[2]['argv']
    assert run('check', *args).count('dry_run binary=') == 2
    assert not (tmp / 'second').exists()
    run('run', *args)
    results = rows('second')
    assert [r['status'] for r in results] == ['reused', 'ok', 'ok']
    assert all(r['final_step'] == '1' for r in results)
    assert not (tmp / 'second/case-0001').exists()
    assert all(Path(r['result_dir'], 'state.odwrst').is_file() for r in results)
    assert previous == {p: p.read_bytes() for p in (tmp / 'first').rglob('*') if p.is_file()}
    assert run('check', '--resume-from', 'second', '--set', 'max_steps=2').count('dry_run binary=') == 3
    print(exe, 'partial batch and chained checkpoint selection passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        batch(Path(folder), 'odw2d_' + args.backend)
