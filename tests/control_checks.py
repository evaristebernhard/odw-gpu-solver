"""Test cooperative stops, final reports, and replay on small inert grids."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

from restart_checks import BACKGROUNDS, run


def controls(tmp, exe, dim, advance):
    base = (BACKGROUNDS[dim] + ' --tend 1e-5 --chem 0 --out_fmt none --snap 0'
            ' --history_csv progress.csv --history_every 17 --perf_json info.json')
    if exe == 'odw3d_gpu':
        base += ' --sync_batch 3'
    flag = tmp / 'STOP'
    flag.write_text('leave this file intact')
    for key in ('--stop_file .', '--wall_limit_s inf', '--wall_limit_s -1', '--wall_limit_s 0',
                '--wall_limit_s 3bad'):
        run(tmp, exe, base + ' --dry_run 1 ' + key, key.split()[0])
    for out in ('--restart_save STOP', '--perf_json ./STOP', '--history_csv STOP'):
        run(tmp, exe, base + ' --dry_run 1 --stop_file STOP ' + out, 'conflicting file paths')

    def check(args, reason, final, loaded=0):
        run(tmp, exe, base + ' --max_steps 12 ' + args)
        perf = json.loads((tmp / 'info.json').read_text())
        assert perf['stop_reason'] == reason and perf['final_step'] == final, perf
        assert perf['loaded_step'] == loaded and perf['steps'] >= final - loaded, perf
        with (tmp / 'progress.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert [int(r['step']) for r in rows] == sorted({loaded, final}), rows
        assert float(rows[-1]['time_s']) == perf['final_time'], (rows[-1], perf)
        assert flag.read_text() == 'leave this file intact'
        return perf

    check('--stop_file STOP --restart_save initial', 'stop_file', 0)
    check('--restart_load initial --init_only 1 --stop_file STOP --restart_save mirror', 'init_only', 0)
    assert (tmp / 'initial').read_bytes() == (tmp / 'mirror').read_bytes()
    print(exe, 'zero-step stop and file guards passed', flush=True)
    if not advance:
        return
    boundary = {'odw2d_gpu': 10, 'odw3d_gpu': 3}.get(exe, 1)
    check('--stop_file missing --wall_limit_s 1e-12 --restart_save paused', 'wall_limit_s', boundary)
    check('--stop_file STOP --restart_load paused --restart_save mirror', 'stop_file', boundary, boundary)
    assert (tmp / 'paused').read_bytes() == (tmp / 'mirror').read_bytes()
    check('--restart_load paused --restart_save resumed', 'max_steps', 12, boundary)
    check('--restart_save full', 'max_steps', 12)
    assert (tmp / 'full').read_bytes() == (tmp / 'resumed').read_bytes()
    # Replay from a partial interval. Do not stop before passing step 4.
    check('--max_steps 4 --restart_save partial', 'max_steps', 4)
    expected = {'odw2d_gpu': 10, 'odw3d_gpu': 6}.get(exe, 5)
    check('--restart_load partial --wall_limit_s 1e-12 --restart_save newer',
          'wall_limit_s', expected, 4)
    check('--tend 1e-13', 'tend', 1)
    run(tmp, exe, base + ' --max_steps 1 --restart_save missing-dir/state --perf_json failed.json',
        'cannot create restart')
    assert not (tmp / 'failed.json').exists()
    print(exe, 'wall limit, stop during replay and bytewise continuation passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    for dim in (2, 3):
        with tempfile.TemporaryDirectory() as folder:
            controls(Path(folder), f'odw{dim}d_{args.backend}', dim, args.advance)
