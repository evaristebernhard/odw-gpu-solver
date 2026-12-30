"""Runner and benchmark unit tests. No CFD calculations or GPU are needed."""
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import hfoam_bench as bench
import odw_case as case


def fake_solver(cmd, cwd, **kwargs):
    device = int(cmd[cmd.index('--device') + 1]) if '--device' in cmd else None
    if '--dry_run' in cmd:
        tag = '' if device is None else f' device_id={device}'
        return subprocess.CompletedProcess(cmd, 0, 'dry_run n_cells=1800 est_mem_mb=1.25'+tag+'\n', '')
    info = dict(binary=Path(cmd[0]).name, n_cells=1800, steps=13, final_time=3e-8, wall_s=.02,
                ms_per_step=1000 * .02 / 13, mcups=1.17, est_mem_mb=1.25)
    if device is not None:
        info.update(device_id=device, gpu_name=f'Mock GPU {device}', compute_capability='9.0')
    if '--init_only' in cmd:
        info.update(steps=0, final_time=0, ms_per_step=0, mcups=0)
    path = Path(cwd) / cmd[cmd.index('--perf_json') + 1]
    path.write_text(json.dumps(info))
    if '--restart_save' in cmd:
        (Path(cwd) / cmd[cmd.index('--restart_save') + 1]).write_bytes(b'checkpoint')
    # A misleading log must never override the solver's performance JSON.
    return subprocess.CompletedProcess(cmd, 0, 'ov_substeps=987 ms/step=9\n', '')


class Cases(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        # Keep the recorded executable fingerprints independent of local builds.
        for exe in case.SOLVERS:
            (self.work / exe).write_text('mock ' + exe)
        bindir = patch.object(case, 'ROOT', self.work)
        bindir.start()
        self.addCleanup(bindir.stop)
        self.spec = self.work / 'case.json'
        self.out = self.work / 'runs with spaces'

    def test_plan_only(self):
        sample = ROOT / 'examples/h2_sweep.json'
        output = io.StringIO()
        with patch('subprocess.run') as run, contextlib.redirect_stdout(output):
            case.main(['plan', str(sample), '--backend', 'cpu', '--set', 'max_steps=4',
                       '--out-dir', str(self.out)])
            run.assert_not_called()
        jobs = json.loads(output.getvalue())
        self.assertEqual(len(jobs), 4)
        self.assertEqual(jobs[2]['sweep'], dict(mode='neq', phi=.8))
        for job in jobs:
            cmd = job['argv']
            self.assertTrue(cmd[0].endswith('odw2d_cpu'))
            self.assertEqual(cmd[cmd.index('--max_steps') + 1], '4')
            self.assertEqual(cmd[cmd.index('--chem') + 1], '1')
        self.assertFalse(self.out.exists())

    def test_chemistry_telemetry(self):
        self.spec.write_text(json.dumps({'solver': 'odw2d_gpu', 'options': {'chem': True}}))

        def gpu(cmd, cwd, **kwargs):
            result = fake_solver(cmd, cwd, **kwargs)
            if '--dry_run' not in cmd:
                path = Path(cwd)/'perf.json'
                values = json.loads(path.read_text())
                values.update(chem_strict=False, chem_max_substeps=8, chem_forced=9, chem_forced_fg=2,
                              chem_first_forced_step=3, chem_first_forced_grid='fg', chem_first_forced_cell=4)
                path.write_text(json.dumps(values))
            return result

        warning = io.StringIO()
        with patch('subprocess.run', side_effect=gpu), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(warning):
            self.assertEqual(case.main(['run', str(self.spec), '--out-dir', str(self.out)]), 0)
        self.assertIn('warning: chem_forced=9', warning.getvalue())
        with (self.out/'summary.csv').open(newline='') as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row['chem_forced'], '9')
        self.assertEqual(row['chem_first_forced_grid'], 'fg')
        self.assertEqual(row['chem_forced_fg'], '2')
        self.assertEqual(row['chem_strict'], 'False')

    def test_cfl_preview_without_chemistry(self):
        self.spec.write_text(json.dumps({'solver': 'odw2d_gpu', 'options': {'chem': False, 'cfl_preview': True}}))
        q = dict(grid='bg', step=0, time_s=0, checked_cells=1800, cfl=.1, interval_steps=1,
                 substeps=1, dt_cfl_s=1.e-8, dt_limit_s=1.e-8, dt_max_limited=False,
                 limiter='flow', cell=0, x_m=5.e-5, y_m=5.e-5, z_m=0.)

        def gpu(cmd, cwd, **kwargs):
            result = fake_solver(cmd, cwd, **kwargs)
            self.assertEqual(cmd[cmd.index('--cfl_preview')+1], '1')
            if '--dry_run' not in cmd:
                path = Path(cwd)/'perf.json'
                values = json.loads(path.read_text())
                values.update(loaded_step=0, final_step=0, stop_reason='init_only', cfl_preview=[q])
                path.write_text(json.dumps(values))
            return result

        log = io.StringIO()
        with patch('subprocess.run', side_effect=gpu), contextlib.redirect_stdout(log):
            self.assertEqual(case.main(['init', str(self.spec), '--out-dir', str(self.out)]), 0)
        self.assertIn('cfl_dt_limit_s=1e-08', log.getvalue())
        with (self.out/'summary.csv').open(newline='') as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(json.loads(row['cfl_preview']), [q])
        self.assertEqual(float(row['cfl_dt_limit_s']), 1.e-8)
        self.assertEqual(row['cfl_fg_dt_limit_s'], '')
        import odw_report as report
        result, = report.collect(self.out)['cases']
        self.assertEqual(result['cfl_preview'], [q])
        folder = self.out/'case-0001'
        path = folder/'perf.json'
        perf = json.loads(path.read_text())
        del perf['cfl_preview']
        path.write_text(json.dumps(perf))
        with self.assertRaisesRegex(ValueError, 'CUDA CFL preview'):
            case.read_metrics(folder, dict(argv=['odw2d_gpu', '--init_only', '1', '--cfl_preview', '1']))

    def test_gpu_preview_roundtrip(self):
        trial = 2.e-8
        self.spec.write_text(json.dumps({'solver': 'odw3d_gpu', 'options': {'chem_preview_dt': trial}}))
        record = dict(grid='bg', step=0, trial_dt_s=trial, active_cells=1800, cold_cells=100,
                      zero_rate_cells=10, split_cells=73, min_substep_s=4e-9, cell=85, species='OH',
                      x_m=.001, y_m=.002, z_m=.003)

        def gpu(cmd, cwd, **kwargs):
            result = fake_solver(cmd, cwd, **kwargs)
            if '--dry_run' not in cmd:
                path = Path(cwd)/'perf.json'
                values = json.loads(path.read_text())
                values.update(loaded_step=0, final_step=0, stop_reason='init_only', chem_max_substeps=16,
                              chem_strict=False, chem_forced=0, chem_forced_fg=0, chem_preview=[record])
                path.write_text(json.dumps(values))
            return result

        log = io.StringIO()
        with patch('subprocess.run', side_effect=gpu), contextlib.redirect_stdout(log):
            self.assertEqual(case.main(['init', str(self.spec), '--out-dir', str(self.out)]), 0)
        self.assertIn('chem_preview_split=73', log.getvalue())
        with (self.out/'summary.csv').open(newline='') as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(json.loads(row['chem_preview']), [record])
        self.assertEqual(row['chem_preview_split'], '73')
        self.assertEqual(float(row['chem_preview_min_dt_s']), 4.e-9)
        import odw_report as report
        result, = report.collect(self.out)['cases']
        self.assertEqual(result['chem_preview'], [record])
        job = dict(argv=['odw3d_gpu', '--init_only', '1', '--chem_preview_dt', '1e-8'])
        with self.assertRaisesRegex(ValueError, 'mismatched CUDA chemistry preview'):
            case.read_metrics(self.out/'case-0001', job)

    def test_device_plan(self):
        spec = ROOT / 'examples/h2_sweep.json'
        args = ['plan', str(spec), '--devices']
        with patch('subprocess.run') as solver, contextlib.redirect_stderr(io.StringIO()):
            for extra in (['1,'], ['1,01'], ['x'], ['4294967296'], ['0', '--backend', 'cpu'],
                          ['0', '--set', 'device=2']):
                with self.assertRaises(SystemExit):
                    case.main(args + extra)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(case.main(args + ['2,0']), 0)
            jobs = json.loads(out.getvalue())
            self.assertEqual([j['device_id'] for j in jobs], [2, 0, 2, 0])
            self.assertTrue(all(j['argv'][-2:] == ['--device', str(j['device_id'])] for j in jobs))
            solver.assert_not_called()

    def test_independent_gpu_queues(self):
        # A barrier fails if the runner serializes both devices. A per-device
        # lock fails if two cases are submitted to the same device at once.
        spec = ROOT / 'examples/h2_sweep.json'
        ready = threading.Barrier(2, timeout=10)
        busy = {d: threading.Lock() for d in (1, 3)}
        preflights = []

        def gpu(cmd, cwd, **kwargs):
            device = int(cmd[cmd.index('--device')+1])
            if '--dry_run' in cmd:
                preflights.append(device)
                return fake_solver(cmd, cwd, **kwargs)
            self.assertEqual(preflights, [3, 1, 3, 1])
            self.assertTrue(busy[device].acquire(blocking=False))
            try:
                ready.wait()
                return fake_solver(cmd, cwd, **kwargs)
            finally:
                busy[device].release()

        with patch('subprocess.run', side_effect=gpu), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(case.main(['run', str(spec), '--devices', '3,1', '--out-dir', str(self.out)]), 0)
        with (self.out/'summary.csv').open(newline='') as f:
            rows = sorted(csv.DictReader(f), key=lambda r: r['id'])
        self.assertEqual([r['device_id'] for r in rows], ['3','1','3','1'])
        self.assertTrue(all(r['status']=='ok' and r['gpu_name']=='Mock GPU '+r['device_id'] for r in rows))
        # Rescheduling a completed batch must not claim it ran on the new GPU.
        previous = self.out
        for key in ('new', 'again'):
            target = self.work/key
            with patch('subprocess.run') as solver, contextlib.redirect_stdout(io.StringIO()):
                code = case.main(['run', str(spec), '--devices', '0,1', '--recover-from', str(previous),
                                  '--out-dir', str(target)])
                solver.assert_not_called()
            self.assertEqual(code, 0)
            with (target/'summary.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['device_id'] for r in rows], ['3','1','3','1'])
            self.assertTrue(all(r['status']=='reused' for r in rows))
            previous = target

    def test_device_mismatch(self):
        spec = ROOT / 'examples/h2_sweep.json'
        args = ['init', str(spec), '--out-dir', str(self.out), '--devices', '0,1']

        def wrong(cmd, cwd, **kwargs):
            result = fake_solver(cmd, cwd, **kwargs)
            if '--dry_run' not in cmd:
                path = Path(cwd)/'perf.json'
                data = json.loads(path.read_text())
                data['device_id'] = 7
                path.write_text(json.dumps(data))
            return result

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with patch('subprocess.run', return_value=subprocess.CompletedProcess([],0,'dry_run device_id=8','')):
                with self.assertRaises(SystemExit):
                    case.main(args)
            self.assertFalse(self.out.exists())
            with patch('subprocess.run', side_effect=wrong):
                self.assertEqual(case.main(args), 1)
            with (self.out/'summary.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all('CUDA device mismatch' in r['error'] for r in rows))

    def test_gpu_queue_stop(self):
        spec = ROOT / 'examples/h2_sweep.json'
        for status, keep, count in [('paused', True, 2), ('failed', False, 2), ('failed', True, 4)]:
            jobs = case.expand(case.load_spec(spec), spec, self.work)
            case.assign_devices(jobs, '2,0')
            gate = threading.Barrier(2, timeout=10)

            def finish(job, target):
                gate.wait()
                return {'id': job['id'], 'status': status}

            with patch.object(case, 'run_job', side_effect=finish):
                rows = list(case.run_queue(jobs, self.out, keep))
            self.assertEqual(sorted(r['id'] for r in rows), [j['id'] for j in jobs[:count]])

    def test_gpu_queue_drains_running_case(self):
        spec = ROOT / 'examples/h2_sweep.json'
        jobs = case.expand(case.load_spec(spec), spec, self.work)
        case.assign_devices(jobs, '0,1')
        started = threading.Event()
        finish = threading.Event()

        def gated(job, target):
            if job['id'] == 'case-0001':
                self.assertTrue(started.wait(10))
                return {'id': job['id'], 'status': 'paused'}
            started.set()
            self.assertTrue(finish.wait(10))
            return {'id': job['id'], 'status': 'ok'}

        with patch.object(case, 'run_job', side_effect=gated):
            stream = case.run_queue(jobs, self.out, keep_going=True)
            try:
                self.assertEqual(next(stream), {'id': 'case-0001', 'status': 'paused'})
            finally:
                finish.set()
            self.assertEqual(list(stream), [{'id': 'case-0002', 'status': 'ok'}])

    def test_grid_heat(self):
        for solver in ('odw2d_gpu', 'odw3d_gpu'):
            for options, enabled in [({'heat_every': 3}, True), ({'heat_reactions': True}, True),
                                     ({'heat_every': 2, 'heat_reactions': 1}, True),
                                     ({'heat_reactions': '0'}, False), ({'heat_field': True}, False)]:
                job, = case.expand(dict(solver=solver, options=options, sweep={}), self.spec, self.work)
                args = job['argv']
                self.assertEqual(args.count('--heat_csv'), int(enabled))
                if enabled:
                    self.assertEqual(args[args.index('--heat_csv')+1], 'heat.csv')
        with self.assertRaisesRegex(ValueError, 'runner-managed'):
            case.arguments({'heat_csv': 'another.csv'}, self.work)

    def test_species_history(self):
        spec = dict(solver='odw2d_gpu', options=dict(history_species=True), sweep={})
        for value in (True, 1, '1', False, 0, '0'):
            spec['options']['history_species'] = value
            job, = case.expand(spec, self.spec, self.work)
            args = job['argv']
            self.assertEqual('--history_csv' in args, value in (True, '1'))
            if '--history_csv' in args:
                self.assertEqual(args[args.index('--history_csv')+1], 'history.csv')

    def test_yaml_and_relative_paths(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest('optional PyYAML')
        path = ROOT / 'examples/thermal_inlet.yaml'
        job, = case.expand(case.load_spec(path), path, ROOT)
        cmd = job['argv']
        self.assertEqual(cmd.count('--plane_probe'), 2)
        self.assertEqual(cmd[cmd.index('--surface_csv') + 1], 'surfaces.csv')
        self.assertEqual(Path(cmd[cmd.index('--inflow_csv') + 1]), path.with_suffix('.csv'))
        bad = self.spec.with_suffix('.yaml')
        bad.write_text('solver: odw2d_cpu\noptions:\n  dx: 1\n  dx: 2\n')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            case.load_spec(bad)

    def test_invalid(self):
        self.spec.write_text('{"solver":"odw2d_cpu","options":{"dx":1,"dx":2}}')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            case.load_spec(self.spec)
        for opts in [dict(solver='/bin/sh'), dict(extra='bad'), dict(options={'out': 'file'}),
                     dict(options={'--T1': 2}), dict(options={'grid': 'missing.xyz'}),
                     dict(options={'T1': float('nan')}), dict(options={'chem': None}),
                     dict(sweep={'T1': []}), dict(options={'T1': 1}, sweep={'T1': [2]})]:
            self.spec.write_text(json.dumps({'solver': 'odw2d_cpu', **opts}))
            with self.assertRaises(ValueError):
                case.expand(case.load_spec(self.spec), self.spec, ROOT)

    @patch('subprocess.run', side_effect=fake_solver)
    def test_run_and_resume(self, run):
        spec = ROOT / 'examples/h2_sweep.json'
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(case.main(['run', str(spec), '--out-dir', str(self.out)]), 0)
        self.assertEqual(run.call_count, 8)
        self.assertTrue(all('--dry_run' in call.args[0] for call in run.call_args_list[:4]))
        self.assertTrue((self.out / 'manifest.json').exists())
        with (self.out / 'summary.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r['status'] == 'ok' and int(r['n_cells']) == 1800 for r in rows))
        jobs = case.expand(case.load_spec(spec), spec, ROOT, ['max_steps=80'], previous=self.out)
        for job in jobs:
            cmd = job['argv']
            ckpt = Path(cmd[cmd.index('--restart_load') + 1])
            self.assertEqual(ckpt, self.out / job['id'] / 'state.odwrst')
        changed = case.load_spec(spec)
        changed['sweep']['phi'].reverse()
        with self.assertRaisesRegex(ValueError, 'previous sweep'):
            case.expand(changed, spec, ROOT, previous=self.out)
        changed['sweep']['phi'].pop()
        with self.assertRaisesRegex(ValueError, 'job count'):
            case.expand(changed, spec, ROOT, previous=self.out)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            case.main(['run', str(spec), '--out-dir', str(self.out)])
        self.assertEqual(run.call_count, 8)

    def test_failed_preflight(self):
        spec = ROOT / 'examples/h2_sweep.json'
        failure = subprocess.CompletedProcess([], 1, '', 'invalid grid')
        with patch('subprocess.run', return_value=failure) as run, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            case.main(['run', str(spec), '--out-dir', str(self.out)])
        self.assertEqual(run.call_count, 1)
        self.assertFalse(self.out.exists())

    def test_initial_action(self):
        spec = ROOT / 'examples/initial_regions.json'
        with patch('subprocess.run', side_effect=fake_solver) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(case.main(['init', str(spec), '--out-dir', str(self.out)]), 0)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            cmd = call.args[0]
            self.assertEqual(cmd.count('--init_box'), 2)
            self.assertEqual(cmd.count('--point_probe'), 3)
            self.assertEqual(cmd[cmd.index('--point_csv') + 1], 'points.csv')
            self.assertEqual(cmd[cmd.index('--init_only') + 1], '1')

    def test_keep_going(self):
        spec = ROOT / 'examples/h2_sweep.json'
        failure = subprocess.CompletedProcess([], 9, '', '')
        def fail_second(cmd, cwd, **kwargs):
            if Path(cwd).name == 'case-0002' and '--dry_run' not in cmd:
                return failure
            return fake_solver(cmd, cwd, **kwargs)
        for extra, expected in [([], ['ok', 'failed']), (['--keep-going'], ['ok', 'failed', 'ok', 'ok'])]:
            target = self.out / str(len(extra))
            with patch('subprocess.run', side_effect=fail_second), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(case.main(['run', str(spec), '--out-dir', str(target), *extra]), 1)
            with (target / 'summary.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['status'] for r in rows], expected)
            self.assertIn('exit 9', rows[1]['error'])

    def test_cooperative_pause(self):
        self.spec.write_text(json.dumps({'solver': 'odw2d_cpu',
                                         'options': {'stop_file': 'STOP', 'wall_limit_s': 60},
                                         'sweep': {'phi': [.7, .8]}}))
        def pause(cmd, cwd, **kwargs):
            p = fake_solver(cmd, cwd, **kwargs)
            if '--dry_run' not in cmd:
                report = Path(cwd) / 'perf.json'
                data = json.loads(report.read_text())
                data.update(stop_reason='stop_file', final_step=13, loaded_step=0)
                report.write_text(json.dumps(data))
            return p
        with patch('subprocess.run', side_effect=pause) as run, contextlib.redirect_stdout(io.StringIO()):
            code = case.main(['run', str(self.spec), '--out-dir', str(self.out), '--keep-going'])
        self.assertEqual(code, 3)
        self.assertEqual(run.call_count, 3)
        cmd = run.call_args.args[0]
        self.assertEqual(Path(cmd[cmd.index('--stop_file') + 1]), self.work / 'STOP')
        self.assertTrue((self.out / 'case-0001/state.odwrst').is_file())
        self.assertFalse((self.out / 'case-0002').exists())
        with (self.out / 'summary.csv').open(newline='') as f:
            row, = csv.DictReader(f)
        self.assertEqual(row['status'], 'paused')
        self.assertEqual(row['stop_reason'], 'stop_file')
        self.assertEqual(row['final_step'], '13')

    def test_recover_partial_sweep(self):
        table = self.work / 'inlet.csv'
        table.write_text('inlet-v1')
        self.spec.write_text(json.dumps({'solver': 'odw2d_cpu',
                                         'options': {'inflow_csv': table.name, 'wall_limit_s': 1},
                                         'sweep': {'T1': [300, 400, 500]}}))

        def pause_second(cmd, cwd, **kwargs):
            p = fake_solver(cmd, cwd, **kwargs)
            if '--dry_run' not in cmd and Path(cwd).name == 'case-0002':
                report = Path(cwd) / 'perf.json'
                data = json.loads(report.read_text())
                data.update(stop_reason='wall_limit_s', final_step=13, loaded_step=0)
                report.write_text(json.dumps(data))
            return p

        def run_to(target, *extra):
            with contextlib.redirect_stdout(io.StringIO()):
                return case.main(['run', str(self.spec), '--out-dir', str(target), *extra])

        with patch('subprocess.run', side_effect=pause_second):
            self.assertEqual(run_to(self.out), 3)
        first = json.loads((self.out / 'manifest.json').read_text())
        self.assertEqual(first['files'][str(table)]['bytes'], len('inlet-v1'))
        self.assertEqual(len(first['files']), 2)
        before = {f: f.read_bytes() for f in self.out.rglob('*') if f.is_file()}
        target = self.work / 'recovered'
        from_old = ['--recover-from', str(self.out)]
        with patch('subprocess.run') as run, contextlib.redirect_stderr(io.StringIO()):
            for path in (table, self.work / 'odw2d_cpu'):
                content = path.read_bytes()
                path.write_bytes(b'x' * len(content))
                with self.assertRaises(SystemExit):
                    run_to(target, *from_old)
                path.write_bytes(content)
            with self.assertRaises(SystemExit):
                run_to(target, *from_old, '--set', 'cfl=.25')
            with self.assertRaises(SystemExit):
                run_to(target, *from_old, '--resume-from', str(self.out))
            run.assert_not_called()
        self.assertFalse(target.exists())
        with patch('subprocess.run', side_effect=fake_solver) as run:
            self.assertEqual(run_to(target, *from_old, '--set', 'wall_limit_s=99'), 0)
        self.assertEqual(run.call_count, 4)
        self.assertFalse((target / 'case-0001').exists())
        self.assertEqual(before, {f: f.read_bytes() for f in self.out.rglob('*') if f.is_file()})
        with (target / 'summary.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r['status'] for r in rows], ['reused', 'ok', 'ok'])
        self.assertEqual(Path(rows[0]['result_dir']), self.out / 'case-0001')
        self.assertEqual(rows[0]['steps'], '13')
        self.assertEqual(rows[0]['process_s'], '0')
        resumed, fresh = (call.args[0] for call in run.call_args_list[-2:])
        self.assertEqual(Path(resumed[resumed.index('--restart_load') + 1]),
                         self.out / 'case-0002/state.odwrst')
        self.assertNotIn('--restart_load', fresh)
        # The next extension still finds the untouched first result.
        jobs = case.expand(case.load_spec(self.spec), self.spec, self.work, previous=target)
        self.assertEqual(Path(jobs[0]['resume_checkpoint']), self.out / 'case-0001/state.odwrst')
        with patch('subprocess.run') as run:
            self.assertEqual(run_to(self.work / 'again', '--recover-from', str(target)), 0)
            run.assert_not_called()

    def test_retry_without_checkpoint(self):
        self.spec.write_text(json.dumps({'solver': 'odw2d_cpu', 'sweep': {'T1': [300, 400]}}))
        def fail(cmd, cwd, **kwargs):
            if '--dry_run' in cmd:
                return fake_solver(cmd, cwd, **kwargs)
            return subprocess.CompletedProcess(cmd, 1, '', 'error')
        with patch('subprocess.run', side_effect=fail), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(case.main(['run', str(self.spec), '--out-dir', str(self.out)]), 1)
        target = self.work / 'retry'
        with patch('subprocess.run', side_effect=fake_solver) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(case.main(['run', str(self.spec), '--out-dir', str(target),
                                        '--recover-from', str(self.out)]), 0)
        self.assertEqual(run.call_count, 4)
        self.assertTrue(all('--restart_load' not in call.args[0] for call in run.call_args_list))

    def test_benchmark_gpu_plan(self):
        for suite, count in [('quick', 2), ('standard', 3)]:
            buf = io.StringIO()
            with patch('subprocess.run') as launch, contextlib.redirect_stdout(buf):
                self.assertEqual(bench.main(['--bin-dir', 'missing', '--suite', suite, '--plan']), 0)
                launch.assert_not_called()
            jobs = json.loads(buf.getvalue())['results']
            self.assertEqual(len(jobs), count)
            for job in jobs:
                self.assertTrue(Path(job['argv'][0]).name.endswith('_gpu'))
                self.assertIn('--perf_json', job['argv'])

    def test_benchmark_preflight(self):
        def dry(cmd, **kwargs):
            self.assertEqual(cmd[-2:], ['--dry_run', '1'])
            text = ('dry_run binary='+Path(cmd[0]).name+' n_cells=12 est_mem_bytes=666 '
                    'gpu_name="device 0" vram_free_mb=1024 vram_total_mb=8192')
            return subprocess.CompletedProcess(cmd, 0, text, '')
        out = self.work/'plan.json'
        args = ['--preflight', '--repo', str(self.work), '--out', str(out)]
        with patch('subprocess.run', side_effect=dry) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(args), 0)
            self.assertEqual(run.call_count, 2)
        for row in json.loads(out.read_text())['results']:
            self.assertEqual(row['gpu_name'], 'device 0')
            self.assertEqual(row['steps'], 0)
            self.assertEqual(row['est_mem_bytes'], 666)
        with patch('subprocess.run', side_effect=fake_solver), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench.main(args), 1)  # Missing CUDA memory and device fields.

    def test_benchmark_repeat(self):
        cases = bench.suite_cases('quick', self.work)
        data = [dict(name='demo', binary='odw2d_gpu', status='PASS', n_cells=20, steps=10,
                     wall_time_s=t+.5, loop_s=t, ms_per_step=100*t, mcups=1/t, solver={})
                for t in (99, 5, 1, 3)]
        with patch.object(bench, 'run_case', side_effect=data) as call:
            result = bench.measure(cases[0], 1, 3)
            self.assertEqual(len({str(x.args[3]) for x in call.call_args_list}), 4)
        self.assertEqual(result['ms_per_step'], 300.)
        self.assertEqual(len(result['samples']), 3)
        self.assertEqual(result['mcups'], 1./3)
        data[-1]['steps'] = 9
        with patch.object(bench, 'run_case', side_effect=data):
            self.assertEqual(bench.measure(cases[0], 1, 3)['status'], 'FAILED')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.main(['--bin-dir', str(self.work), '--plan', '--out', str(cases[0][1])])

    @patch.object(bench, 'query_gpu_telemetry', new=lambda: {})
    def test_benchmark_metrics(self):
        binary = self.work / 'odw2d_gpu'
        binary.touch()
        with patch('subprocess.run', side_effect=fake_solver):
            result = bench.run_case('test', binary, ['--dx', '100e-6'], self.work)
        self.assertEqual(result['n_cells'], 1800)
        self.assertEqual(result['steps'], 13)
        self.assertEqual(result['mcups'], 1.17)
        self.assertEqual(result['loop_s'], .02)
        with patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            missing = bench.run_case('missing', binary, [], self.work)
        self.assertEqual(missing['status'], 'FAILED')


if __name__ == '__main__':
    unittest.main()
