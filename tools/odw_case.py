#!/usr/bin/env python3
"""Plan, preflight, or run a reproducible set of ODW cases without a shell."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

if __package__:
    from .chem_metrics import CHEM_FIELDS, chemistry_metrics
    from .cfl_metrics import CFL_FIELDS, cfl_metrics
else:
    from chem_metrics import CHEM_FIELDS, chemistry_metrics
    from cfl_metrics import CFL_FIELDS, cfl_metrics

ROOT = Path(__file__).resolve().parents[1]
SOLVERS = {f'odw{d}d_{b}' for d in (2, 3) for b in ('cpu', 'gpu')}
FILES = {'grid', 'inflow_csv', 'msh', 'mesh_file', 'polymesh', 'bc_file', 'restart_load'}
REPEAT = {'bc', 'bc_file', 'plane_probe', 'point_probe', 'init_box', 'inflow_at'}
MANAGED = {'out', 'perf_json', 'history_csv', 'point_csv', 'surface_csv', 'heat_csv', 'restart_save',
           'dry_run', 'init_only', 'help', 'list_gpus'}
METRICS = ('n_cells', 'steps', 'final_time', 'wall_s', 'ms_per_step', 'mcups', 'est_mem_mb')
GPU_INFO = ('device_id', 'gpu_name', 'compute_capability')
PROGRESS = ('loaded_step', 'final_step', 'stop_reason')
PAUSE_REASONS = {'stop_file', 'wall_limit_s'}


def unique_mapping(pairs):
    obj = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in obj:
            raise ValueError(f'duplicate or non-string key {key!r}')
        obj[key] = value
    return obj


def load_spec(path):
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() in ('.yaml', '.yml'):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError('YAML requires PyYAML. JSON cases need only Python.') from exc

        class Loader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                return unique_mapping(self.construct_pairs(node, deep=True))

        try:
            obj = yaml.load(text, Loader=Loader)
        except yaml.YAMLError as exc:
            raise ValueError(f'invalid YAML: {exc}') from exc
    else:
        obj = json.loads(text, object_pairs_hook=unique_mapping)
    if not isinstance(obj, dict) or set(obj) - {'solver', 'options', 'sweep'}:
        raise ValueError('a case accepts solver, options and sweep')
    if not isinstance(obj.get('solver'), str) or obj['solver'] not in SOLVERS:
        raise ValueError('solver must be one of ' + ', '.join(sorted(SOLVERS)))
    for field in ('options', 'sweep'):
        if not isinstance(obj.setdefault(field, {}), dict):
            raise ValueError(f'{field} must be a mapping')
    return obj


def scalar(value):
    if isinstance(value, bool):
        return '1' if value else '0'
    if isinstance(value, (int, float)) and math.isfinite(value):
        return str(value)
    if isinstance(value, str) and value.strip() and not value.startswith('--') and '\0' not in value:
        return value
    raise ValueError(f'expected a nonempty string, boolean or finite number, got {value!r}')


def arguments(options, base):
    argv = []
    for key, value in options.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', key) or key in MANAGED:
            raise ValueError(f'invalid or runner-managed option {key!r}')
        items = value if key in REPEAT and isinstance(value, list) else [value]
        if not items:
            raise ValueError(f'{key} may not be an empty list')
        for item in items:
            token = scalar(item)
            if key == 'stop_file':
                token = str((base / token).resolve())
            elif key in FILES:
                path = (base / token).resolve()
                exists = path.is_dir() if key == 'polymesh' else path.is_file()
                if not exists:
                    raise ValueError(f'missing {key}: {path}')
                token = str(path)
            argv.extend(['--' + key, token])
    return argv


def previous_manifest(previous, jobs):
    """Never associate a new sweep point with an old checkpoint by index alone."""
    manifest = json.loads((previous / 'manifest.json').read_text(encoding='utf-8'),
                          object_pairs_hook=unique_mapping)
    old = manifest.get('jobs') if isinstance(manifest, dict) else None
    if not isinstance(old, list) or len(old) != len(jobs):
        raise ValueError('previous batch has a different job count or invalid manifest')
    for a, b in zip(old, jobs):
        if (not isinstance(a, dict) or a.get('id') != b['id']
                or json.dumps(a.get('sweep'), sort_keys=True) != json.dumps(b['sweep'], sort_keys=True)):
            raise ValueError(f"{b['id']}: previous sweep values or order differ")
    return manifest


def file_records(jobs):
    """Hash a binary or an input table/mesh once per batch, even for a large sweep."""
    records = {}

    def record(name):
        if name in records:
            return
        sha = hashlib.sha256()
        size = 0
        with open(name, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                sha.update(block)
                size += len(block)
        records[name] = {'bytes': size, 'sha256': sha.hexdigest()}

    for job in jobs:
        cmd = job['argv']
        record(cmd[0])
        for key, value in zip(cmd[1::2], cmd[2::2]):
            if key == '--polymesh':
                for part in ('points', 'faces', 'owner', 'neighbour', 'boundary'):
                    record(str(Path(value) / part))
            elif key[2:] in FILES and key != '--restart_load':
                # Checkpoints already carry a checksum and model fingerprints.
                record(value)
    return records


def result_folder(batch, job):
    if job.get('reuse_from'):
        if not isinstance(job['reuse_from'], str) or not Path(job['reuse_from']).is_absolute():
            raise ValueError('invalid result directory in previous manifest')
        return Path(job['reuse_from'])
    return batch / job['id']


def use_checkpoint(job, checkpoint):
    if not checkpoint.is_file():
        raise ValueError(f"{job['id']}: missing restart_load: {checkpoint}")
    job['resume_checkpoint'] = str(checkpoint.resolve())
    job['argv'] += ['--restart_load', job['resume_checkpoint']]


def comparable(job):
    """Keep the physical setup fixed, allowing a different CUDA assignment."""
    cmd = job.get('argv')
    if not isinstance(cmd, list) or len(cmd) % 2 != 1 or not all(isinstance(x, str) for x in cmd):
        raise ValueError('invalid previous command')
    runtime = {'--wall_limit_s', '--stop_file', '--restart_every', '--restart_save', '--device'}
    if job.get('resume_checkpoint'):
        runtime.add('--restart_load')
    return cmd[0], [(k, v) for k, v in zip(cmd[1::2], cmd[2::2]) if k not in runtime]


def recover(previous, jobs):
    """Carry results forward by reference. Never execute an old manifest's command."""
    manifest = previous_manifest(previous, jobs)
    old = manifest['jobs']
    files = file_records(jobs)
    if not manifest.get('files') or manifest.get('files') != files:
        raise ValueError('recovery needs a matching executable and input file record in manifest.json')
    statuses = {}
    summary = previous / 'summary.csv'
    if summary.is_file():
        with summary.open(encoding='utf-8', newline='') as stream:
            rows = csv.DictReader(stream)
            if not {'id', 'status', 'error'}.issubset(rows.fieldnames or []):
                raise ValueError('invalid previous summary.csv header')
            ids = {job['id'] for job in jobs}
            for row in rows:
                # An interrupted final write may not contain a complete record.
                if row.get('error') is None:
                    continue
                if (row['id'] not in ids or row['id'] in statuses or
                        row['status'] not in ('ok', 'failed', 'paused', 'reused')):
                    raise ValueError('invalid previous summary.csv')
                statuses[row['id']] = row['status']
    for a, job in zip(old, jobs):
        name = job['id']
        if comparable(a) != comparable(job):
            raise ValueError(f'{name}: solver options differ. Recovery requires the same case')
        folder = result_folder(previous, a)
        status = statuses.get(name)
        checkpoint = folder / 'state.odwrst'
        if status in ('ok', 'reused') or a.get('reuse_from'):
            metrics = read_metrics(folder, a)
            if metrics.get('stop_reason') in PAUSE_REASONS or '--init_only' in a['argv']:
                raise ValueError(f'{name}: incomplete result marked successful')
            job['reuse_from'] = str(folder.resolve())
            job['previous_metrics'] = metrics
        elif '--restart_save' in a['argv'] and (checkpoint.exists() or status == 'paused'):
            use_checkpoint(job, checkpoint)
        elif a.get('resume_checkpoint'):
            # The preceding recovery may itself have stopped before this job.
            if not isinstance(a['resume_checkpoint'], str):
                raise ValueError('invalid checkpoint in previous manifest')
            use_checkpoint(job, Path(a['resume_checkpoint']))
        if '--restart_save' in a['argv'] and '--restart_save' not in job['argv']:
            job['argv'] += ['--restart_save', 'state.odwrst']
    return files


def expand(spec, case, binaries, overrides=(), backend=None, previous=None):
    options = spec['options'].copy()
    axes = spec['sweep']
    for text in overrides:
        key, sep, value = text.partition('=')
        if not sep:
            raise ValueError('--set expects key=value')
        options[key] = value
    if options.keys() & axes.keys():
        raise ValueError('a sweep axis cannot also be fixed in options or --set')
    for key, values in axes.items():
        if not isinstance(values, list) or not values or key in REPEAT:
            raise ValueError(f'sweep {key} needs a nonempty list of scalar values')
        for value in values:
            scalar(value)
    solver = spec['solver']
    if backend:
        solver = solver.split('_')[0] + '_' + backend
    binary = str((binaries / solver).resolve())
    if previous and 'restart_load' in (set(options) | set(axes)):
        raise ValueError('choose --resume-from or restart_load')
    jobs = []
    for i, values in enumerate(itertools.product(*axes.values()), start=1):
        name = f'case-{i:04d}'
        varied = dict(zip(axes, values))
        params = {**options, **varied}
        argv = [binary] + arguments(params, case.parent)
        argv += ['--out', 'flow', '--perf_json', 'perf.json']
        if 'history_every' in params or params.get('history_species') in (1, '1'):
            argv += ['--history_csv', 'history.csv']
        if 'point_probe' in params:
            argv += ['--point_csv', 'points.csv']
        if 'surface_every' in params:
            argv += ['--surface_csv', 'surfaces.csv']
        if 'heat_every' in params or params.get('heat_reactions') in (1, '1'):
            argv += ['--heat_csv', 'heat.csv']
        if {'restart_every', 'stop_file', 'wall_limit_s'} & params.keys():
            argv += ['--restart_save', 'state.odwrst']
        jobs.append({'id': name, 'sweep': varied, 'argv': argv})
    if previous:
        for job, old in zip(jobs, previous_manifest(previous, jobs)['jobs']):
            use_checkpoint(job, result_folder(previous, old) / 'state.odwrst')
    return jobs


def assign_devices(jobs, devices):
    """Use CUDA's visible ordinals directly, preserving scheduler visibility."""
    if devices is None:
        return
    if not re.fullmatch(r'[0-9]+(?:,[0-9]+)*', devices):
        raise ValueError('--devices expects comma-separated nonnegative CUDA ordinals')
    ids = list(map(int, devices.split(',')))
    if len(set(ids)) != len(ids) or max(ids) > 2147483647:
        raise ValueError('--devices requires distinct valid CUDA ordinals')
    for i, job in enumerate(jobs):
        if not Path(job['argv'][0]).name.endswith('_gpu'):
            raise ValueError('--devices requires a GPU solver')
        if '--device' in job['argv'][1::2]:
            raise ValueError('choose --devices or a device option in the case')
        job['device_id'] = ids[i % len(ids)]
        job['argv'] += ['--device', str(job['device_id'])]


def preflight(jobs):
    """Validate every job before creating the output tree or executing any steps."""
    with tempfile.TemporaryDirectory(prefix='odw-check-') as temp:
        for job in jobs:
            if job.get('reuse_from'):
                print(job['id'], 'reuse', job['reuse_from'], flush=True)
                continue
            p = subprocess.run(job['argv'] + ['--dry_run', '1'], cwd=temp,
                               text=True, capture_output=True)
            if p.returncode:
                raise ValueError(f"{job['id']}: {(p.stderr or p.stdout).strip()}")
            line = next((x for x in p.stdout.splitlines() if x.startswith('dry_run ')), None)
            if not line:
                raise ValueError(f"{job['id']}: binary did not report a dry run")
            if 'device_id' in job and f"device_id={job['device_id']}" not in line.split():
                raise ValueError(f"{job['id']}: CUDA device mismatch during preflight")
            job['preflight'] = line
            quality = [x.partition('=')[2] for x in p.stdout.splitlines() if x.startswith('mesh_quality=')]
            if quality:
                job['mesh_quality'] = [json.loads(item, object_pairs_hook=unique_mapping) for item in quality]
                for item in quality:
                    print(job['id'], 'mesh_quality=' + item, flush=True)
            for prefix, key in (('init_box=', 'initial_regions'), ('point_probe=', 'probes'),
                                ('inflow_at=', 'inflow_samples'), ('periodic_z grid=', 'periodic_z'),
                                ('surface_cells=', 'surfaces')):
                matches = [x for x in p.stdout.splitlines() if x.startswith(prefix)]
                if matches:
                    job[key] = matches
                    for item in matches:
                        print(job['id'], item, flush=True)
            print(job['id'], line, flush=True)


def read_metrics(folder, job):
    perf = json.loads((folder / 'perf.json').read_text(encoding='utf-8'), object_pairs_hook=unique_mapping)
    if not isinstance(perf, dict) or perf.get('binary') != Path(job['argv'][0]).name:
        raise ValueError(f'{folder}: performance report binary mismatch')
    if '--init_only' in job['argv'] and perf.get('steps') != 0:
        raise ValueError('init reported nonzero steps')
    values = {}
    if 'device_id' in perf or 'device_id' in job:
        if (type(perf.get('device_id')) is not int or perf['device_id'] < 0
                or not isinstance(perf.get('gpu_name'), str) or not perf['gpu_name']
                or not isinstance(perf.get('compute_capability'), str)
                or not re.fullmatch(r'[0-9]+\.[0-9]+', perf['compute_capability'])):
            raise ValueError('invalid CUDA device in performance report')
        if not job.get('reuse_from') and job.get('device_id', perf['device_id']) != perf['device_id']:
            raise ValueError('CUDA device mismatch in performance report')
        values.update({key: perf[key] for key in GPU_INFO})
    for key in METRICS:
        v = perf.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f'invalid metric {key}')
        values[key] = v
    if any(key in perf for key in PROGRESS):
        begin, end = perf.get('loaded_step'), perf.get('final_step')
        reason = perf.get('stop_reason')
        if (type(begin) is not int or type(end) is not int or not 0 <= begin <= end
                or end - begin > perf['steps'] or not isinstance(reason, str)
                or reason not in PAUSE_REASONS | {'init_only', 'tend', 'max_steps'}
                or (reason == 'init_only') != ('--init_only' in job['argv'])):
            raise ValueError('invalid progress in performance report')
        values.update({key: perf[key] for key in PROGRESS})
    if perf['binary'].endswith('_gpu'):
        values.update(chemistry_metrics(perf, folder/'perf.json'))
        values.update(cfl_metrics(perf, folder/'perf.json'))
        if '--cfl_preview' in job['argv']:
            enabled = job['argv'][job['argv'].index('--cfl_preview')+1] == '1'
            if enabled != bool(values.get('cfl_preview')):
                raise ValueError('missing or unexpected CUDA CFL preview')
        if '--chem_preview_dt' in job['argv']:
            trial = float(job['argv'][job['argv'].index('--chem_preview_dt')+1])
            if not values.get('chem_preview') or values['chem_preview'][0]['trial_dt_s'] != trial:
                raise ValueError('missing or mismatched CUDA chemistry preview')
    if not job.get('reuse_from') and '--restart_save' in job['argv'] and not (folder / 'state.odwrst').is_file():
        raise ValueError('solver did not write the requested checkpoint')
    return values


def run_job(job, target):
    folder = result_folder(target, job)
    row = {'id': job['id'], 'result_dir': str(folder),
           **{'param_' + k: v for k, v in job['sweep'].items()}}
    if job.get('reuse_from'):
        row.update(job['previous_metrics'], status='reused', process_s=0)
        return row
    if 'device_id' in job:
        row['device_id'] = job['device_id']
    start = time.monotonic()
    try:
        folder.mkdir()
        with (folder / 'solver.log').open('x', encoding='utf-8') as log:
            code = subprocess.run(job['argv'], cwd=folder, stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            raise ValueError(f'exit {code}, see solver.log')
        row.update(read_metrics(folder, job))
        row['status'] = 'paused' if row.get('stop_reason') in PAUSE_REASONS else 'ok'
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row.update(status='failed', error=str(exc))
    row['process_s'] = time.monotonic() - start
    return row


def run_queue(jobs, target, keep_going):
    """Submit at most one independent child per assigned device at a time."""
    def stop(row):
        return row['status'] == 'paused' or (row['status'] == 'failed' and not keep_going)

    if len({job.get('device_id') for job in jobs}) == 1:
        for job in jobs:
            row = run_job(job, target)
            yield row
            if stop(row):
                return
        return

    queues = {}
    for job in jobs:
        if job.get('reuse_from'):
            yield run_job(job, target)
        else:
            queues.setdefault(job['device_id'], deque()).append(job)
    if not queues:
        return
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        active = {pool.submit(run_job, q.popleft(), target): device for device, q in queues.items()}
        stopping = False
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            free = []
            for future in done:
                free.append(active.pop(future))
                row = future.result()
                stopping |= stop(row)
                yield row
            # On pause or fatal error drain already-running solvers so they
            # can finish writing checkpoints. Leave other jobs for recovery.
            if not stopping:
                for device in free:
                    if queues[device]:
                        future = pool.submit(run_job, queues[device].popleft(), target)
                        active[future] = device


def run_batch(jobs, target, case, keep_going, files=None):
    # A fresh directory protects old checkpoints, snapshots and logs. All paths
    # in the argv are either absolute inputs or local outputs under the job cwd.
    if files is None:
        files = file_records(jobs)
    target.mkdir(parents=True, exist_ok=False)
    manifest = {'case_file': str(case), 'created_utc': datetime.now(timezone.utc).isoformat(),
                'omp_num_threads': os.environ.get('OMP_NUM_THREADS'), 'files': files, 'jobs': jobs}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                                     allow_nan=False) + '\n', encoding='utf-8')
    failed = paused = False
    axes = ['param_' + key for key in jobs[0]['sweep']]
    with (target / 'summary.csv').open('x', encoding='utf-8', newline='') as out:
        gpu_info = GPU_INFO + CHEM_FIELDS if Path(jobs[0]['argv'][0]).name.endswith('_gpu') else ()
        if Path(jobs[0]['argv'][0]).name in ('odw2d_gpu', 'odw3d_gpu'):
            gpu_info += CFL_FIELDS
        writer = csv.DictWriter(out, fieldnames=['id', 'status', *axes, *METRICS, *PROGRESS, *gpu_info,
                                                 'process_s', 'result_dir', 'error'])
        writer.writeheader()
        out.flush()
        for row in run_queue(jobs, target, keep_going):
            failed |= row['status'] == 'failed'
            paused |= row['status'] == 'paused'
            for key in ('chem_preview', 'cfl_preview'):
                if row.get(key):
                    row = {**row, key: json.dumps(row[key], separators=(',', ':'))}
            writer.writerow(row)
            out.flush()
            print(row['id'], row['status'], row.get('error', ''), flush=True)
            if row.get('cfl_preview'):
                print(row['id'], f"cfl_dt_limit_s={row.get('cfl_dt_limit_s', 'none')}", flush=True)
            if row.get('chem_preview'):
                print(row['id'], f"chem_preview_split={row['chem_preview_split']}",
                      f"min_substep_s={row.get('chem_preview_min_dt_s', 'none')}", flush=True)
            if row.get('chem_forced'):
                print(row['id'], f"warning: chem_forced={row['chem_forced']}",
                      f"first step={row['chem_first_forced_step']} grid={row['chem_first_forced_grid']}",
                      f"cell={row['chem_first_forced_cell']}", file=sys.stderr, flush=True)
    return 1 if failed else 3 if paused else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'init', 'run'))
    parser.add_argument('case', type=Path, help='JSON or YAML case file')
    parser.add_argument('--bin-dir', type=Path, default=ROOT)
    parser.add_argument('--backend', choices=('cpu', 'gpu'))
    parser.add_argument('--devices', metavar='N[,N...]',
                        help='assign independent cases round-robin to visible CUDA devices, one solver per GPU')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='override a fixed solver option, repeatable')
    parser.add_argument('--out-dir', type=Path, help='new run directory, defaults to runs/<case>')
    previous = parser.add_mutually_exclusive_group()
    previous.add_argument('--resume-from', type=Path, help='read per-job checkpoints from a previous batch')
    previous.add_argument('--recover-from', type=Path, help='reuse completed jobs and recover an interrupted batch')
    parser.add_argument('--keep-going', action='store_true', help='continue after a solver failure')
    args = parser.parse_args(argv)
    try:
        path = args.case.resolve()
        jobs = expand(load_spec(path), path, args.bin_dir, args.set, args.backend, args.resume_from)
        assign_devices(jobs, args.devices)
        files = None
        if args.recover_from:
            if args.action == 'init' or any('--restart_load' in job['argv'] for job in jobs):
                raise ValueError('batch recovery cannot be combined with init or explicit restart_load')
            files = recover(args.recover_from.resolve(), jobs)
        if args.action == 'plan':
            print(json.dumps(jobs, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        target = (args.out_dir or Path('runs') / path.stem).resolve()
        if args.action in ('run', 'init') and target.exists():
            raise ValueError(f'output directory already exists: {target}')
        if args.action == 'init':
            for job in jobs:
                job['argv'] += ['--init_only', '1']
        preflight(jobs)
        if args.action == 'check':
            return 0
        return run_batch(jobs, target, path, args.keep_going, files)
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
