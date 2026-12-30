#!/usr/bin/env python3
"""Build an offline HTML or JSON report from one solver output directory or case batch."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .chem_metrics import chemistry_metrics
    from .cfl_metrics import CFL_COMPARE, cfl_metrics
else:
    from chem_metrics import chemistry_metrics
    from cfl_metrics import CFL_COMPARE, cfl_metrics

LOGS = {'history': 'history.csv', 'points': 'points.csv', 'surfaces': 'surfaces.csv', 'heat': 'heat.csv'}
LABELS = {'step', 'time_s', 'name', 'kind', 'grid', 'cell', 'axis'}
NUMERIC = ('n_cells', 'steps', 'final_time', 'wall_s', 'ms_per_step', 'mcups',
           'est_mem_mb', 'loaded_step', 'final_step')
CASE_ID = re.compile(r'case-[0-9]{4,}')
SNAP = re.compile(r'flow_(?:neq|eq)_(?:init|snap([0-9]+))\.dat')
ZONE = re.compile(r'ZONE T="([^"]+)", I=(\d+), J=(\d+), DATAPACKING=POINT, SOLUTIONTIME=(\S+)')
HEAT_COUNTS = ('active_cells', 'heating_cells', 'cooling_cells')
HEAT_POWER = ('heat_release_W', 'heat_positive_W', 'heat_negative_W')
HEAT_EXTREMA = {side: [f'heat_release_{side}_W_m3', *(f'{side}_{k}' for k in
                      ('cell', 'x_m', 'y_m', 'z_m', 'T_K', 'Tv_K'))] for side in ('max', 'min')}
HEAT_COLUMNS = ['grid', *HEAT_COUNTS, 'volume_m3', *HEAT_POWER, *HEAT_EXTREMA['max'], *HEAT_EXTREMA['min']]
HEAT_BATCH = {f'heat_{grid}_{k}' for grid in ('bg', 'fg') for k in ('W', 'max_W_m3', 'min_W_m3')}


def number(text, where):
    try:
        value = float(text)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{where}: expected a number') from None
    if not math.isfinite(value):
        raise ValueError(f'{where}: non-finite value')
    return value


def read_csv(path, required):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or '' in fields or not set(required).issubset(fields):
            raise ValueError(f'{path}: invalid columns, expected {", ".join(required)}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'{path}:{reader.line_num}: incomplete row')
            yield row, f'{path}:{reader.line_num}'


class Envelope:
    """Bounded min/max intervals, preserving the original timestamps of both extrema."""
    def __init__(self, limit):
        self.bins = []
        self.bucket = 1
        self.limit = (limit-2)//2
        self.count = 0
        self.first = self.last = None

    @staticmethod
    def combine(a, b):
        return (a[0] if a[0][2] <= b[0][2] else b[0],
                a[1] if a[1][2] >= b[1][2] else b[1])

    def append(self, sample):
        if not self.count:
            self.first = sample
        self.last = sample
        if self.count % self.bucket:
            self.bins[-1] = self.combine(self.bins[-1], (sample, sample))
        else:
            self.bins.append((sample, sample))
        self.count += 1
        if len(self.bins) > self.limit:
            self.bins = [self.combine(a, b) for a, b in zip(self.bins[::2], self.bins[1::2])] + (
                [self.bins[-1]] if len(self.bins) % 2 else [])
            self.bucket *= 2

    def samples(self):
        return sorted({self.first, self.last, *(value for pair in self.bins for value in pair)})


def heat_rows(path):
    """Read complete grid pairs and keep blank extrema off empty-grid traces."""
    required = ['step', 'time_s', *HEAT_COLUMNS]
    reactions = previous = paired = None
    for row, where in read_csv(path, required):
        if reactions is None:
            reactions = set(row) - set(required)
            if reactions != {f'heat_release_{i+1}_W' for i in range(len(reactions))}:
                raise ValueError(f'{where}: invalid reaction power columns')
        grid = row['grid']
        stamp = row['step'], row['time_s']
        if grid == 'bg':
            if previous is not None:
                if paired:
                    raise ValueError(f'{where}: missing foreground grid')
                paired = False
            previous = stamp
        elif grid == 'fg' and previous == stamp and paired is not False:
            previous, paired = None, True
        else:
            raise ValueError(f'{where}: unexpected heat grid or sample time')
        if not all(row[k].isascii() and row[k].isdigit() and int(row[k]) <= 2147483647 for k in HEAT_COUNTS):
            raise ValueError(f'{where}: invalid cell counts')
        active, heating, cooling = (int(row[k]) for k in HEAT_COUNTS)
        if heating + cooling > active:
            raise ValueError(f'{where}: overlapping heating and cooling counts')
        for fields in HEAT_EXTREMA.values():
            if not active:
                if any(row[k] for k in fields):
                    raise ValueError(f'{where}: extrema on an empty grid')
                for k in fields:
                    del row[k]
            elif not row[fields[1]].isascii() or not row[fields[1]].isdigit() or int(row[fields[1]]) > 2147483647:
                raise ValueError(f'{where}: invalid extremum cell')
        for k in row.keys() - LABELS:
            row[k] = number(row[k], where + ' ' + k)
        volume = row['volume_m3']
        if volume < 0 or bool(volume) != bool(active):
            raise ValueError(f'{where}: invalid active volume')
        net, pos, neg = (row[k] for k in HEAT_POWER)
        if pos < 0 or neg > 0 or (not heating and pos) or (not cooling and neg):
            raise ValueError(f'{where}: inconsistent signed power')
        if abs((pos + neg) - net) > 1.e-9 * max(pos, -neg):
            raise ValueError(f'{where}: inconsistent net power')
        if reactions:
            # Scale before summing. Large positive and negative powers can
            # cancel, even when the net heat release is almost zero.
            scale = max(pos, -neg, *(abs(row[k]) for k in reactions))
            if (not active and scale) or (scale and abs(math.fsum(row[k]/scale for k in reactions)
                                                       - net/scale) > 1.e-9 * len(reactions)):
                raise ValueError(f'{where}: inconsistent reaction power')
        if active:
            hi, lo = row['heat_release_max_W_m3'], row['heat_release_min_W_m3']
            if (hi < lo or (hi > 0) != bool(heating) or (lo < 0) != bool(cooling)
                    or (hi < 0) != (cooling == active) or (lo > 0) != (heating == active)
                    or min(row[k] for fields in HEAT_EXTREMA.values() for k in fields[-2:]) <= 0):
                raise ValueError(f'{where}: inconsistent heat release extrema')
        yield row, where
    if paired and previous is not None:
        raise ValueError(f'{path}: missing final foreground grid')


def record_heat_extrema(group, row, step, t):
    # Store the entire record before downsampling. A cell index retained by
    # its own min/max envelope need not be the location of peak heat release.
    if not row['active_cells']:
        return
    peaks = group.setdefault('extrema', {})
    for side, keys in HEAT_EXTREMA.items():
        q = row[keys[0]]
        if side in peaks:
            old = peaks[side][keys[0]]
            if (q <= old if side == 'max' else q >= old):
                continue
        peaks[side] = {'step': step, 'time_s': t, **{k: row[k] for k in keys}}


def traces(path, kind, limit, selected=None, reactor_ids=None):
    required = ['step', 'time_s']
    if kind == 'points':
        required += ['name', 'grid', 'cell', 'x_m', 'y_m', 'z_m']
    elif kind == 'surfaces':
        required += ['name', 'kind', 'axis']
    elif kind == 'reactors':
        required += ['id', 'T_K', 'Tv_K', 'p_Pa', 'rho_kg_m3', 'rhoE_J_m3', 'rhoEv_J_m3',
                     'T0_K', 'Tv0_K', 'p0_Pa', 'mass_rel_change', 'substep_cap_hits', 'ignition_s']
    groups = {}
    rows = heat_rows(path) if kind == 'heat' else read_csv(path, required)
    for row, where in rows:
        if kind == 'heat':
            name = row['grid']
        elif kind == 'reactors':
            name = row.pop('id')
            if reactor_ids is not None:
                reactor_ids.setdefault(name, len(reactor_ids))
            if selected and name not in selected:
                continue
            row['T_minus_Tv_K'] = number(row['T_K'], where) - number(row['Tv_K'], where)
            row['delta_T_K'] = number(row['T_K'], where) - number(row['T0_K'], where)
        else:
            name = row.get('name', 'domain')
        tag = row.get('kind', kind)
        if not name or not tag or not row['step'].isdigit():
            raise ValueError(f'{where}: invalid name, kind or step')
        step = int(row['step'])
        t = number(row['time_s'], where)
        group = groups.setdefault((tag, name), {'name': name, 'kind': tag, 'n': 0, 'values': {}})
        # A continuation can extend the step that originally hit --tend.
        # Only the first nonzero step may occur twice, at distinct times.
        extended = kind != 'reactors' and group['n'] == 1 and step > 0 and step == group['step']
        if t < 0 or (group['n'] and ((step <= group['step'] and not extended) or t <= group['t'])):
            raise ValueError(f'{where}: invalid sample order for {name} at step {step}, time {t}')
        if kind == 'points':
            if row['grid'] not in ('bg', 'fg') or not row['cell'].isdigit():
                raise ValueError(f'{where}: invalid point location')
            if group['n'] and (group['cell'] != int(row['cell']) or group['grid'] != row['grid']):
                raise ValueError(f'{where}: point changed cell')
            group.update(grid=row['grid'], cell=int(row['cell']))
        if kind == 'surfaces':
            group['axis'] = row['axis']
        if kind == 'reactors':
            if not row['substep_cap_hits'].isdigit() or int(row['substep_cap_hits']) > step:
                raise ValueError(f'{where}: invalid substep count')
            if row['ignition_s'] and not 0 <= number(row['ignition_s'], where) <= t:
                raise ValueError(f'{where}: invalid temperature-rise time')
        group.update(n=group['n']+1, step=step, t=t)
        if kind == 'heat':
            record_heat_extrema(group, row, step, t)
        for key, value in row.items():
            if key in LABELS:
                continue
            if value == '' and kind == 'surfaces':
                continue  # e.g. wall forces are unavailable on inlet planes
            if value == '' and kind == 'reactors' and key == 'ignition_s':
                continue
            v = value if kind == 'heat' else number(value, where + ' ' + key)
            if key not in group['values']:
                group['values'][key] = Envelope(limit)
            group['values'][key].append((step, t, v))
    if selected:
        missing = selected - {name for tag, name in groups}
        if missing:
            raise ValueError(f'{path}: unknown reactor ids {sorted(missing)}')
    if not groups:
        raise ValueError(f'{path}: missing data rows')
    for group in groups.values():
        if not group['values']:
            raise ValueError(f'{path}: missing measured fields')
        group['values'] = {k: v.samples() for k, v in group['values'].items()}
    return list(groups.values())


def field_zones(path, limit):
    # Read our ASCII 2D ordered zones row by row, retaining a regular subset of
    # cell centers for large snapshots. Never load the full file into memory.
    zones = []
    with path.open(encoding='utf-8') as f:
        if f.readline().strip() != 'TITLE = "ODW 2D"':
            raise ValueError(f'{path}: expected an ODW 2D Tecplot snapshot')
        names = re.findall(r'"([^"]+)"', f.readline())
        if names[:2] != ['X', 'Y'] or len(names) < 3 or len(names) != len(set(names)):
            raise ValueError(f'{path}: invalid field names')
        for line in f:
            if not line.strip():
                continue
            match = ZONE.fullmatch(line.strip())
            if not match or len(zones) >= 2:
                raise ValueError(f'{path}: invalid zone')
            name, nx, ny, t = match.groups()
            nx, ny = int(nx), int(ny)
            if not (0 < nx*ny < 2**53):
                raise ValueError(f'{path}: invalid dimensions')
            stride = max(1, math.ceil(math.sqrt(nx*ny/limit)))
            while ((nx+stride-1)//stride) * ((ny+stride-1)//stride) > limit:
                stride = max(stride+1, math.ceil(max(nx, ny)/limit), math.ceil(stride*1.05))
            values = {key: [] for key in names}
            for cell in range(nx*ny):
                line = f.readline()
                if not line:
                    raise ValueError(f'{path}: truncated zone {name}')
                if (cell % nx) % stride or (cell // nx) % stride:
                    continue
                raw = line.split()
                if len(raw) != len(names):
                    raise ValueError(f'{path}: wrong column count at cell {cell}')
                for field, token in zip(names, raw):
                    v = number(token, f'{path}: {field} at {cell}')
                    values[field].append(float(f'{v:.9g}'))
            zones.append({'name': name, 'grid': 'fg' if zones else 'bg', 'time': number(t, path),
                          'nx': nx, 'ny': ny, 'stride': stride, 'values': values})
    if not zones:
        raise ValueError(f'{path}: no field zones')
    return zones


def safe_file(folder, name):
    item = folder / name
    if item.is_symlink():
        raise ValueError(f'{item}: refusing to follow a linked report input')
    return item if item.is_file() else None


def mesh_quality(blocks, where, cell_count):
    """Validate solver metrics and zero-based IDs before embedding a report."""
    if not isinstance(blocks, list) or len(blocks) not in (1, 2):
        raise ValueError(f'{where}: expected one or two mesh blocks')
    results = []
    for name, block in zip(('bg', 'fg'), blocks):
        if not isinstance(block, dict) or block.get('grid') != name or block.get('dimension') not in (2, 3):
            raise ValueError(f'{where}: invalid mesh block {name}')
        out = {'grid': name, 'dimension': block['dimension']}
        for key in ('cells', 'boundary_faces', 'interior_faces', 'min_h_cell', 'max_closure_cell',
                    'max_nonorth_owner', 'max_nonorth_neighbour', 'max_ratio_owner', 'max_ratio_neighbour'):
            if type(block.get(key)) is not int:
                raise ValueError(f'{where}: invalid integer {key}')
            out[key] = block[key]
        if out['cells'] < 1 or out['boundary_faces'] < 0 or out['interior_faces'] < 0:
            raise ValueError(f'{where}: invalid mesh counts')
        for key in ('min_h_cell', 'max_closure_cell', 'max_nonorth_owner', 'max_nonorth_neighbour',
                    'max_ratio_owner', 'max_ratio_neighbour'):
            absent = not out['interior_faces'] and not key.endswith('_cell')
            if not (out[key] == -1 if absent else 0 <= out[key] < out['cells']):
                raise ValueError(f'{where}: invalid cell index {key}')
        for key in ('total_measure', 'min_measure', 'max_measure', 'min_h_m', 'max_closure_rel',
                    'max_nonorth_deg', 'max_cell_ratio'):
            out[key] = number(block.get(key), where)
        if not (0 < out['min_measure'] <= out['max_measure'] <= out['total_measure']
                and out['min_h_m'] > 0 and out['max_closure_rel'] >= 0
                and 0 <= out['max_nonorth_deg'] <= 180 and out['max_cell_ratio'] >= 1):
            raise ValueError(f'{where}: invalid mesh quality')
        results.append(out)
    if len({b['dimension'] for b in results}) != 1 or (
            cell_count is not None and sum(b['cells'] for b in results) != cell_count):
        raise ValueError(f'{where}: inconsistent mesh blocks')
    return results


def add_heat(entry, path, points):
    groups = entry['heat'] = traces(path, 'heat', points)
    for g in groups:
        prefix = 'heat_' + g['name'] + '_'
        entry[prefix + 'W'] = g['values']['heat_release_W'][-1][2]
        for side, record in g.get('extrema', {}).items():
            entry[prefix + side + '_W_m3'] = record[HEAT_EXTREMA[side][0]]


def read_results(folder, entry, points, cells):
    perf = safe_file(folder, 'perf.json')
    if perf:
        data = json.loads(perf.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError(f'{perf}: invalid metrics')
        entry['solver'] = Path(str(data.get('binary', ''))).name
        set_metrics(entry, data, perf)
        if 'mesh_quality' in data:
            entry['quality'] = mesh_quality(data['mesh_quality'], perf, entry.get('n_cells'))
    for key, filename in LOGS.items():
        path = safe_file(folder, filename)
        if path and key == 'heat':
            add_heat(entry, path, points)
        elif path:
            entry[key] = traces(path, key, points)
    if cells:
        files = [(int(match.group(1) or -1), item.name)
                 for item in folder.iterdir() if (match := SNAP.fullmatch(item.name))]
        if files:
            path = safe_file(folder, max(files)[1])
            if path:
                entry['zones'] = field_zones(path, cells)


def set_metrics(entry, values, where, *, csv=False):
    source = dict(values, binary=entry['solver']) if csv and 'solver' in entry else values
    cfl = cfl_metrics(source, where, csv=csv)
    if any(key in entry and entry[key] != value for key, value in cfl.items()):
        raise ValueError(f'{where}: CFL diagnostics disagree with summary')
    entry.update(cfl)
    chemistry = chemistry_metrics(values, where, csv=csv)
    if any(key in entry and entry[key] != value for key, value in chemistry.items()):
        raise ValueError(f'{where}: chemistry diagnostics disagree with summary')
    entry.update(chemistry)
    if values.get('device_id') not in (None, ''):
        ordinal = str(values['device_id'])
        if not re.fullmatch(r'[0-9]+', ordinal):
            raise ValueError(f'{where}: invalid device_id')
        entry['device_id'] = int(ordinal)
    if values.get('gpu_name'):
        entry['gpu_name'] = str(values['gpu_name'])
    if values.get('compute_capability'):
        capability = str(values['compute_capability'])
        if not re.fullmatch(r'[0-9]+\.[0-9]+', capability):
            raise ValueError(f'{where}: invalid compute_capability')
        entry['compute_capability'] = capability
    for k in NUMERIC:
        if k in values and values[k] != '':
            v = number(values[k], where)
            if v < 0 or (k in ('n_cells', 'steps', 'loaded_step', 'final_step') and not v.is_integer()):
                raise ValueError(f'{where}: invalid {k}')
            entry[k] = v
    if values.get('stop_reason'):
        entry['reason'] = str(values['stop_reason'])


def batch_cases(folder, summary, previous):
    entries = {}
    manifest = safe_file(folder, 'manifest.json')
    if manifest:
        obj = json.loads(manifest.read_text(encoding='utf-8'))
        if not isinstance(obj, dict) or not isinstance(obj.get('jobs'), list):
            raise ValueError(f'{manifest}: invalid manifest')
        for job in obj['jobs']:
            ident = job.get('id') if isinstance(job, dict) else None
            if not isinstance(ident, str) or not CASE_ID.fullmatch(ident) or ident in entries:
                raise ValueError(f'{manifest}: invalid case id')
            sweep = job.get('sweep', {})
            if not isinstance(sweep, dict):
                raise ValueError(f'{manifest}: invalid sweep parameters')
            entries[ident] = {'id': ident, 'status': 'pending',
                              'params': {key: str(value) for key, value in sweep.items()}}
            argv = job.get('argv')
            if isinstance(argv, list) and argv and isinstance(argv[0], str):
                binary = Path(argv[0]).name
                if binary in ('odw2d_gpu', 'odw3d_gpu'):
                    entries[ident]['solver'] = binary
    seen = set()
    for row, where in read_csv(summary, ['id', 'status']):
        ident = row['id']
        if not CASE_ID.fullmatch(ident) or ident in seen or (manifest and ident not in entries):
            raise ValueError(f'{where}: invalid case id')
        seen.add(ident)
        if row['status'] not in ('ok', 'reused', 'paused', 'failed'):
            raise ValueError(f'{where}: invalid case status')
        params = {k[6:]: v for k, v in row.items() if k.startswith('param_')}
        entry = {'id': ident, 'status': row['status'], 'params': params}
        if solver := entries.get(ident, {}).get('solver'):
            entry['solver'] = solver
        entries[ident] = entry
        set_metrics(entry, row, where, csv=True)
        if row['status'] == 'reused':
            # Reused results can reside outside this batch. Only follow an
            # explicit user-supplied root, never arbitrary paths from CSV.
            if previous is not None:
                result = Path(row.get('result_dir', ''))
                if result.is_absolute() and result.name == ident:
                    directory = result.resolve()
                    if directory.is_relative_to(previous) and directory.is_dir():
                        entry['folder'] = directory
        else:
            directory = folder / ident
            if not directory.is_symlink() and directory.is_dir():
                entry['folder'] = directory
    if not entries:
        raise ValueError(f'{summary}: no cases')
    return list(entries.values())


def collect(folder, title=None, points=512, cells=24000, previous=None, reactors=None, reactor_perf=None):
    if points < 6 or cells < 0:
        raise ValueError('--max-points must be at least 6 and --max-cells must be non-negative')
    if folder.is_file() and folder.suffix.lower() == '.csv':
        with folder.open(encoding='utf-8-sig', newline='') as f:
            columns = next(csv.reader(f, strict=True), [])
        if 'grid' in columns and 'heat_release_W' in columns:
            if reactors or reactor_perf:
                raise ValueError('--reactor-id and --reactor-perf require a GPU reactor CSV input')
            item = {'id': folder.stem, 'params': {}, 'status': 'ok'}
            add_heat(item, folder, points)
            last = item['heat'][0]
            item.update(final_step=last['step'], final_time=last['t'])
            return {'title': title or folder.stem, 'cases': [item], 'points_limit': points}
        ids = {} if reactor_perf else None
        groups = traces(folder, 'reactors', points, set(reactors or ()), ids)
        if len({(g['step'], g['t'], g['n']) for g in groups}) != 1:
            raise ValueError(f'{folder}: reactor records do not share a common endpoint and sample count')
        last = groups[0]
        item = {'id': folder.stem, 'params': {}, 'status': 'ok', 'solver': 'odw0d_gpu',
                'reactors': groups, 'n_cells': len(groups), 'final_step': last['step'], 'final_time': last['t']}
        if reactor_perf:
            perf = json.loads(reactor_perf.read_text(encoding='utf-8'))
            if (not isinstance(perf, dict) or perf.get('binary') != 'odw0d_gpu'
                    or perf.get('n_cells') != len(ids) or perf.get('loaded_step') != 0
                    or perf.get('final_step') != last['step'] or perf.get('final_time') != last['t']):
                raise ValueError(f'{reactor_perf}: reactor count or endpoint mismatch')
            set_metrics(item, perf, reactor_perf)
            for record in item.get('chem_preview', []):
                if 'cell' in record and ids.get(record['reactor_id']) != record['cell']:
                    raise ValueError(f'{reactor_perf}: reactor preview id mismatch')
        elif not last['step']:
            item['reason'] = 'init_only'
        return {'title': title or folder.stem, 'cases': [item], 'points_limit': points}
    if reactors or reactor_perf:
        raise ValueError('--reactor-id and --reactor-perf require a GPU reactor CSV input')
    if not folder.is_dir():
        raise ValueError(f'{folder}: no such directory')
    summary = safe_file(folder, 'summary.csv')
    if summary:
        cases = batch_cases(folder, summary, previous)
    else:
        cases = [{'id': folder.name, 'params': {}, 'status': 'ok', 'folder': folder}]
    for item in cases:
        directory = item.pop('folder', None)
        if directory is None:
            continue
        if item['status'] == 'failed':
            continue  # interrupted logs can end in incomplete records
        read_results(directory, item, points, cells)
        if not summary and not any(k in item for k in (*LOGS, 'solver', 'zones')):
            raise ValueError(f'{folder}: no recognized solver results')
        if item.get('reason') in ('stop_file', 'wall_limit_s'):
            item['status'] = 'paused'
    return {'title': title or folder.name, 'cases': cases, 'points_limit': points}


def render(report, html):
    data = json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    if not html:
        return data + '\n'
    # Embed inert JSON, including names supplied by the user. Prevent the HTML
    # parser from treating any data as markup or a closing script tag.
    data = data.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    return template.replace('/*ODW_REPORT_DATA*/', data)


def select_view(data, view, field):
    if field and not view:
        raise ValueError('--field requires --view')
    if not view:
        return
    jobs = data['cases']
    if view in ('quality', 'chem_preview', 'cfl_preview'):
        if field or not jobs[0].get(view):
            raise ValueError(f'--view {view} requires saved diagnostics and takes no --field')
        data['view'] = view
        return
    if view == 'cases':
        keys = {'n_cells', 'final_step', 'final_time', 'wall_s', 'ms_per_step', 'mcups', 'est_mem_mb',
                'chem_forced', 'chem_forced_fg', 'chem_preview_split', 'chem_preview_min_dt_s',
                *CFL_COMPARE, *HEAT_BATCH}
        available = {k for k in keys if len(jobs) > 1 and any(k in job for job in jobs)}
    else:
        available = {key for group in jobs[0].get(view, []) for key in group['values']}
        if view == 'zones':
            available -= {'X', 'Y'}
    if not available or (field and field not in available):
        raise ValueError(f'unavailable initial view or field, choices for {view} are {sorted(available)}')
    data['view'] = view
    if field:
        data['field'] = field


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='batch or solver output directory, GPU reactor or heat CSV')
    parser.add_argument('--reactor-id', action='append', help='select an id from a GPU reactor CSV, repeatable')
    parser.add_argument('--reactor-perf', type=Path, help='include the matching GPU reactor perf.json for all rows')
    parser.add_argument('-o', '--output', type=Path, required=True, help='new .html or .json file')
    parser.add_argument('--title', help='display title (defaults to the input directory name)')
    parser.add_argument('--view', choices=('zones', 'points', 'surfaces', 'history', 'quality', 'cases',
                                            'reactors', 'chem_preview', 'cfl_preview', 'heat'),
                        help='initial tab for the first case')
    parser.add_argument('--field', help='initial variable in --view, e.g. p_Pa for points')
    parser.add_argument('--max-points', type=int, default=512, help='sample limit per signal, including extrema')
    parser.add_argument('--max-cells', type=int, default=24000, help='per-zone display limit, 0 skips Tecplot')
    parser.add_argument('--reused-root', type=Path, help='also read reused cases contained under this directory')
    args = parser.parse_args(argv)
    try:
        suffix = args.output.suffix.lower()
        if suffix not in ('.json', '.html'):
            raise ValueError('output must end in .html or .json')
        data = collect(args.folder.resolve(), args.title, args.max_points, args.max_cells,
                       args.reused_root.resolve() if args.reused_root else None, args.reactor_id, args.reactor_perf)
        select_view(data, args.view, args.field)
        result = render(data, suffix == '.html')
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(result)
    except (OSError, ValueError, csv.Error) as exc:
        print(f'odw_report: {exc}', file=sys.stderr)
        return 1
    print(f"{len(data['cases'])} case(s) written to {args.output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
