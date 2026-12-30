"""Shared validation for optional CUDA chemistry fields in perf.json and summary.csv."""
import json
import math
import re

FIRST = ('chem_first_forced_step', 'chem_first_forced_grid', 'chem_first_forced_cell')
POLICY = ('chem_max_substeps', 'chem_strict', 'chem_forced', 'chem_forced_fg', *FIRST)
PREVIEW = ('chem_preview', 'chem_preview_split', 'chem_preview_min_dt_s')
CHEM_FIELDS = POLICY + PREVIEW


def _preview(values, where, csv):
    """Keep both grid records and derive scalar metrics for case comparisons."""
    data = values['chem_preview']
    if csv:
        data = json.loads(data)

    def require(ok):
        if not ok:
            raise ValueError(f'{where}: inconsistent chemistry preview')

    def finite(x):
        try:
            return type(x) in (float, int) and math.isfinite(x)
        except OverflowError:
            return False

    def integer(x):
        return type(x) is int and 0 <= x < 2**31

    require(isinstance(data, list) and 1 <= len(data) <= 2 and all(isinstance(r, dict) for r in data))
    reactor = values.get('binary') == 'odw0d_gpu'
    grids = [r.get('grid') for r in data]
    require(grids == ['reactor'] if reactor else grids in (['bg'], ['bg', 'fg']))
    count = int(values['n_cells'])
    loaded = int(values['loaded_step'])
    estimates = []
    for r in data:
        dt = r.get('trial_dt_s')
        require(finite(dt) and dt > 1.e-18 and dt == data[0]['trial_dt_s'])
        require(integer(r.get('step')) and r['step'] == loaded)
        active, cold, zero, split = (r.get(k) for k in
                                     ('active_cells', 'cold_cells', 'zero_rate_cells', 'split_cells'))
        require(all(integer(x) for x in (active, cold, zero, split)) and split + cold + zero <= active)
        if active == cold + zero:
            require(not any(k in r for k in ('min_substep_s', 'species', 'cell', 'reactor_id', 'x_m', 'y_m', 'z_m')))
            continue
        estimate = r.get('min_substep_s')
        require(finite(estimate) and estimate > 0 and bool(split) == (dt-estimate > 1.e-18))
        require(integer(r.get('cell')) and r['cell'] < count)
        if 'species' in r:
            require(isinstance(r['species'], str) and r['species'])
        if reactor:
            require(isinstance(r.get('reactor_id'), str) and r['reactor_id'])
        else:
            require(all(finite(r.get(k)) for k in ('x_m', 'y_m', 'z_m')))
        estimates.append(estimate)
    cells = sum(r['active_cells'] for r in data)
    require(cells == count if len(data) == 1 else cells <= count)
    out = dict(chem_preview=data, chem_preview_split=sum(r['split_cells'] for r in data))
    if estimates:
        out['chem_preview_min_dt_s'] = min(estimates)
    for key in PREVIEW[1:]:
        if key in values and values[key] != '':
            value = float(values[key]) if csv else values[key]
            require(key in out and finite(value) and value == out[key])
    return out


def chemistry_metrics(values, where, *, csv=False):
    """Preserve exact integer counters. Old and non-reacting runs omit this block."""
    keys = {k for k in POLICY if k in values and not (csv and values[k] == '')}
    preview = {k for k in PREVIEW if k in values and not (csv and values[k] == '')}
    if preview and ('chem_preview' not in preview or not keys):
        raise ValueError(f'{where}: incomplete chemistry preview')
    if not keys:
        return {}

    def integer(key):
        value = values.get(key)
        if csv and isinstance(value, str) and re.fullmatch(r'[0-9]+', value):
            value = int(value)
        if type(value) is not int or value < 0:
            raise ValueError(f'{where}: invalid {key}')
        return value

    limit = integer('chem_max_substeps')
    strict = values.get('chem_strict')
    if csv and strict in ('True', 'False'):
        strict = strict == 'True'
    total = integer('chem_forced')
    if not 0 < limit < 2**31 or type(strict) is not bool or (strict and total) or total >= 2**64:
        raise ValueError(f'{where}: inconsistent chemistry substep policy')
    out = dict(chem_max_substeps=limit, chem_strict=strict, chem_forced=total)
    reactor = values.get('binary') == 'odw0d_gpu'
    fg = 0
    if not reactor:
        fg = integer('chem_forced_fg')
        if fg > total:
            raise ValueError(f'{where}: invalid chem_forced_fg')
        out['chem_forced_fg'] = fg
    if total:
        step = integer(FIRST[0])
        grid = values.get(FIRST[1])
        cell = integer(FIRST[2])
        if (not 0 < step < 2**31 or cell >= 2**31 or grid not in (('reactor',) if reactor else ('bg', 'fg'))
                or (grid == 'fg' and not fg) or (grid == 'bg' and fg == total)
                or ('steps' in values and not integer('steps'))
                or ('final_step' in values and step > integer('final_step'))
                or ('n_cells' in values and cell >= integer('n_cells'))):
            raise ValueError(f'{where}: invalid first forced chemistry step')
        out.update(zip(FIRST, (step, grid, cell)))
    if keys != set(out):
        raise ValueError(f'{where}: unexpected chemistry substep fields')
    if preview:
        integer('n_cells')
        integer('loaded_step')
        out.update(_preview(values, where, csv))
    return out
