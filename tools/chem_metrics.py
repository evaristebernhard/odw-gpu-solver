"""Shared validation for optional CUDA chemistry fields in perf.json and summary.csv."""
import re

FIRST = ('chem_first_forced_step', 'chem_first_forced_grid', 'chem_first_forced_cell')
CHEM_FIELDS = ('chem_max_substeps', 'chem_strict', 'chem_forced', 'chem_forced_fg', *FIRST)


def chemistry_metrics(values, where, *, csv=False):
    """Preserve exact integer counters. Old and non-reacting runs omit this block."""
    keys = {k for k in CHEM_FIELDS if k in values and not (csv and values[k] == '')}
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
    return out
