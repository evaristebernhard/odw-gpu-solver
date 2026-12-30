"""Validate flow time step previews and preserve them across batch reports."""
import json
import math

CFL_COMPARE = ('cfl_dt_limit_s', 'cfl_bg_dt_limit_s', 'cfl_fg_dt_limit_s')
CFL_FIELDS = ('cfl_preview', *CFL_COMPARE)


def cfl_metrics(values, where, *, csv=False):
    """The 2D foreground bounds the shared clock. The 3D foreground does not."""
    def require(ok):
        if not ok:
            raise ValueError(f'{where}: inconsistent CUDA CFL preview')

    def integer(v):
        return type(v) is int and 0 <= v < 2**31

    def finite(v):
        try:
            return type(v) in (float, int) and math.isfinite(v)
        except OverflowError:
            return False

    def counter(k):
        v = values.get(k)
        if csv and isinstance(v, str) and v.isdecimal():
            v = int(v)
        require(type(v) is int and v >= 0)
        return v

    fields = {k for k in CFL_FIELDS if k in values and not (csv and values[k] == '')}
    if not fields:
        return {}
    require('cfl_preview' in fields)
    binary = values.get('binary')
    require((csv and binary is None) or binary in ('odw2d_gpu', 'odw3d_gpu'))
    data = values['cfl_preview']
    if csv:
        data = json.loads(data)
    require(isinstance(data, list) and all(isinstance(r, dict) for r in data))
    require([r.get('grid') for r in data] in (['bg'], ['bg', 'fg']))
    loaded, cells = counter('loaded_step'), counter('n_cells')
    out = dict(cfl_preview=data)
    clock = []
    cap = None
    for q in data:
        n, t, cfl = q.get('checked_cells'), q.get('time_s'), q.get('cfl')
        interval, sub = q.get('interval_steps'), q.get('substeps', 1)
        require(integer(q.get('step')) and q['step'] == loaded and integer(n) and n <= cells)
        require(finite(t) and t >= 0 and finite(cfl) and cfl > 0)
        if values.get('final_time') not in ('', None):
            final = float(values['final_time']) if csv else values['final_time']
            require(finite(final) and t <= final)
            if values.get('stop_reason') == 'init_only':
                require(t == final)
        require(integer(interval) and 1 <= interval <= 10 and integer(sub) and sub > 0)
        require(all(q[k] == data[0][k] for k in ('time_s', 'cfl', 'interval_steps')))
        shared = 'substeps' in q
        if q['grid'] == 'bg':
            require(shared and sub == 1)
        elif binary:
            require(shared == (binary == 'odw2d_gpu'))
        if binary == 'odw3d_gpu' or not shared:
            require(interval == 1)
        if not n:
            require(not any(k in q for k in ('dt_limit_s', 'dt_cfl_s', 'dt_max_limited',
                                              'cell', 'limiter', 'x_m', 'y_m', 'z_m')))
            continue
        dt, raw = q.get('dt_limit_s'), q.get('dt_cfl_s')
        require(finite(dt) and finite(raw) and finite(raw*sub) and 0 < dt <= raw*sub)
        require(q.get('dt_max_limited') is (dt < raw*sub))
        if q['dt_max_limited']:
            require(cap is None or cap == dt)
            cap = dt
        require(q.get('limiter') in ('flow', 'fick') and integer(q.get('cell')) and q['cell'] < cells)
        require(all(finite(q.get(k)) for k in ('x_m', 'y_m', 'z_m')))
        out['cfl_'+q['grid']+'_dt_limit_s'] = dt
        if shared:
            clock.append(dt)
    total = sum(q['checked_cells'] for q in data)
    require(total == cells if len(data) == 1 else total <= cells)
    if cap is not None:
        require(all(q.get('dt_limit_s', 0) <= cap for q in data))
    if clock:
        out['cfl_dt_limit_s'] = min(clock)
    for k in fields.intersection(CFL_COMPARE):
        v = float(values[k]) if csv else values[k]
        require(k in out and finite(v) and v == out[k])
    return out
