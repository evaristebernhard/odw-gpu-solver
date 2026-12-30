"""Compare local CUDA chemistry measurements to static CUDA reactors."""
import math
from pathlib import Path
import re
import tempfile

from rate_gpu_checks import check_append, directions, heat, omega, progress
from reactor_gpu_checks import BIN, HEADER, read
from restart_checks import run


def compare(probe, cell):
    keys = [k for k in cell if k.startswith(('omega_', 'rop_'))]
    assert len(keys) == 66 and [k for k in probe if k.startswith(('omega_', 'rop_'))] == keys
    for pair, reference in zip(directions(probe), directions(cell)):
        for i, (a, b) in enumerate(zip(pair, reference), 1):
            assert math.isclose(a, b, rel_tol=5.e-5, abs_tol=1.e-30), (probe['name'], i, a, b)
    for key in ('T_K', 'Tv_K', 'p_Pa'):
        assert math.isclose(float(probe[key]), float(cell[key]), rel_tol=2.e-6), (key, probe, cell)
    for fn in (omega, progress, heat):
        measured, expected = fn(probe), fn(cell)
        # Stoichiometric cancellation in a net rate can amplify roundoff.
        scale = max(map(abs, expected))
        assert all(math.isfinite(x) for x in measured+expected)
        err = max(abs(x-y) for x, y in zip(measured, expected))
        assert err <= 5.e-5*scale, (probe['name'], probe['step'], fn.__name__, err, scale)


def setup(tmp, dim):
    exe = f'odw{dim}d_gpu'
    grid = '--dx 1e-4' if dim == 2 else '--nx 30 --ny 15 --nz 2 --ov_nz 2'
    z = '' if dim == 2 else ',0.0001'
    opt = (grid+' --chem 1 --mode neq --overset 1 --ov_dx 8e-5 --ov_alpha 0'
           ' --T1 1800 --Tv1 1200 --Ma1 1.2 --theta 0 --out_fmt none '
           '--init_box x=0.0018:0.0022,T=2300,Tv=700,Mach=0,p=88000,phi=0.5 ')
    pts = (f'--point_probe core:0.002,0.0008{z} --point_probe outer:0.0051,0.0015{z} '
           '--point_csv points.csv ')
    run(tmp, exe, opt+'--point_rates 1 --dry_run 1', 'requires --point_probe')
    run(tmp, exe, opt+pts+'--rate_pairs 1 --dry_run 1', 'requires --point_rates 1')
    for extra, error in [('--point_rates on', 'expects 0 or 1'), ('--chem 0', 'requires enabled reactions'),
                         ('--rate_pairs on', 'expects 0 or 1'),
                         ('--vt_only 1', 'requires enabled reactions')]:
        run(tmp, exe, opt+pts+'--point_rates 1 --dry_run 1 '+extra, error)
    sizes = []
    for enabled, pairs in [(0, 0), (1, 0), (1, 1)]:
        log = run(tmp, exe, opt+pts+f'--point_rates {enabled} --rate_pairs {pairs} --dry_run 1')
        sizes.append(int(re.search(r'est_mem_bytes=(\d+)', log)[1]))
    assert sizes[1]-sizes[0] == 2*(9+19+1+19)*8, sizes
    assert sizes[2]-sizes[1] == 2*2*19*8, sizes
    assert not (tmp/'points.csv').exists()
    run(tmp, exe, opt+pts+'--init_only 1')
    plain = read(tmp/'points.csv')
    assert not any(k.startswith(('omega_', 'rop_', 'heat_release_')) for k in plain[0])
    run(tmp, exe, opt+pts+'--init_only 1 --point_rates 1')
    net = read(tmp/'points.csv')
    run(tmp, exe, opt+pts+'--init_only 1 --point_rates 1 --rate_pairs 1')
    data = read(tmp/'points.csv')
    check_append(net, data)
    assert [(q['name'], q['grid']) for q in data] == [('core', 'fg'), ('outer', 'bg')]
    (tmp/'cells.csv').write_text(HEADER+'core,88000,2300,0.5,700\nouter,101325,1800,1,1200\n')
    run(tmp, BIN, '--mode neq --conditions_csv cells.csv --rates 1 --rate_pairs 1 --init_only 1 --out rates.csv')
    ref = read(tmp/'rates.csv')
    assert len(ref) == len(plain) == len(data)
    for row, old, cell in zip(data, plain, ref):
        assert all(row[k] == v for k, v in old.items())
        assert any(progress(cell))
        compare(row, cell)
    assert progress(data[0]) != progress(data[1])
    print(exe, 'static point rates on foreground and background match GPU reactors', flush=True)


if __name__ == '__main__':
    for dim in (2, 3):
        with tempfile.TemporaryDirectory() as directory:
            setup(Path(directory), dim)
