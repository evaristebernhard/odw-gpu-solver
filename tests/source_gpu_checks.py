"""One stationary source update, compared across all three CUDA layouts."""
import math
from pathlib import Path
import tempfile

from point_checks import rows
from point_rates_gpu_checks import compare
from restart_checks import run


def check(tmp, condition):
    common = condition + ' --chem 1 --tend 1e-8 --max_steps 1 '
    run(tmp, 'odw0d_gpu', common + '--dt 1e-8 --rates 1 --rate_pairs 1 --out cell.csv')
    start, cell = rows(tmp/'cell.csv')
    if '--T1 300' in condition:
        # Cold NEQ cells still exchange vibrational energy after transport.
        assert float(cell['Tv_K']) < float(start['Tv_K'])
    else:
        assert float(cell['Y_H2']) < float(start['Y_H2'])
    for exe, grid in [('odw2d_gpu', '--dx 3e-4 '), ('odw3d_gpu', '--nx 11 --ny 3 --nz 1 ')]:
        z = ',0.0001' if exe == 'odw3d_gpu' else ''
        opts = (grid+common+'--theta 0 --Ma1 0 --snap 0 --out_fmt none --dt_max 1e-8 '
                '--history_csv whole.csv --history_species 1 '
                f'--point_probe centre:0.003,0.0015{z} --point_csv trace.csv ')
        run(tmp, exe, opts+'--point_rates 1 --rate_pairs 1 --restart_save measured')
        initial, after = rows(tmp/'whole.csv')
        first, last = rows(tmp/'trace.csv')
        compare(first, start)
        compare(last, cell)
        run(tmp, exe, opts+'--restart_save plain')
        assert (tmp/'plain').read_bytes() == (tmp/'measured').read_bytes()
        run(tmp, exe, opts+'--restart_load plain --init_only 1 --point_rates 1 --rate_pairs 1')
        assert rows(tmp/'trace.csv') == [last]
        assert after['step'] == cell['step'] == '1'
        assert float(after['time_s']) == float(cell['time_s']) == 1.e-8
        for key in ('mass_kg', 'E_tot_J', 'element_H_kg', 'element_O_kg', 'element_N_kg'):
            assert math.isclose(float(initial[key]), float(after[key]), rel_tol=2e-11), (exe, key, after)
        for tag in ('min', 'max'):
            def near(key, ref, atol):
                value = float(after[key])
                assert math.isclose(value, float(cell[ref]), rel_tol=2.e-6, abs_tol=atol), (
                    exe, condition, key, value, cell[ref])
            near(f'T_{tag}_K', 'T_K', .005)
            near(f'p_{tag}_Pa', 'p_Pa', .05)
            for name in cell:
                if name.startswith('Y_'):
                    near(name+'_'+tag, name, 1.e-12)
        split = abs(float(cell['T_K']) - float(cell['Tv_K']))
        assert math.isclose(float(after['max_abs_T_Tv_K']), split, abs_tol=.005)
    print('CUDA source, 0D/2D/3D and elemental inventories OK', condition, flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        for inputs in ('--mode eq --T1 2600', '--mode neq --T1 2300 --Tv1 900',
                       '--mode neq --T1 300 --Tv1 900'):
            check(Path(directory), inputs)
