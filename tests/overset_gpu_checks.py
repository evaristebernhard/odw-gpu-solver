"""CUDA foreground CFL bounds and 2D snapshot independence."""
import math
from pathlib import Path
import re
import tempfile

from reactor_gpu_checks import read
from restart_checks import run

EXE = 'odw2d_gpu'
BASE = ('--dx 1e-4 --overset 1 --ov_dx 8e-5 --ov_alpha 15 --chem 0 --Ma1 0.3 '
        '--theta 0 --T1 600 --dt_max 4e-9 --max_steps 11 --out_fmt none '
        '--init_box x=0.00155:0.0024,y=0.00065:0.00145,T=1100,p=150000,phi=0.1 ')


def cfl(tmp):
    # Each hot disk hits exactly one foreground cell and no background
    # centre. The closed-form NEQ sound speed for N2 gives the expected dt.
    base = ('--dx 1e-4 --mode neq --T1 300 --Ma1 0 --theta 0 --chem 0 --diff 0 '
            '--top_outflow 1 --max_steps 1 --out_fmt none --inflow_mix Y_N2=1 '
            '--cfl 0.1 --history_csv h.csv --overset 1 --ov_dx 5e-5 ')
    gas = 8314.462618/28.0134
    for angle, u, v, mesh, amplitude, local in [
        (0, 0, 0, 0, 0, 0), (15, 380, -200, 30, 8, 0), (15, -120, 95, -10, 0, 1)]:
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        x = .001+.001025*c-.000625*s
        y = .0002+.001025*s+.000625*c
        options = (base+f'--ov_alpha {angle} --move_vy {mesh} --move_amp {amplitude} --move_freq 5000 '
                   f'--init_box cx={x},cy={y},r=2e-6,T=1500,u={u},v={v} --lts {local} '
                   f'--point_probe hot:{x},{y} --point_csv p.csv ')
        result = run(tmp, EXE, options)
        assert 'init_box=1 bg_cells=0 fg_cells=1' in result
        hot, after = read(tmp/'p.csv')
        assert hot['grid'] == 'fg' and round(float(hot['T_K'])) == 1500
        speed = (abs(c*u+s*(v-mesh))+abs(c*(v-mesh)-s*u)
                 + amplitude*(abs(s)+abs(c)) + 2*math.sqrt(1.4*gas*1500))
        expected = 2*.1*5.e-5/speed
        assert math.isclose(float(after['time_s']), expected, rel_tol=2.e-6), (after, expected)
        run(tmp, EXE, options+'--dt_max 1e-9')
        assert float(read(tmp/'h.csv')[-1]['time_s']) == 1.e-9
    # The outer layer is interpolated before the first substep and never
    # advanced. Its initialization must not restrict the foreground dt.
    result = run(tmp, EXE, base+'--ov_alpha 0 --init_box cx=.001025,cy=.000825,r=2e-6,T=1500')
    assert 'init_box=1 bg_cells=0 fg_cells=1' in result
    cold = .1*1.e-4/(2*math.sqrt(1.4*gas*300))
    assert math.isclose(float(read(tmp/'h.csv')[-1]['time_s']), cold, rel_tol=2.e-6)
    # For a uniform low-density state the diffusion limit scales with h^2,
    # so two half-size foreground substeps halve the global interval.
    run(tmp, EXE, base+'--p1 100 --diff 1 --le 0.18')
    mu = 1.458e-6*300**1.5/(300+110.4)
    diffusion = mu/((100/(gas*300))*.72*.18)
    expected = 2*.1*(5.e-5)**2/(4*diffusion)
    assert expected < cold
    assert math.isclose(float(read(tmp/'h.csv')[-1]['time_s']), expected, rel_tol=2.e-6)
    sizes = [int(re.search(r'est_mem_bytes=(\d+)', run(tmp, EXE, base+f'--dry_run 1 --lts {i}'))[1])
             for i in (0, 1)]
    assert sizes[1]-sizes[0] == 60*30*8
    print(EXE, 'foreground acoustic and Fick time steps, rotation, ALE, local storage and fringe exclusion OK',
          flush=True)


def cadence(tmp):
    base = (BASE.replace('--dt_max 4e-9 ', '').replace('--max_steps 11', '--max_steps 9')+
            '--mode neq --turb 2 --diff 1 --noslip 1 --cfl 0.12 --snap 0 ')
    for value in ('0', '-1', '1.5', '11'):
        run(tmp, EXE, base+'--dry_run 1 --cfl_every '+value, '--cfl_every')
    for interval in (1, 3, 4, 10):
        opt = base+f'--cfl_every {interval} '
        first = run(tmp, EXE, opt+'--restart_save whole')
        assert f'cfl_every={interval}' in first
        assert ('CUDA-Graph' in first) == (interval % 2 == 0)
        state = (tmp/'whole').read_bytes()
        run(tmp, EXE, opt+'--nograph 1 --restart_save direct --history_csv steps.csv --history_every 1')
        assert (tmp/'direct').read_bytes() == state
        times = [float(row['time_s']) for row in read(tmp/'steps.csv')]
        assert len(times) == 10
        steps = [b-a for a, b in zip(times, times[1:])]
        for k, dt in enumerate(steps):
            assert math.isclose(dt, steps[k-k%interval], rel_tol=1.e-12)
        if interval < 9:
            assert not math.isclose(steps[interval], steps[0], rel_tol=1.e-7)
        run(tmp, EXE, opt+'--max_steps 5 --restart_save mid')
        run(tmp, EXE, opt+'--restart_load mid --restart_save tail')
        assert (tmp/'tail').read_bytes() == state
        other = 1 if interval != 1 else 2
        run(tmp, EXE, base+f'--cfl_every {other} --restart_load mid --dry_run 1', 'checkpoint model')
    moving = run(tmp, EXE, base+'--move_amp 1 --move_freq 500 --cfl_every 4 --max_steps 1')
    assert 'cfl_every=1' in moving and 'CUDA-Graph' not in moving
    print(EXE, 'CFL interval, odd/even buffer swaps, graph parity and rerun after partial batches OK', flush=True)


def check(tmp, extra):
    base = BASE + extra + ' '
    run(tmp, EXE, base + '--snap 0 --restart_save sparse --history_csv s.csv --history_every 2')
    run(tmp, EXE, base + '--snap 5e-9 --restart_save dense --history_csv d.csv --history_every 2')
    assert (tmp/'s.csv').read_bytes() == (tmp/'d.csv').read_bytes()
    run(tmp, EXE, base + '--snap 5e-9 --restart_save graph --out_fmt tecplot --out recorded')
    assert list(tmp.glob('recorded*_*snap1.dat'))
    run(tmp, EXE, base + '--snap 5e-9 --max_steps 6 --restart_save mid')
    run(tmp, EXE, base + '--snap 0 --restart_load mid --restart_save resumed --nograph 1')
    for path in ('dense', 'graph', 'resumed'):
        assert (tmp/path).read_bytes() == (tmp/'sparse').read_bytes(), (extra, path)
    print(EXE, 'overset history and both checkpoint frames independent of snapshots', extra, flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        cfl(Path(directory))
        cadence(Path(directory))
    for model in ('--mode neq', '--mode eq --turb 2 --diff 1 --noslip 1'):
        with tempfile.TemporaryDirectory() as directory:
            check(Path(directory), model)
