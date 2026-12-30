"""CUDA interior diffusion checks. All advances are short and chemistry-free."""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import tempfile

from inspect_checks import HEADER, CLOCK
from point_checks import rows
from restart_checks import ROOT, run

EXE = 'odw3d_gpu'
CLOSED = ('--bc inlet:slip_wall --bc outlet:slip_wall --bc top:slip_wall '
          '--Ma1 0 --theta 0 --phi 0.35 --T1 850 --p1 101325 --chem 0 --snap 0 '
          '--init_box x=0:0.003,phi=1.8 --out_fmt none ')
GRID = '--nx 10 --ny 2 --nz 1 '
NEQ = '--mode neq --Tv1 1500 '
LOG = '--history_csv h.csv --history_species 1 --perf_json perf.json --restart_save state '


def setup(tmp):
    base = GRID + CLOSED + NEQ + '--dry_run 1 '
    for option, error in [('--diff 2', 'expects 0 or 1'), ('--diff 1 --sct 1', 'requires'),
                          ('--diff 1 --turb 2 --sct 0', 'positive Schmidt'),
                          ('--diff 1 --le nan', '--le')]:
        run(tmp, EXE, base+option, error)
    plans = [run(tmp, EXE, base+'--diff '+str(d)) for d in (0, 1)]
    memory = [int(re.search(r'est_mem_bytes=(\d+)', p).group(1)) for p in plans]
    faces = int(re.search(r' faces=(\d+)', plans[0]).group(1))
    assert memory[1]-memory[0] == 16*faces, memory
    assert 'Fick-Diff' in plans[1] and 'Fick-Diff' not in plans[0]
    opt = GRID + CLOSED + NEQ + '--turb 2 --diff 1 --le 0.7 --sct 0.85 '
    run(tmp, EXE, opt + '--init_only 1 --restart_save initial')
    run(tmp, EXE, opt + '--restart_load initial --dry_run 1')
    for changed in ('--le 0.75', '--sct 0.7'):
        run(tmp, EXE, opt + '--restart_load initial --dry_run 1 '+changed, 'model or time stepping')
    run(tmp, EXE, base + '--turb 2 --restart_load initial', 'model or time stepping')
    print(EXE, 'Fick CLI, geometry storage and restart parameters OK', flush=True)


def state(tmp, cell):
    data = (tmp/'state').read_bytes()
    record = struct.unpack_from('=14d', data, HEADER.size+CLOCK.size+8*14*cell)
    return [record[i] for i in (0, 2, 8, 12, 13)]


def expected(le, dt, transverse=False):
    # Two quiescent mixtures at equal T and p on a uniform Cartesian grid.
    # At the common face the first-order diffusion rate has a closed form.
    weights = (2.01588, 31.9988, 28.0134)
    def y(phi):
        m = (2*phi*weights[0], weights[1], 3.76*weights[2])
        return [v/sum(m) for v in m]
    a, b = y(1.8), y(.35)
    temp, tv, ref, dx = 850., 1500., 298.15, .006/10
    mu = 1.716e-5*(temp/273.15)**1.5*383.55/(temp+110.4)
    raw = [(r-l)*mu*dt/(.72*(le or num)*dx**2)
           for l, r, num in zip(a, b, (.30, 1.11, 1.))]
    # On the transverse face both cells have the rich composition. This
    # changes the correction velocity even though the gradient is shared.
    fractions = a if transverse else [.5*(l+r) for l, r in zip(a, b)]
    change = [v-yf*sum(raw) for yf, v in zip(fractions, raw)]
    # Approximate the reference enthalpies of H2, O2 and N2 by zero.
    energy = vibrational = 0.
    for mass, w, theta in zip(change, weights, (6332., 2273., 3395.)):
        gas = 8314.462618/w
        def ev(t):
            return gas*theta/math.expm1(theta/t)
        energy += mass*(3.5*gas*(temp-ref) + ev(tv)-ev(ref))
        vibrational += mass*ev(tv)
    return [*change, energy, vibrational]


def conserved(tmp):
    h = rows(tmp/'h.csv')
    assert len(h) > 1
    for row in h[1:]:
        for key in ('mass_kg', 'mass_H2_kg', 'mass_O2_kg', 'mass_N2_kg', 'E_tot_J'):
            assert math.isclose(float(row[key]), float(h[0][key]), rel_tol=2e-12), (key, row, h[0])
        for key in row:
            if key.startswith('Y_') and not key.endswith('_cell'):
                assert 0 <= float(row[key]) <= 1, (key, row[key])
    return h


def face_rates(tmp):
    dt = 1e-11
    base = GRID + CLOSED + NEQ + LOG + f'--order 1 --max_steps 1 --dt_max {dt} '
    run(tmp, EXE, base + '--diff 0')
    reference = state(tmp, 4)
    for le in (0, 1):
        run(tmp, EXE, base + f'--diffusion 1 --lewis {le}')
        conserved(tmp)
        got = [v-r for v, r in zip(state(tmp, 4), reference)]
        target = expected(le, dt)
        for v, x in zip(got, target):
            assert math.isclose(v, x, rel_tol=5e-4), (le, got, target)
        print(EXE, 'interior face Le', le, 'largest relative rate discrepancy',
              max(abs(v/x-1) for v, x in zip(got, target)), flush=True)
    # Keep the same molecular flux while varying just the eddy diffusivity.
    drops = []
    for sc in (0.35, 1.4):
        run(tmp, EXE, base+f'--diff 1 --turb 2 --sct {sc}')
        conserved(tmp)
        drops.append(reference[0] - state(tmp, 4)[0])
    assert drops[0] > 2*drops[1] > 0, drops


def stability(tmp):
    dt = []
    for le in (1e-6, 2e-6):
        run(tmp, EXE, GRID+CLOSED+NEQ+LOG+f'--diff 1 --le {le} --max_steps 1')
        conserved(tmp)
        dt.append(json.loads((tmp/'perf.json').read_text())['final_time'])
    assert dt[0] > 0 and math.isclose(dt[1]/dt[0], 2., rel_tol=1e-7), dt


def skew_faces(tmp):
    # A 2 x 2 x 1 affine shear of uniform hexes. At t=0 only the x index
    # changes composition. The y faces have identical neighbouring states
    # but a nonzero normal derivative from the tangential correction.
    shear, dx = .4, .0006
    mesh = ['$MeshFormat', '2.2 0 8', '$EndMeshFormat', '$Nodes', '18']
    for k in range(2):
        for j in range(3):
            for i in range(3):
                x = .003 + dx*(i-1+shear*(j-1))
                mesh.append(f'{1+i+3*j+9*k} {x} {j*dx} {k*dx}')
    mesh.extend(['$EndNodes', '$Elements', '4'])
    for c, start in enumerate((1, 2, 4, 5)):
        nodes = ' '.join(str(start+i) for i in (0, 1, 4, 3, 9, 10, 13, 12))
        mesh.append(f'{c+1} 5 2 1 1 {nodes}')
    (tmp/'skew.msh').write_text('\n'.join([*mesh, '$EndElements', '']))
    dt = 1.e-11
    base = '--msh skew.msh '+CLOSED+NEQ+LOG+f'--order 1 --max_steps 1 --dt_max {dt} '
    run(tmp, EXE, base+'--diff 0')
    old = [state(tmp, cell) for cell in (0, 2)]
    # A_x/dn_x scales by 1+s². The Green-Gauss gradient contributes
    # opposite corrections of half a jump times s across the inner y face.
    for le in (0, 1):
        run(tmp, EXE, base+f'--diff 1 --le {le}')
        conserved(tmp)
        normal = expected(le, dt)
        transverse = expected(le, dt, transverse=True)
        for cell, sign, before in zip((0, 2), (-1, 1), old):
            for a, b, x, y in zip(before, state(tmp, cell), normal, transverse):
                target = (1 + shear**2)*x + sign*.5*shear*y
                assert math.isclose(b-a, target, rel_tol=5e-4), (cell, b-a, target)
    print(EXE, 'skew hex tangential flux signs and magnitudes OK', flush=True)


def unstructured(tmp):
    for kind, mode in (('hex', '--mode eq'), ('tet', NEQ)):
        base = (CLOSED + mode + f' --mesh_type {kind} --nx 10 --ny 5 --nz 2 --dt_max 1e-9 '
                '--turb 2 --max_steps 11 --diff 1 ')
        run(tmp, EXE, base + LOG + '--sync_batch 16')
        h = conserved(tmp)
        assert int(h[-1]['step']) == 11
        full = (tmp/'state').read_bytes()
        run(tmp, EXE, base + '--max_steps 5 --restart_save part')
        run(tmp, EXE, base + '--restart_load part --sync_batch 1 --restart_save tail')
        assert (tmp/'tail').read_bytes() == full
    (tmp/'mixed.msh').write_bytes((ROOT/'tests/odw3d_mixed.msh').read_bytes())
    run(tmp, EXE, '--msh mixed.msh --mode eq --chem 0 --diff 1 --init_box x=0:1,phi=0 '
        '--max_steps 2 --out_fmt none --Ma1 0 --dt_max 1e-7 '+LOG)
    assert int(rows(tmp/'h.csv')[-1]['step']) == 2
    print(EXE, 'closed hex/tet balances, SST, graph batches, restart and mixed cells OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        if args.advance:
            face_rates(target)
            stability(target)
            skew_faces(target)
            unstructured(target)
        else:
            setup(target)
