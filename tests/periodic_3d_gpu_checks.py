"""Spanwise coupling, physical sections and CUDA stencil tests."""
import argparse
import json
import math
from pathlib import Path
import tempfile

from fick_3d_gpu_checks import CLOSED, EXE, LOG, NEQ, conserved, expected, state
from initial_checks import read_fields
from point_checks import rows
from restart_checks import run

SPAN = '--periodic_z 1 '
GRID = '--nx 5 --ny 3 --nz 4 --Lz 0.0024 '
RICH = CLOSED.replace('x=0:0.003', 'z=0:0.0006')
OV = '--nx 30 --ny 15 --nz 2 --overset 1 --ov_dx 8e-5 --ov_alpha 15 --ov_nz 3 '


def near(a, b, rel=1.e-11):
    assert math.isclose(float(a), float(b), abs_tol=1.e-18, rel_tol=rel), (a, b)


def imported(tmp):
    # A translated single-layer Gmsh brick. A sheared upper face has the
    # same area and number of nodes but cannot be joined by z translation.
    for skew in (0., .0001):
        mesh = ['$MeshFormat', '2.2 0 8', '$EndMeshFormat', '$Nodes', '8']
        for k in (0, 1):
            for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)):
                mesh.append(f'{len(mesh)-4} {i*.003+skew*k} {j*.001} {k*.0004-.002}')
        mesh += ['$EndNodes', '$Elements', '1', '1 5 2 1 1 1 2 3 4 5 6 7 8', '$EndElements']
        (tmp/'cap.msh').write_text('\n'.join(mesh)+'\n')
        opt = '--msh cap.msh --chem 0 --diff 1 --dry_run 1 --mesh_quality 1 '+SPAN
        if skew:
            run(tmp, EXE, opt, 'matching face vertices')
        else:
            log = run(tmp, EXE, opt)
            assert 'grid=bg pairs=1' in log and 'boundary=4 ' in log
    print(EXE, 'translated Gmsh cap and mismatched projections OK', flush=True)


def initial(tmp):
    dry = '--dry_run 1 --chem 0 '
    for flags, message in [('--periodic_z 2', 'expects 0 or 1'),
                           ('--mesh_type tet --nz 3', 'even --nz'),
                           ('--bc sym:slip_wall', 'unmodified symmetry faces'),
                           (OV+'--ov_lz 0.0002', 'equal background'),
                           (OV+'--ov_z0 0.0001', 'equal background')]:
        run(tmp, EXE, GRID+dry+SPAN+flags, message)
    assert not list(tmp.iterdir())
    opt = SPAN+CLOSED+NEQ+LOG+(
        '--init_only 1 --mesh_quality 1 --surface_csv faces.csv --turb 2 --diff 1 '
        '--plane_probe low:z=0 --plane_probe mid:z=0.0002 --plane_probe high:z=0.0004 '
        '--plane_probe x:x=0.003 --plane_probe y:y=0.001 --out_fmt tecplot --out field ')
    for kind, nz in [('hex', 1), ('hex', 4), ('tet', 2)]:
        tet = kind == 'tet'
        grid = f'--nx 4 --ny 3 --nz {nz} --mesh_type {kind} '
        log = run(tmp, EXE, grid+opt)
        assert f'periodic_z grid=bg pairs={24 if tet else 12} ' in log
        q, = json.loads((tmp/'perf.json').read_text())['mesh_quality']
        assert q['boundary_faces'] == 14*nz*(2 if tet else 1)
        assert q['interior_faces']*2 + q['boundary_faces'] == (4 if tet else 6)*q['cells']
        assert q['max_closure_rel'] < 1.e-12 and q['max_nonorth_deg'] < (90 if tet else 1.e-8)
        by_name = {row['name']: row for row in rows(tmp/'faces.csv')}
        assert set(by_name) == {'low', 'mid', 'high', 'x', 'y', 'top', 'wall', 'inlet', 'outlet'}
        for k in ('low', 'mid', 'high'):
            near(by_name[k]['area_m2'], .006*.003)
        near(by_name['x']['area_m2'], .003*.0004)
        near(by_name['y']['area_m2'], .006*.0004)
        assert all(math.isfinite(row['schlieren']) for row in read_fields(tmp/'field_init.dat', 3))
        run(tmp, EXE, grid+CLOSED+NEQ+'--turb 2 --diff 1 --restart_load state --dry_run 1', 'checkpoint mesh')
    # At the cap the centred gradient sees both the next and last layers.
    run(tmp, EXE, GRID+opt.replace(CLOSED, RICH))
    vals = read_fields(tmp/'field_init.dat', 3)
    for i, v in enumerate(vals):
        jump = vals[(i+15)%60]['rho']-vals[(i-15)%60]['rho']
        # A symmetric jump cancels to roundoff in the weighted 3D fit.
        assert math.isclose(v['schlieren'], abs(jump)/.0012, rel_tol=2.e-8, abs_tol=1.e-10)
    log = run(tmp, EXE, OV+opt)
    assert 'grid=bg pairs=450 ' in log and 'grid=fg pairs=465 ' in log
    bg, fg = json.loads((tmp/'perf.json').read_text())['mesh_quality']
    assert bg['boundary_faces'] == 180 and fg['boundary_faces'] == 276
    assert max(bg['max_nonorth_deg'], fg['max_nonorth_deg']) < 1.e-8
    print(EXE, 'hex, tet, rotated overlap, section areas, wrapped gradients and restart rejection OK', flush=True)


def diffusion(tmp):
    dt = 1.e-11
    opt = GRID+RICH+NEQ+LOG+f'--order 1 --max_steps 1 --dt_max {dt} '
    # Only layer zero is rich. Compare the additional diffusive flux to the
    # independent closed-form interior-face rate for dz = 0.6 mm.
    for periodic in (0, 1):
        run(tmp, EXE, opt+f'--periodic_z {periodic} --diff 0')
        ref = [state(tmp, k*15+7) for k in range(4)]
        run(tmp, EXE, opt+f'--periodic_z {periodic} --diff 1')
        conserved(tmp)
        for layer, factor in enumerate((1+periodic, -1, 0, -periodic)):
            post = state(tmp, layer*15+7)
            for a, b, v in zip(post, ref[layer], expected(0, dt)):
                # Scale the expected zero by one face's flux too.
                assert abs((a-b)/v-factor) < 5.e-4, (layer, a-b, v, factor)
    print(EXE, 'periodic species, enthalpy and vibrational flux match the interior face', flush=True)


def wave(tmp):
    # Cyclically shift a static pressure perturbation by one layer. The
    # Riemann flux across the span must be the same as on an interior face.
    for order in (1, 2):
        opt = (GRID+CLOSED.split('--init_box')[0]+NEQ+SPAN+LOG+f'--order {order} '
               '--dt_max 1e-9 --max_steps 1 --out_fmt tecplot --out wave --sync_batch 1 ')
        runs = []
        for layer in ('0:0.0006', '0.0006:0.0012'):
            run(tmp, EXE, opt+f'--init_box z={layer},p=120000')
            conserved(tmp)
            runs.append(read_fields(tmp/'wave_1.dat', 3))
        assert runs[0][7+15]['w'] > 0 and runs[0][7+45]['w'] < 0
        for i, row in enumerate(runs[0]):
            for k in ('p', 'T', 'Tv', 'rho', 'w', 'Y_H2', 'Y_N2'):
                assert math.isclose(row[k], runs[1][(i+15)%60][k], rel_tol=2.e-7, abs_tol=2.e-10), (i, k)
    print(EXE, 'cyclic shift of first and second order pressure responses OK', flush=True)


def advection(tmp):
    # Reverse a uniform spanwise velocity. With diffusion disabled, the
    # tracer should move to the other neighbour across the periodic seam.
    traces = []
    for w in (-250, 250):
        base = CLOSED.replace('--init_box x=0:0.003,phi=1.8', f'--init_box w={w} --init_box z=0:0.0006,phi=1.8,w={w}')
        run(tmp, EXE, GRID+SPAN+base+NEQ+LOG+'--order 1 --dt_max 1e-9 --max_steps 1 --diff 0 '
            '--out_fmt tecplot --out tracer')
        h = conserved(tmp)
        near(h[-1]['Pz_kg_m_s'], w*float(h[0]['mass_kg']))
        field = read_fields(tmp/'tracer_1.dat', 3)
        traces.append([field[k*15+7]['Y_H2'] for k in range(4)])
    left, right = traces
    assert left[3] > left[1] and right[1] > right[3]
    for layer in range(4):
        near(left[layer], right[(-layer) % 4], 1.e-7)
    print(EXE, 'signed transport through the seam preserves mass, momentum and energy OK', flush=True)


def donors(tmp):
    # Use a quiescent, isobaric mixture and one very short exchange.
    # The interpolation acts on rho*Y, not on the primitive mass fraction.
    base = (SPAN+CLOSED.replace('x=0:0.003', 'z=0.00028:0.00041')+NEQ+
            '--nx 30 --ny 15 --ov_alpha 0 --overset 1 --ov_dx 8e-5 --max_steps 1 '
            '--order 1 --dt_max 1e-12 --out_fmt tecplot --out transfer ')
    path = tmp/'transfer_snap1.dat'

    def hydrogen(q):
        return q['rho']*q['Y_H2']

    # Six background layers straddle three foreground layers. Receptors
    # in the end layers sit one quarter of the way across the wrapped gap.
    run(tmp, EXE, base+'--nz 6 --ov_nz 3')
    bg, fg = (read_fields(path, 3, i) for i in (0, 1))
    low, high = (hydrogen(fg[232+465*k]) for k in (0, 2))
    assert high > low > 0
    for layer, weight in ((0, .25), (5, .75)):
        receptor = bg[10+30*4+450*layer]
        assert receptor['iblank'] == 2
        near(hydrogen(receptor), (1-weight)*low+weight*high, 1.e-7)

    # For the reverse exchange use a brute-force minimum-image search
    # independent of the solver's spatial bins. Exclude ambiguous rank ties.
    run(tmp, EXE, base+'--nz 3 --ov_nz 6')
    bg, fg = (read_fields(path, 3, i) for i in (0, 1))
    length = .0004
    active = [((i%30+.5)*.0002, (i//30%15+.5)*.0002, (i//450+.5)*length/3, hydrogen(q))
              for i, q in enumerate(bg) if q['iblank'] == 1]
    checked = 0
    for i, q in enumerate(fg[:465]):
        if q['iblank'] != 2:
            continue
        x, y, z = .001+(i%31+.5)*.0025/31, .0002+(i//31+.5)*.0012/15, length/12
        candidates = sorted((math.hypot(x-a, y-b, math.remainder(z-c, length)), v, c)
                            for a, b, c, v in active)
        if math.isclose(candidates[3][0], candidates[4][0]) or not any(c > .00028 for _, _, c in candidates[:4]):
            continue
        total = sum(1/d for d, _, _ in candidates[:4])
        near(hydrogen(q), sum(v/d for d, v, _ in candidates[:4])/total, 1.e-7)
        checked += 1
    assert checked > 20, checked
    print(EXE, 'trilinear wrap and nearest periodic donor weights OK at', checked, 'fringe cells', flush=True)


def replay(tmp):
    for grid in (GRID, GRID+'--mesh_type tet ', OV):
        base = grid+SPAN+CLOSED+NEQ+'--turb 2 --diff 1 --dt_max 1e-10 --max_steps 3 '
        run(tmp, EXE, base+LOG+'--sync_batch 8')
        if '--overset' not in grid:
            conserved(tmp)
        full = (tmp/'state').read_bytes()
        run(tmp, EXE, base+'--max_steps 1 --restart_save part')
        run(tmp, EXE, base+'--restart_load part --sync_batch 1 --restart_save tail')
        assert full == (tmp/'tail').read_bytes()
    print(EXE, 'SST, diffusion and bitwise checkpoint replay on three periodic grids OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--advance', action='store_true')
    advance = parser.parse_args().advance
    with tempfile.TemporaryDirectory() as work:
        for test in ((diffusion, wave, advection, donors, replay) if advance else (initial, imported)):
            test(Path(work))
