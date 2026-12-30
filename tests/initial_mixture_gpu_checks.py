"""GPU region shapes, composition, velocity and tiling, no time integration."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from heat_gpu_checks import FIELD, HEAT, check_power, near
from initial_checks import read_fields
from mesh_quality_checks import write_plot3d
from reactor_gpu_checks import BIN, read
from restart_checks import BIN_DIR, ROOT, run

GRID = {2: '--dx 1e-4 ', 3: '--nx 12 --ny 6 --nz 2 '}
INIT = '--init_only 1 --Ma1 0 --theta 0 --T1 1200 --snap 0 --out_fmt none '
AIR = 'X_O2=1,X_N2=3.76'


def preflight(tmp, exe, dim):
    base = GRID[dim]+INIT+'--dry_run 1 --mode eq --init_box '
    for spec, error in [('Y_BAD=1', 'unknown species'), ('X_H=1,Y_O=1', 'cannot mix'),
                        ('Y_H2=1,phi=0.8', 'cannot combine'), ('phi=1,X_H=1', 'cannot combine'),
                        ('Y_OH=-1,Y_N2=1', 'negative fraction'), ('Y_O2=1,Y_O2=2', 'invalid --init_box'),
                        ('Y_O2=0,Y_N2=0', 'positive finite sum'), ('X_H2=nan', 'invalid --init_box'),
                        ('Y_N2=1e308,Y_OH=1e308', 'positive finite sum'),
                        ('u=20,Mach=0', 'cannot combine'), ('theta=0,v=1', 'cannot combine'),
                        ('v=0,v=1', 'invalid --init_box'), ('u=inf', 'invalid --init_box'),
                        ('v=1e300', 'nonphysical --init_box velocity'),
                        ('cx=0,cy=0,r=1', 'invalid --init_box'),
                        ('r=1,T=300', 'require two or three'), ('cx=0,r=1,v=0', 'require two or three'),
                        ('cx=0,cy=0,v=0', 'rmin < r'), ('cx=0,cy=0,r=-1,v=0', 'rmin < r'),
                        ('cx=0,cy=0,r=1,rmin=1,v=0', 'rmin < r'),
                        ('cx=0,cy=0,r=1,rmin=-1,v=0', 'rmin < r'),
                        ('cx=0,cy=0,r=1e-200,v=0', 'representable squared radii'),
                        ('cx=0,cy=0,r=1e200,v=0', 'representable squared radii'),
                        ('x=1:2,Y_N2=1', 'selects no cell'), ('Y_H2=1 --init_box Y_N2=1', 'selects no cell')]:
        run(tmp, exe, base+spec, error)
    if dim == 2:
        run(tmp, exe, base+'w=0', 'w requires a 3D mesh')
        run(tmp, exe, base+'cz=0,cy=0,r=1,T=500', 'requires a 3D mesh')
    else:
        run(tmp, exe, base+'w=15,theta=0', 'cannot combine')
    assert not list(tmp.iterdir())


def mixed(tmp, exe, dim):
    # A synthetic radical mixture and an endothermic state share a mesh
    # with a cold O2/N2 region. The second box overrides half of the first.
    src = ROOT/'examples/rates_gpu.csv'
    rows = read(src)
    def region(spec, row):
        values = ','.join(f'{k}={v}' for k, v in row.items() if k.startswith('Y_'))
        return f"--init_box x={spec},T={row['T_K']},p={row['p_Pa']},{values} "
    boxes = (region('0:0.004', rows[0]) + region('0.002:0.004', rows[2]) +
             '--init_box x=0.004:0.0061,T=300,'+AIR+' ')
    z = ',0.0001' if dim == 3 else ''
    probes = ' '.join(f'--point_probe p{k}:{x},0.001{z}' for k, x in enumerate((.001, .003, .005)))
    base = (GRID[dim]+INIT+boxes+'--chem 1 --mode eq --turb 2 --pasr 1 --out_fmt tecplot --out mix '
            '--heat_field 1 --point_csv points.csv --point_rates 1 '+HEAT+probes+' ')
    dry = run(tmp, exe, base+'--dry_run 1')
    assert not list(tmp.iterdir())
    log = run(tmp, exe, base+'--restart_save initial')
    counts = re.findall(r'init_box=\d+ bg_cells=(\d+) fg_cells=0', log)
    assert counts == re.findall(r'init_box=\d+ bg_cells=(\d+) fg_cells=0', dry)
    size = 1800 if dim == 2 else 144
    assert list(map(int, counts)) == [size//3]*3, counts
    (tmp/'samples.csv').write_bytes(src.read_bytes())
    run(tmp, BIN, '--init_only 1 --mode eq --conditions_csv samples.csv --rates 1 --out ref.csv')
    ref = read(tmp/'ref.csv')
    points = read(tmp/'points.csv')
    assert len(points) == 3
    for point, reactor in zip(points, (ref[0], ref[2])):
        for k in ('T_K', 'Tv_K', 'p_Pa', 'rho_kg_m3', FIELD):
            near(point[k], reactor[k], 2.e-5)
        for k in (key for key in reactor if key.startswith('Y_')):
            near(point[k], reactor[k])
    air = points[2]
    near(air['Y_O2'], 31.9988/(31.9988+3.76*28.0134))
    near(air['Y_H2'], 0)
    values = [float(p[FIELD]) for p in points]
    assert values[0] > 0 > values[1] and values[2] == 0.
    row, = read(tmp/'heat.csv')
    check_power(row)
    assert int(row['heating_cells']) == int(row['cooling_cells']) == size//3
    for key, index in [('heat_positive_W', 0), ('heat_negative_W', 1)]:
        near(row[key], float(row['volume_m3'])*values[index]/3, 1.e-5)
    path = tmp/('mix_eq_init.dat' if dim == 2 else 'mix_init.dat')
    field = read_fields(path, dim)
    assert len(field) == size
    for i, state in enumerate(field):
        j = (i % (60 if dim == 2 else 12)) // (20 if dim == 2 else 4)
        near(state[FIELD], values[j], 2.e-5)
        near(state['Y_H2'], points[j]['Y_H2'])
    # Reordering keys cannot change a checkpoint. A different composition
    # must be rejected even when the changed species is not an inlet species.
    run(tmp, exe, base.replace(AIR, 'X_N2=3.76,X_O2=1')+'--restart_load initial --restart_save copy')
    assert (tmp/'initial').read_bytes() == (tmp/'copy').read_bytes()
    run(tmp, exe, base.replace('Y_OH=0.003', 'Y_OH=0.004')+'--restart_load initial --dry_run 1',
        'checkpoint inflow')
    print(exe, 'named compositions, priority, power signs and restart fingerprints OK', flush=True)


def velocity(tmp, exe, dim):
    z = ',0.0001' if dim == 3 else ''
    path = tmp/('flow_neq_init.dat' if dim == 2 else 'flow_init.dat')
    base = (GRID[dim]+'--T1 1800 --Ma1 2 --theta 33 --Tv1 700 --mode neq --init_only 1 '
            '--history_csv h.csv --point_csv p.csv --point_rates 1 --heat_field 1 '
            f'--point_probe centre:0.001,0.001{z} --out_fmt tecplot --out flow '
            '--init_box X_H2=2,X_O2=1,X_N2=3.76,')
    run(tmp, exe, base+'Mach=0')
    rest, = read(tmp/'h.csv')
    stationary, = read(tmp/'p.csv')
    components = (-120., 35., -300. if dim == 3 else 0.)
    spec = 'v=35,u=-120'+(',w=-300' if dim == 3 else '')
    run(tmp, exe, base+spec+' --restart_save moving')
    moving, = read(tmp/'h.csv')
    point, = read(tmp/'p.csv')
    field = read_fields(path, dim)[int(point['cell'])]
    mass = float(rest['mass_kg'])
    near(moving['mass_kg'], mass)
    near(float(moving['E_tot_J'])-float(rest['E_tot_J']), .5*mass*sum(v*v for v in components))
    for axis, coord, v in zip('xyz', 'uvw', components):
        near(moving[f'P{axis}_kg_m_s'], mass*v)
        near(point[coord+'_m_s'], v)
        if coord in field:
            near(field[coord], v)
    assert float(point['Mach']) > 0 and float(stationary[FIELD]) != 0
    for key in ('T_K', 'Tv_K', 'p_Pa', 'rho_kg_m3', FIELD):
        near(point[key], stationary[key])
    near(field[FIELD], point[FIELD])
    near(field['Mach'], point['Mach'])
    run(tmp, exe, base+','.join(reversed(spec.split(',')))+' --restart_load moving --restart_save resumed')
    assert (tmp/'moving').read_bytes() == (tmp/'resumed').read_bytes()
    changed = spec.replace('w=-300', 'w=300') if dim == 3 else spec.replace('u=-120', 'u=120')
    run(tmp, exe, base+changed+' --restart_load moving --dry_run 1', 'checkpoint inflow')
    # Unspecified components are zero, even with a nonzero base Mach.
    run(tmp, exe, base+('w=60' if dim == 3 else 'v=-60'))
    single, = read(tmp/'p.csv')
    for key, v in zip('uvw', (0., 0., 60.) if dim == 3 else (0., -60., 0.)):
        near(single[key+'_m_s'], v)
    print(exe, 'Cartesian velocity, momentum, kinetic energy and invariant thermochemistry OK', flush=True)


def radial(tmp, exe, dim):
    # Exactly representable 2D cell centres test both radial boundaries.
    # Avoid exact edges in 3D where centroids are integrated from faces.
    h = 2.**-11
    grid = f'--dx {h} ' if dim == 2 else (
        f'--nx 12 --ny 6 --nz 6 --Lx {12*h} --Ly {6*h} --Lz {6*h} ')
    outer, inner = (2., 1.) if dim == 2 else (2.1, .9)
    centre = f'cx={4.5*h},cy={2.5*h}'
    shell = centre + (f',cz={2.5*h}' if dim == 3 else '')
    options = (grid+INIT+'--mode eq --chem 0 --out_fmt tecplot --out shape '
               f'--init_box {centre},r={2.75*h},T=700 '
               f'--init_box {shell},r={outer*h},rmin={inner*h},T=900,x={4*h}:{9*h} ')
    if dim == 3:
        options += (f'--init_box cx={9.5*h},cz={2.5*h},r={1.3*h},T=800 '
                    f'--init_box cy={2.5*h},cz={4.5*h},r={.8*h},T=600 ')
    dry = run(tmp, exe, options+'--dry_run 1')
    log = run(tmp, exe, options+'--restart_save radial')
    assert re.findall(r'init_box=.*', dry) == re.findall(r'init_box=.*', log)
    path = tmp/('shape_eq_init.dat' if dim == 2 else 'shape_init.dat')
    data = read_fields(path, dim)
    assert len(data) == (72 if dim == 2 else 432)
    counts = {700: 0, 900: 0}
    if dim == 3:
        counts.update({800: 0, 600: 0})
    for cell, field in enumerate(data):
        i, j, k = cell % 12, cell // 12 % 6, cell // 72
        d2 = (i-4)**2 + (j-2)**2
        T = 700 if d2 < 2.75**2 else 1200
        if dim == 3:
            d2 += (k-2)**2
        if 4 <= i < 9 and inner**2 <= d2 < outer**2:
            T = 900
        if dim == 3:
            if (i-9)**2 + (k-2)**2 < 1.3**2:
                T = 800
            if (j-2)**2 + (k-4)**2 < .8**2:
                T = 600
        assert abs(field['T']-T) < .001, (cell, field, T)
        if T in counts:
            counts[T] += 1
    assert min(counts.values()) > 0
    assert list(map(int, re.findall(r'init_box=\d+ bg_cells=(\d+)', log))) == list(counts.values())
    # Change a radius without changing which cells are selected.
    changed = options.replace(str(2.75*h), str(2.76*h))
    run(tmp, exe, changed+'--restart_load radial --dry_run 1', 'checkpoint inflow')
    run(tmp, exe, options+'--restart_load radial --restart_save again')
    assert (tmp/'radial').read_bytes() == (tmp/'again').read_bytes()
    print(exe, 'radial selection, shell edges, clipping, overlap and restart OK', flush=True)


def rotated(tmp, exe, dim):
    grid = '--dx 1e-4 ' if dim == 2 else '--nx 30 --ny 15 --nz 2 '
    z = ',0.0001' if dim == 3 else ''
    speed = 'w=-37.5' if dim == 3 else 'v=-37.5'
    opt = (INIT+grid+'--Ma1 0.25 --mode neq --Tv1 680 --overset 1 --ov_dx 8e-5 --ov_alpha 15 --turb 2 '
           f'--init_box cx=0.002,cy=0.0009,r=0.00044,T=1850,X_H2=2,X_O2=1,X_N2=3.76,{speed} '
           '--init_box x=0.004:0.0061,T=960,Tv=560,Y_H2O=1,Y_N2=3 '
           f'--point_probe centre:0.002,0.0009{z} --point_probe outer:0.005,0.001{z} '
           f'--point_probe inlet:0.0001,0.0001{z} --point_csv points.csv ')
    dry = run(tmp, exe, opt+'--dry_run 1')
    log = run(tmp, exe, opt)
    assert re.findall(r'init_box=.*', dry) == re.findall(r'init_box=.*', log)
    fg, bg, inlet = read(tmp/'points.csv')
    assert fg['grid'] == 'fg' and bg['grid'] == 'bg'
    near(fg['u_m_s'], 0.)
    near(fg['w_m_s' if dim == 3 else 'v_m_s'], -37.5)
    near(inlet['Mach'], .25, 1.e-5)
    near(inlet['w_m_s'], 0.)
    near(bg['Mach'], .25, 1.e-5)
    for key in ('Y_H2', 'Y_O2', 'Y_N2'):
        near(fg[key], inlet[key])
    near(bg['Y_H2O'], .25)
    near(bg['Tv_K'], 560, 2.e-6)
    near(fg['Tv_K'], 680, 2.e-6)
    print(exe, 'rotated foreground, NEQ and stoichiometric inlet agreement OK', flush=True)


def tiled(tmp, exe, dim):
    nx, ny = 129, 128
    if dim == 2:
        x = [.006*i/nx for j in range(ny+1) for i in range(nx+1)]
        y = [.003*j/ny for j in range(ny+1) for _ in range(nx+1)]
        write_plot3d(tmp/'wide.xyz', nx+1, ny+1, x, y)
        grid = '--grid wide.xyz '
    else:
        grid = f'--nx {nx} --ny {ny} --nz 1 '
    z = ',0.0002' if dim == 3 else ''
    opt = (grid+INIT+'--mode eq --chem 0 --init_box y=0.00298:0.003,Y_N2=1 '
           f'--point_csv points.csv --point_probe a:0.00001,0.00299{z} '
           f'--point_probe b:0.00599,0.00299{z} --point_probe outside:0.00599,0.00290{z}')
    log = run(tmp, exe, opt)
    assert f'bg_cells={nx} fg_cells=0' in log
    left, right, rest = read(tmp/'points.csv')
    assert int(left['cell']) < 16384 <= int(right['cell'])
    assert float(left['Y_N2']) == float(right['Y_N2']) == 1.
    assert float(rest['Y_N2']) < 1.
    print(exe, 'coordinate tile boundary and untouched inlet cells OK', flush=True)


def example(tmp):
    out = tmp/'mixed regions'
    subprocess.run([sys.executable, ROOT/'tools/odw_case.py', 'init', ROOT/'examples/heat_regions_gpu.json',
                    '--bin-dir', BIN_DIR, '--out-dir', out], cwd=tmp, check=True, timeout=90)
    folder = out/'case-0001'
    power, = read(folder/'heat.csv')
    check_power(power)
    assert [int(power[k]) for k in ('active_cells', 'heating_cells', 'cooling_cells')] == [1800, 160, 800]
    points = {p['name']: float(p[FIELD]) for p in read(folder/'points.csv')}
    assert points['release'] > 0 > points['absorb'] and points['air'] == 0.
    near(power['heat_release_W'], (160*points['release']+800*points['absorb'])*1.e-8)
    print('Mixed initial field example OK')

    annulus = tmp/'annulus'
    subprocess.run([sys.executable, ROOT/'tools/odw_case.py', 'init', ROOT/'examples/radial_gpu.json',
                    '--bin-dir', BIN_DIR, '--out-dir', annulus], cwd=tmp, check=True, timeout=90)
    case = annulus/'case-0001'
    field = read_fields(case/'flow_eq_init.dat', 2)
    assert len(field) == 7200
    for row in field:
        distance = (row['X']-.00225)**2 + (row['Y']-.0015)**2
        core = distance < .0006**2
        assert (row['Y_H2'] > 0) == core
        near(row['u'], 90. if core else -60. if distance < .001**2 else 0.)
    assert [round(float(p['T_K'])) for p in read(case/'points.csv')] == [950, 650, 300]
    print('Clipped disk and annulus example OK')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        example(Path(work))
    for dim in (2, 3):
        with tempfile.TemporaryDirectory() as work:
            folder, exe = Path(work), f'odw{dim}d_gpu'
            preflight(folder, exe, dim)
            mixed(folder, exe, dim)
            velocity(folder, exe, dim)
            radial(folder, exe, dim)
            rotated(folder, exe, dim)
            tiled(folder, exe, dim)
