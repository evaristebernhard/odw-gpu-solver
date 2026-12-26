"""Build dry air in isolation, then exercise both OpenMP and single-GPU solvers."""
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

ROOT = Path(__file__).resolve().parents[1]
NX, NY, NZ = 12, 4, 2
L, H, W = 0.004, 0.001, 0.0005
ENV = dict(os.environ, OMP_NUM_THREADS="2")
R = 8314.462618 / 28.9647


def duct(invert=False):
    """First-order discrete entities, sparse tags and separate physical/entity IDs."""
    def node(i, j, k):
        return 11 + 3 * (i + (NX + 1) * (j + (NY + 1) * k))

    nodes = [(node(i, j, k), i*L/NX, j*H/NY, k*W/NZ)
             for k in range(NZ+1) for j in range(NY+1) for i in range(NX+1)]
    blocks = [[] for _ in range(7)]
    for k in range(NZ):
        for j in range(NY):
            for i in range(NX):
                v = [node(i+x, j+y, k+z) for z in (0, 1)
                     for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
                if invert and not blocks[6]:
                    v = [v[p] for p in (0, 3, 2, 1, 4, 7, 6, 5)]
                blocks[6].append(v)
                for side, (boundary, ids) in enumerate([
                    (i == 0, (3, 0, 4, 7)), (i == NX-1, (1, 2, 6, 5)),
                    (j == 0, (0, 1, 5, 4)), (j == NY-1, (2, 3, 7, 6)),
                    (k == 0, (0, 3, 2, 1)), (k == NZ-1, (4, 5, 6, 7))]):
                    if boundary:
                        blocks[side].append([v[p] for p in ids])
    bounds = [(0, 0, 0, 0, H, W), (L, 0, 0, L, H, W), (0, 0, 0, L, 0, W),
              (0, H, 0, L, H, W), (0, 0, 0, L, H, 0), (0, 0, W, L, H, W)]
    lines = ['$MeshFormat', '4.1 0 8', '$EndMeshFormat', '$PhysicalNames', '5',
             '2 1 "inlet"', '2 2 "outlet"', '2 3 "wall"', '2 4 "sym"', '3 5 "fluid"',
             '$EndPhysicalNames', '$Entities', '0 0 6 1']
    for tag, (box, group) in enumerate(zip(bounds, (1, 2, 3, 3, 4, 4)), 21):
        lines.append(f"{tag} " + " ".join(map(str, box)) + f" 1 {group} 0")
    lines += [f"27 0 0 0 {L} {H} {W} 1 5 6 21 22 23 24 25 26", '$EndEntities',
              '$Nodes', f"1 {len(nodes)} 11 {nodes[-1][0]}", f"3 27 0 {len(nodes)}"]
    lines.extend(str(n) for n, *_ in nodes)
    lines.extend(f"{x} {y} {z}" for _, x, y, z in nodes)
    count = sum(map(len, blocks))
    lines += ['$EndNodes', '$Elements', f"7 {count} 1 {count}"]
    eid = 0
    for tag, cells in enumerate(blocks, 21):
        lines.append(f"2 {tag} 3 {len(cells)}" if tag < 27 else f"3 27 5 {len(cells)}")
        for vertices in cells:
            eid += 1
            lines.append(f"{eid} " + " ".join(map(str, vertices)))
    return "\n".join(lines + ['$EndElements', ''])


def mixed():
    """External faces of the four-cell example, exported as a closed 4.1 mesh."""
    old = (ROOT/'tests/odw3d_mixed.msh').read_text()
    nodes = old.split('$Nodes\n12\n')[1].split('$EndNodes')[0].splitlines()
    lines = ['$MeshFormat', '4.1 0 8', '$EndMeshFormat', '$PhysicalNames', '1',
             '2 31 "casing"', '$EndPhysicalNames', '$Entities', '0 0 1 1',
             '1 0 -0.5 0 2 1 2 1 31 0', '1 0 -0.5 0 2 1 2 0 1 1', '$EndEntities',
             '$Nodes', '1 12 1 12', '3 1 0 12', ' '.join(str(i) for i in range(1, 13))]
    lines.extend(row.split(' ', 1)[1] for row in nodes)
    lines += ['$EndNodes', '$Elements', '6 18 1 18', '2 1 3 6',
              '1 1 4 3 2', '2 1 2 6 5', '3 3 4 8 7', '4 4 1 5 8', '5 2 11 12 6', '6 11 3 7 12',
              '2 1 2 8', '7 2 11 3', '8 6 12 7', '9 6 7 9', '10 7 8 9', '11 8 5 9',
              '12 5 6 10', '13 6 9 10', '14 9 5 10', '3 1 5 1', '15 1 2 3 4 5 6 7 8',
              '3 1 7 1', '16 5 6 7 8 9', '3 1 4 1', '17 5 6 9 10', '3 1 6 1',
              '18 2 11 3 6 12 7', '$EndElements', '']
    return '\n'.join(lines)


def build(tmp):
    for f in ROOT.iterdir():
        if f.suffix in ('.hpp', '.cuh', '.cpp', '.cu') or f.name in ('Makefile', 'tools', 'mechanisms'):
            if not f.name.startswith('.'):
                (tmp/f.name).symlink_to(f)
    subprocess.run(['make', '-j2', 'MECH=mechanisms/air_1sp.yaml'], cwd=tmp, check=True)


def run(tmp, exe, args, tag=None):
    cmd = [exe, *args, '--out', tag or 'invalid']
    p = subprocess.run(cmd, cwd=tmp, env=ENV, text=True, capture_output=True)
    if tag is None:
        assert p.returncode > 0 and p.stderr.strip(), (cmd, p)
        return
    assert p.returncode == 0, (cmd, p.stdout, p.stderr)
    path, = tmp.glob(tag + '_*.vtk')
    reader = vtk.vtkDataSetReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    mesh = reader.GetOutput()
    assert not reader.GetErrorCode() and mesh.GetNumberOfPoints()
    data = mesh.GetPointData() if '2d' in exe.name else mesh.GetCellData()
    fields = {data.GetArrayName(i): vtk_to_numpy(data.GetArray(i)).copy()
              for i in range(data.GetNumberOfArrays())}
    assert all(np.isfinite(v).all() for v in fields.values())
    assert all(fields[k].min() > 0 for k in ('rho', 'T', 'p'))
    if 'Y_AIR' in fields:
        np.testing.assert_allclose(fields['Y_AIR'], 1, atol=1e-6)
        np.testing.assert_allclose(fields['rho']*R*fields['T'], fields['p'], rtol=1e-6)
    patches = {}
    for line in p.stdout.splitlines():
        if line.startswith('patch='):
            row = dict(item.split('=') for item in line.split())
            name = row.pop('patch')
            assert name not in patches
            patches[name] = {k: float(v) for k, v in row.items()}
            assert np.isfinite(list(patches[name].values())).all()
    return fields, patches


def check_duct(tmp, exe, kind, turb):
    inlet = 'massflow_inlet:mdot=6e-5,tt=300' if kind == 'mass' else 'total_inlet:pt=110000,tt=300,dir=2;0;0'
    args = ['--mesh_type', 'gmsh', '--mesh_file', 'duct.msh', '--bc', 'inlet:' + inlet,
            '--bc', 'outlet:pressure_outlet:p=101325', '--bc_file', 'wall.bc',
            '--chem', '0', '--turb', str(turb), '--tend', '0.0005', '--snap', '0']
    q, patches = run(tmp, exe, args, f"{exe.name}_{kind}{turb}")
    assert set(patches) == {'inlet', 'outlet', 'wall', 'sym'}
    for name, area in zip(('inlet', 'outlet', 'wall', 'sym'), (H*W, H*W, 2*L*W, 2*L*H)):
        np.testing.assert_allclose(patches[name]['area'], area)
    a, b = patches['inlet'], patches['outlet']
    assert a['p_avg'] > b['p_avg'] == 101325 and a['pt_avg'] > b['pt_avg']
    assert 0 < a['Ma_avg'] < 1 and 0 < b['Ma_avg'] < 1
    assert patches['wall']['mdot'] == patches['wall']['Ma_avg'] == patches['sym']['mdot'] == 0
    assert a['mdot'] < 0 < b['mdot']
    np.testing.assert_allclose(-a['mdot'], b['mdot'], rtol=0.005)
    if kind == 'mass':
        np.testing.assert_allclose(-a['mdot'], 6e-5, rtol=1e-6)
    else:
        np.testing.assert_allclose(a['pt_avg'], 110000, rtol=1e-6)
    # Independently integrate every cell-centre section. A prescribed face
    # value in the log alone cannot establish that mass entered the duct.
    mdot = (q['rho']*q['u']).reshape(NZ, NY, NX).mean(axis=(0, 1))*H*W
    np.testing.assert_allclose(mdot, -a['mdot'], rtol=0.01)
    assert q['p'][::NX].mean() > q['p'][NX-1::NX].mean()
    u = q['u'].reshape(NZ, NY, NX)
    assert u[:, 0].mean() < u[:, 1].mean()
    if turb:
        assert q['mu_t'].max() > 0
    print(exe.name, kind, 'SST' if turb else 'laminar', a, b, flush=True)
    return q


def check_cli(tmp, exe):
    for bad in ('2', '-1', '1.0', '01', 'true'):
        run(tmp, exe, ['--chem', bad, '--max_steps', '1'])
    if '2d' in exe.name:
        return
    gmsh = ['--mesh_type', 'gmsh']
    run(tmp, exe, gmsh)
    q, patches = run(tmp, exe, gmsh + ['--mesh_file', 'mixed.msh', '--Ma1', '0',
                                      '--bc', 'casing:slip_wall', '--snap', '0', '--max_steps', '2'], exe.name+'_mixed')
    assert q['p'].size == 4 and set(patches) == {'casing'}
    np.testing.assert_allclose(q['p'], 101325, rtol=1e-6)
    for path in ('missing.msh', 'version.msh', 'unmapped.msh', 'inverted.msh'):
        run(tmp, exe, gmsh + ['--mesh_file', path, '--max_steps', '1'])
    base = gmsh + ['--mesh_file', 'duct.msh', '--max_steps', '1']
    for bad in ('absent:slip_wall', 'wall:other', 'wall:noslip_wall:p=1',
                'inlet:total_inlet:pt=-1,tt=300', 'inlet:total_inlet:pt=1,tt=0',
                'inlet:massflow_inlet:mdot=0,tt=300', 'outlet:pressure_outlet:p=-1',
                'outlet:pressure_outlet:p=nan', 'outlet:pressure_outlet:p=1,p=2',
                'inlet:massflow_inlet:tt=300', 'inlet:total_inlet:tt=300,pt=1,dir=0;0;0',
                'inlet:total_inlet:tt=300,pt=1,dir=-1;0;0'):
        run(tmp, exe, base + ['--bc', bad])
    for path in ('missing.bc', 'bad.bc'):
        run(tmp, exe, base + ['--bc_file', path])
    run(tmp, exe, base + ['--bc', 'wall:symmetry', '--bc_file', 'wall.bc'])
    # A supersonic initial state must be independent of downstream pressure.
    results = []
    for p in (90000, 120000):
        q, stats = run(tmp, exe, base + ['--Ma1', '2', '--theta', '0', '--bc', 'wall:slip_wall',
                                       '--bc', f'outlet:pressure_outlet:p={p}',
                                       '--bc', 'inlet:total_inlet:pt=792812,tt=540'],
                       f'{exe.name}_sup{p}')
        assert stats['outlet']['Ma_avg'] > 1 and stats['inlet']['Ma_avg'] > 1
        results.append(q['p'])
    np.testing.assert_allclose(*results, rtol=1e-6)


def checks(tmp, binaries):
    (tmp/'mixed.msh').write_text(mixed())
    mesh = duct()
    (tmp/'duct.msh').write_text(mesh)
    (tmp/'version.msh').write_text(mesh.replace('4.1 0 8', '4.0 0 8'))
    (tmp/'unmapped.msh').write_text(mesh.replace('2 2 "outlet"', '2 99 "outlet"'))
    (tmp/'inverted.msh').write_text(duct(invert=True))
    (tmp/'wall.bc').write_text('# duct sides\nwall:noslip_wall  # adiabatic\n\nsym:symmetry\n')
    (tmp/'bad.bc').write_text('outlet:pressure_outlet:p=0\n')
    for dim, grid in ((2, ['--dx', '1e-4']), (3, '--nx 12 --ny 6 --nz 2 --patch_stats 1'.split())):
        for backend in ('cpu', 'gpu'):
            exe = binaries/f'odw{dim}d_{backend}'
            check_cli(tmp, exe)
            for mode, chem in [('cold', ['--chem', '0']), ('default', []), ('enabled', ['--chem', '1'])]:
                q, stats = run(tmp, exe, grid + ['--max_steps', '5', '--theta', '0'] + chem,
                               f'{exe.name}_{mode}')
                assert 'Y_AIR' in q
                np.testing.assert_allclose(q['Mach'], 7., rtol=1e-5)
                if dim == 3:
                    assert set(stats) == {'inlet', 'top', 'outlet', 'wall', 'sym'}
    for kind, turb in [('total', 0), ('mass', 0), ('total', 2)]:
        cpu, gpu = [check_duct(tmp, binaries/f'odw3d_{backend}', kind, turb)
                    for backend in ('cpu', 'gpu')]
        for field in ('T', 'p', 'rho', 'Mach'):
            np.testing.assert_allclose(cpu[field], gpu[field], rtol=5e-4 if turb else 1e-5)
        # Compare vector error to bulk velocity, including near-zero transverse components.
        error = np.linalg.norm([cpu[k]-gpu[k] for k in 'uvw'], axis=0)
        assert error.max() < cpu['u'].mean() * (5e-4 if turb else 2e-5), error.max()


def check_reactive_switch(tmp):
    # Exercise the runtime gate with a mixture hot enough to react. An inert
    # mechanism alone cannot detect chemistry kernels running unconditionally.
    subprocess.run(['make', 'clean'], cwd=tmp, check=True)
    subprocess.run(['make', '-j2', 'MECH='], cwd=tmp, check=True)
    for dim, grid in ((2, '--dx 1e-4'), (3, '--nx 12 --ny 6 --nz 2')):
        args = grid.split() + '--T1 2200 --max_steps 8 --theta 0 --snap 0'.split()
        for backend in ('cpu', 'gpu'):
            exe = tmp/f'odw{dim}d_{backend}'
            oh = {}
            for name, chem in [('off', ['--chem', '0']), ('on', ['--chem', '1']), ('auto', [])]:
                q, _ = run(tmp, exe, args + chem, f'hot_{exe.name}_{name}')
                oh[name] = q['Y_OH']
            assert oh['off'].max() == 0 and oh['on'].max() > 0
            np.testing.assert_array_equal(oh['auto'], oh['on'])


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='odw_v02_') as directory:
        tmp = Path(directory)
        build(tmp)
        checks(tmp, tmp)
        check_reactive_switch(tmp)
    print('v0.2 industrial flow checks passed')
