"""Cross-check the Tecplot ASCII payload against VTK on all four executables."""
from pathlib import Path
import os
import re
import subprocess
import tempfile

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

ROOT = Path(__file__).resolve().parents[1]
FIELDS = set(("rho u v Mach p T Tv T_minus_Tv p_max_smokefoil schlieren "
              "Y_H2 Y_H Y_O2 Y_O Y_OH Y_H2O Y_HO2 Y_H2O2 Y_N2 k omega mu_t pasr_kappa").split())


def read_vtk(path, dim, overset=False):
    reader = vtk.vtkDataSetReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    mesh = reader.GetOutput()
    assert not reader.GetErrorCode() and mesh.GetNumberOfPoints()
    if dim == 3:
        assert mesh.GetCells().IsValid()
        ids = vtk_to_numpy(mesh.GetCells().GetConnectivityArray())
        assert ids.min() >= 0 and ids.max() < mesh.GetNumberOfPoints()
        assert np.isfinite(vtk_to_numpy(mesh.GetPoints().GetData())).all()
    data = mesh.GetPointData() if mesh.GetPointData().GetNumberOfArrays() else mesh.GetCellData()
    fields = {data.GetArrayName(i): vtk_to_numpy(data.GetArray(i)).copy()
              for i in range(data.GetNumberOfArrays())}
    assert fields.keys() == FIELDS | ({"w"} if dim == 3 else set()) | ({"iblank"} if overset else set())
    assert all(np.isfinite(a).all() for a in fields.values())
    np.testing.assert_allclose(sum(a for k, a in fields.items() if k.startswith("Y_")), 1, atol=2e-6)
    np.testing.assert_allclose(fields["T"] - fields["Tv"], fields["T_minus_Tv"], atol=0.001)
    assert fields["schlieren"].min() >= 0 and fields["rho"].min() > 0
    return mesh, fields


def compare(path, dim, overset=False):
    title, variables, payload = path.read_text().split("\n", 2)
    names = re.findall(r'"([^"]+)"', variables)
    assert title.startswith("TITLE") and variables.startswith("VARIABLES")
    assert names[:dim] == list("XYZ"[:dim])
    zones = payload.split('ZONE T="')[1:]
    assert len(zones) == 1 + int(overset)
    for index, zone in enumerate(zones):
        header, body = zone.split("\n", 1)
        assert header.startswith(("Background", "Foreground_Overset")[index] + '"')
        assert float(header.split("SOLUTIONTIME=")[1]) > 0
        stem = path.stem.replace("_snap", "_fg_snap") if index else path.stem
        mesh, fields = read_vtk(path.with_name(stem + ".vtk"), dim, overset)
        assert set(names[dim:]) == fields.keys()
        numbers = np.fromstring(body, sep=" ")
        assert np.isfinite(numbers).all()
        if dim == 2:
            assert "DATAPACKING=POINT" in header
            nx, ny = map(int, re.search(r'I=(\d+), J=(\d+)', header).groups())
            data = numbers.reshape(nx * ny, len(names)).T[dim:]
            assert np.all(np.diff(numbers.reshape(ny, nx, -1)[:, :, 0], axis=1) > 0)
        else:
            assert "DATAPACKING=BLOCK" in header
            assert f"VARLOCATION=([4-{len(names)}]=CELLCENTERED)" in header
            n, e = map(int, re.search(r'N=(\d+), E=(\d+)', header).groups())
            assert n == mesh.GetNumberOfPoints() and e == mesh.GetNumberOfCells()
            np.testing.assert_array_equal(numbers[:3*n].reshape(3, n).T,
                                          vtk_to_numpy(mesh.GetPoints().GetData()))
            end = 3*n + e*len(fields)
            data = numbers[3*n:end].reshape(len(fields), e)
            tet = all(mesh.GetCellType(i) == vtk.VTK_TETRA for i in range(e))
            assert "ZONETYPE=" + ("FETETRAHEDRON" if tet else "FEBRICK") in header
            conn = numbers[end:].reshape(e, 4 if tet else 8)
            assert np.all(conn == np.floor(conn)) and conn.min() >= 1 and conn.max() <= n
            for i, row in enumerate(conn):
                cell = mesh.GetCell(i)
                assert set(row-1) == {cell.GetPointId(k) for k in range(cell.GetNumberOfPoints())}
        if overset:
            for name in ("k", "omega", "mu_t", "pasr_kappa"):
                assert fields[name].max() > 0
        for key, a in zip(names[dim:], data):
            np.testing.assert_array_equal(a.astype(fields[key].dtype), fields[key])
        print(path.name, header, len(fields), "fields verified")


def run(tmp, binary, tag, args):
    stem = tmp / (binary + "_" + tag)
    subprocess.run([ROOT / binary, *args.split(), "--out", stem], cwd=ROOT,
                   env=dict(os.environ, OMP_NUM_THREADS="4"), check=True, stdout=subprocess.DEVNULL)
    path, = tmp.glob(stem.name + "_*.dat")
    return path


def checks(tmp):
    grid = tmp / "curved.xyz"
    subprocess.run(["python3", "gen_plot3d_sample.py", grid, "--nx", "40", "--ny", "20"],
                   cwd=ROOT, check=True)
    csv = tmp / "series.csv"
    csv.write_text("t_s,p_Pa,T_K,Mach,phi\n0,101325,300,7,1\n1e-7,112000,330,7.1,0.8\n")
    spatial = tmp / "spatial.csv"
    spatial.write_text("y_m,p_Pa,T_K,Mach,phi\n" + "".join(
        f"{i*0.00075},101325,300,7,{1.2-i*0.15}\n" for i in range(5)))
    common = "--out_fmt both --max_steps 31 --turb 2 --pasr 1 --noslip 1 "
    profile = "--inflow_phi_y0 1.2 --inflow_phi_y1 0.6 --inflow_unsteady step --inflow_t_step 1e-8 --inflow_p_amp 0.1 "
    for backend in ("cpu", "gpu"):
        b2, b3 = "odw2d_" + backend, "odw3d_" + backend
        cart = "--out_fmt both --dx 32e-6 --max_steps 100 "
        left = []
        for tag, opts in [("spatial", f"--inflow_csv {spatial}"),
                          ("linear", "--inflow_phi_y0 1.2 --inflow_phi_y1 0.6")]:
            path = run(tmp, b2, tag, cart + opts)
            compare(path, 2)
            mesh, fields = read_vtk(path.with_suffix(".vtk"), 2)
            nx, ny, _ = mesh.GetDimensions()
            h2 = fields["Y_H2"].reshape(ny, nx)[:, 0]
            assert np.all(np.diff(h2) < 0)
            assert all(np.all(fields[k] == 0) for k in ["k", "omega", "mu_t", "pasr_kappa"])
            left.append(h2)
        np.testing.assert_allclose(*left, rtol=1e-5)
        compare(run(tmp, b2, "curved", common + profile + f"--grid {grid}"), 2)
        compare(run(tmp, b2, "ov", common + f"--inflow_csv {csv} --dx 64e-6 "
                    "--overset 1 --ov_alpha 15 --ov_dx 50e-6"), 2, True)
        compare(run(tmp, b3, "mixed", common + "--msh tests/odw3d_mixed.msh --tend 1e-8"), 3)
        compare(run(tmp, b3, "ov", common + profile + "--nx 30 --ny 15 --nz 2 "
                    "--overset 1 --ov_alpha 15 --ov_dx 80e-6"), 3, True)
        for binary, args in [(b2, "--dx 64e-6"), (b3, "--mesh_type tet --nx 12 --ny 6 --nz 2")]:
            options = args + f" --max_steps 20 --inflow_csv {csv}"
            compare(run(tmp, binary, "series", options + " --out_fmt both"), 2 if binary == b2 else 3)
            path = run(tmp, binary, "compact", options + " --out_fmt tecplot --full_out 0")
            assert not path.with_suffix(".vtk").exists() and '"rho"' not in path.read_text().splitlines()[1]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="odw_profiles_") as directory:
        checks(Path(directory))
