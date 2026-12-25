"""Run the documented 5 us cases and check snapshots using VTK and NumPy."""
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

ROOT = Path(__file__).resolve().parents[1]
COMMON = "--mode neq --noslip 1 --turb 2 --pasr 1 --tend 5e-6 --snap 5e-6"
CASES = {
    "hex": ("--mesh_type hex --nx 100 --ny 50 --nz 4 --move_amp 3.14159265 --move_freq 100000", 20000),
    "tet": ("--mesh_type tet --nx 60 --ny 30 --nz 3", 27000),
    "ov": ("--mesh_type hex --nx 80 --ny 40 --nz 3 --overset 1 --ov_dx 40e-6 --ov_alpha 15", 9600),
    "cpu": ("--mesh_type tet --nx 20 --ny 10 --nz 2 --max_steps 50", 2000),
}


def validate(path, cells, receptors=None):
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    grid = reader.GetOutput()
    assert reader.GetErrorCode() == 0 and grid.GetNumberOfCells() == cells
    assert grid.GetCells().IsValid()
    indices = vtk_to_numpy(grid.GetCells().GetConnectivityArray())
    assert 0 <= indices.min() and indices.max() < grid.GetNumberOfPoints()
    assert np.isfinite(vtk_to_numpy(grid.GetPoints().GetData())).all()
    names = ("T Tv p p_max_smokefoil Y_H2O Y_OH Mach rho u v w T_minus_Tv schlieren "
             "Y_H2 Y_H Y_O2 Y_O Y_HO2 Y_H2O2 Y_N2 k omega mu_t pasr_kappa").split()
    data = grid.GetCellData()
    if receptors is not None:
        names.append("iblank")
        mask = vtk_to_numpy(data.GetArray("iblank"))
        assert np.isin(mask, [1, 2]).all() and (mask == 2).sum() == receptors
    assert data.GetNumberOfArrays() == len(names)
    for name in names:
        a = vtk_to_numpy(data.GetArray(name))
        assert a.shape == (cells,) and np.isfinite(a).all(), (path, name)
        if name not in {"u", "v", "w", "T_minus_Tv"}:
            assert a.min() >= 0, (path, name)
        if name.startswith("Y_"):
            assert a.max() <= 1


def run(output, args, cpu=False):
    binary = ROOT / ("odw3d_cpu" if cpu else "odw3d_gpu")
    cmd = [binary, *args.split(), "--out", output]
    log = subprocess.check_output(cmd, text=True, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="8"))
    print(log, end="", flush=True)
    return log


def checks(tmp):
    for case, (args, n) in CASES.items():
        log = run(tmp / case, COMMON + " " + args, case == "cpu")
        assert " retries=0 " in log
        assert ("steps=50 " if case == "cpu" else " t=5e-06 ") in log
        if case == "ov":
            validate(tmp / "ov_snap1.vtk", n, 1446)
            validate(tmp / "ov_fg_snap1.vtk", 5670, 546)
        else:
            path, = tmp.glob(case + "_*.vtk")
            validate(path, n)

    # A batch can straddle a snapshot or a step cap. Exercise both with
    # foreground subcycling and compare against polling every graph launch.
    args = ("--nx 30 --ny 15 --nz 2 --overset 1 --ov_dx 80e-6 --mode eq --order 1 "
            "--move_vy 3 --snap 1e-7 --tend 1e-6 --max_steps 17")
    for batch in (1, 64):
        log = run(tmp / str(batch), args + f" --sync_batch {batch}")
        assert "steps=17 " in log and " t=1e-07 " in log
    files = sorted(tmp.glob("1_*.vtk"))
    assert len(files) >= 4 and len(files) == len(list(tmp.glob("64_*.vtk")))
    for path in files:
        assert path.read_bytes() == path.with_name("64" + path.name[1:]).read_bytes(), path
    print("3D fields, connectivity, masks and batched snapshots passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="bench_3d_") as directory:
        checks(Path(directory))
