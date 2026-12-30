"""v0.1 regressions. Build all four programs first. All output goes to a temporary directory."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from inflow_output_checks import ROOT, read_vtk


def run(tmp, binary, args, tag):
    stem = tmp / tag
    cmd = [ROOT / binary, *args.split(), "--out", stem]
    log = subprocess.check_output(cmd, text=True, cwd=tmp, env=dict(os.environ, OMP_NUM_THREADS="8"))
    step, time = re.findall(r"step=(\d+) t=(\S+)", log)[-1]
    print(binary, tag, step, time, flush=True)
    return stem, int(step), float(time) * (1e-6 if "2d" in binary else 1)


def check_clean(tmp):
    d = tmp / "clean"
    d.mkdir()
    shutil.copy(ROOT / "Makefile", d)
    keep = ["data.csv", "grid.xyz", "result.vtk"]
    remove = ["odw2d_cpu", "odw2d_gpu", "odw3d_cpu", "odw3d_gpu", "odw3d_checks", "test.o", ".odw-mech"]
    for name in keep + remove:
        (d / name).write_text("sentinel")
    subprocess.run(["make", "clean"], cwd=d, check=True)
    assert all((d / name).read_text() == "sentinel" for name in keep)
    assert not any((d / name).exists() for name in remove)


def check_cli(tmp, binary, grid):
    for args in ("--mode neqq", "--mode EQ", "--unknown 1", "--mode", "--out --mode eq",
                 "--out_fmt csv", "--dx 0", "--dx -1", "--tend 0", "--tend -1", "--cfl 0",
                 "--cfl -1", "--cfl nan", "--tend 1e-6x"):
        cmd = [ROOT / binary, *grid.split(), "--max_steps", "1", *args.split()]
        p = subprocess.run(cmd, text=True, capture_output=True, cwd=tmp)
        assert p.returncode > 0 and p.stderr.strip(), (cmd, p)
        if args.startswith("--mode"):
            assert "--mode" in p.stderr, p.stderr
    for extra in ("", "--max_steps 1000"):
        _, _, t = run(tmp, binary, f"{grid} --tend 0.1e-6 {extra}", "end")
        np.testing.assert_allclose(t, 0.1e-6, rtol=1e-6)
    _, steps, t = run(tmp, binary, f"{grid} --tend 1e-6 --max_steps 1", "cap")
    assert steps == 1 and 0 < t < 1e-6


def check_3d(tmp, binary):
    for mode in ("neq", "eq"):
        tag = f"hex_{binary}_{mode}"
        args = f"--mesh_type hex --nx 192 --ny 96 --nz 2 --mode {mode} --tend 3e-6"
        _, _, t = run(tmp, binary, args, tag)
        np.testing.assert_allclose(t, 3e-6, rtol=1e-6)
        path, = tmp.glob(tag + "_*.vtk")
        mesh, data = read_vtk(path, 3)
        assert mesh.GetNumberOfCells() == 192 * 96 * 2
        assert min(data[k].min() for k in ("p", "T", "Tv", "rho")) > 0
        assert all(a.min() >= 0 for k, a in data.items() if k.startswith("Y_"))


def check_wall(tmp, binary, grid):
    for geometry in ("--dx 50e-6", f"--grid {grid}"):
        profiles = []
        for wall in (0, 1):
            args = f"{geometry} --turb 0 --noslip {wall} --max_steps 40"
            stem, _, _ = run(tmp, binary, args, f"wall{wall}")
            mesh, fields = read_vtk(str(stem) + "_neq_snap1.vtk", 2)
            assert np.all(fields["mu_t"] == 0)
            # The vtkStructuredGrid Python wrapper requires an output array.
            dims = [0, 0, 0]
            mesh.GetDimensions(dims)
            nx = dims[0] - int("--grid" in geometry)
            profiles.append(fields["u"][:nx])
        assert np.mean(profiles[0] - profiles[1]) > 0.01


def check_overset(tmp, binary):
    # Aligned 2:1 refinement. The outermost left fringe has only field donors.
    args = ("--dx 100e-6 --overset 1 --ov_dx 50e-6 --ov_x0 0.00101 --ov_y0 0.0002 "
            "--turb 2 --pasr 1 --T1 1400 --max_steps 23")
    stem, _, _ = run(tmp, binary, args, "sst")
    _, bg = read_vtk(str(stem) + "_neq_snap1.vtk", 2, True)
    _, fg = read_vtk(str(stem) + "_neq_fg_snap1.vtk", 2, True)
    active = fg["iblank"] == 1
    assert active.any() and (~active).any()
    for key in ("k", "omega", "mu_t"):
        values = fg[key][active]
        assert values.min() > 0 and np.ptp(values) > 0
    assert np.any((fg["pasr_kappa"][active] > 0) & (fg["pasr_kappa"][active] < 1))

    def sample(a, x, y):
        i, j = x.astype(int), y.astype(int)
        u, v = x-i, y-j
        return ((1-u)*((1-v)*a[j, i] + v*a[j+1, i])
                + u*((1-v)*a[j, i+1] + v*a[j+1, i+1]))

    x, y = np.meshgrid(np.arange(50)*0.5 + 9.85, np.arange(24)*0.5 + 1.75)
    j, i = np.where(bg["iblank"].reshape(30, 60) == 2)
    assert len(i) > 0
    for key in ("k", "omega"):
        a, b = bg[key].reshape(30, 60), fg[key].reshape(24, 50)
        mapped = sample(a, x, y)
        np.testing.assert_allclose(b[:, 0], mapped[:, 0], rtol=2e-6)
        np.testing.assert_allclose(a[j, i], sample(b, 2*i-19.7, 2*j-3.5), rtol=2e-6)
        # Background-only diagnostics would agree everywhere, even in the interior.
        assert not np.allclose(b.ravel()[active], mapped.ravel()[active], rtol=1e-4)


def checks(tmp):
    check_clean(tmp)
    grid = tmp / "curved.xyz"
    subprocess.run(["python3", ROOT / "gen_plot3d_sample.py", grid, "--nx", "80", "--ny", "40"],
                   cwd=tmp, check=True)
    for backend in ("cpu", "gpu"):
        binary = "odw3d_" + backend
        check_cli(tmp, binary, "--nx 30 --ny 15 --nz 2")
        check_3d(tmp, binary)
    for backend in ("cpu", "gpu"):
        binary = "odw2d_" + backend
        check_cli(tmp, binary, "--dx 64e-6")
        for extra in ("--nograph 1", "--lts 1", "--inflow_unsteady sin --inflow_p_amp 0.1"):
            _, _, t = run(tmp, binary, "--dx 64e-6 --tend 1.23456789e-7 " + extra, "tail")
            np.testing.assert_allclose(t, 1.23456789e-7, rtol=1e-6)
        check_wall(tmp, binary, grid)
        check_overset(tmp, binary)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="odw_v01_") as directory:
        checks(Path(directory))
    print("v0.1 CPU and GPU regressions passed")
